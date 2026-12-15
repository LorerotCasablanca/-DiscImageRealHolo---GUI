"""The hologram engine for a whole-disc window (realholo.window): every sync frame of the disc that can carry a point
of the scene, streamed in blocks along the spiral.

engine.SceneEngine holds one patch: its frames, its (point, frame) pairs and their bytes at once. A window takes
the whole disc, some 60 million sync frames and hundreds of millions of pairs, so here the spiral is cut into blocks
of consecutive frames (thin rings). A block's frames that carry something and its pairs are found once (prepare) and
kept on disk; every pass then loads a block, computes its fringes, searches its bytes and measures them, exactly as
engine and sgd do for a patch (the same kernels, the same lit decision, the same Viterbi search), and adds what every
point got to one array. The bytes of a pass go to a file.

What differs from a patch:
  * a point is written where the eyes that see it look through the disc: its footprint is the stretch of its row
    that the open part of its view profile reaches (cloud xe_lo .. xe_hi), wherever that falls on the ring; the rest
    of the row is never paired. The hub and the dark wedges are simply not there;
  * the targets are the cloud's T (the light a point can get through the window), not the mean of its radiance;
  * frames with nothing lit get the dark filler of their zone (window.zone);
  * the optimisation is sgd's amplitude stage (full passes that move the points' amplitudes: on path-traced scenes
    it does nearly all of what the binary SGD gains), streamed. The bit stage is left out.
"""
import math
import os
import time

import numpy as np

from dvdgrating.geometry import Spiral
from dvdgrating.holo import cprime
from dvdgrating.holo.channel import CATEGORY_OF, FastEfm, FRAME_BITS, FRAMES_PER_SECTOR

from . import kernels, radial, stopping, window
from .engine import CELL_DITHER, DEAL_BLOCK_BITS, SMOOTH_BITS, TURN_THRESHOLD
from .sgd import _figures

try:
    import cupy as cp
except ImportError:                                   # pragma: no cover
    cp = None


class Block:
    """A block's frames that carry something, their pairs, and the same on the card."""

    def __init__(self, eng, number, f, pf, pj):
        self.number, self.f = number, f
        self.F, self.n_pairs = int(f.size), int(pj.size)
        self.r, self.th = eng.locate(f)
        self.turn = eng.turn_of(self.th)
        self.kind = (f % FRAMES_PER_SECTOR).astype(np.int64)
        self.zone = eng.zone_of(f)
        self.pstart = np.searchsorted(pf, np.arange(self.F + 1)).astype(np.int64)
        self.g_pstart = cp.asarray(self.pstart.astype(np.int32))
        self.g_pf = cp.asarray(pf)
        self.g_pj = cp.asarray(pj)


class DiscEngine:
    """cloud: realholo.scene.trace_window's (x, y, d, ycr, xcr, L, eyes, T, xe_lo, xe_hi). deal: classes of turns
    the points are dealt out to (as engine.SceneEngine). work: a folder for the blocks' pairs and the passes' bytes."""

    def __init__(self, design, preset, cloud, band, work, deal=3, seed=1, block_frames=1_500_000,
                 max_pairs=40_000_000, say=print):
        if cp is None:
            raise RuntimeError("CuPy (an NVIDIA graphics card) is needed")
        self.design, self.preset, self.band, self.cloud, self.say = design, preset, band, cloud, say
        self.work, self.deal, self.seed = work, max(1, int(deal)), seed
        if self.deal % 2 == 0:
            # the lit decision's 32 turn thresholds repeat every 4 blocks of 8 turns: a point dealt to every 2nd, 4th
            # or 8th block meets only 16 or 8 of them, and its grey level moves in steps of 1/16 or 1/8
            say(f"deal {self.deal} is even: every point gets only {32 // math.gcd(self.deal, 4)} of the 32 grey levels "
                f"of the lit decision; an odd number of classes gives all of them")
        self.block_frames, self.max_pairs = int(block_frames), int(max_pairs)
        os.makedirs(work, exist_ok=True)
        self.spiral = Spiral(preset)
        self.t_mm = preset.channel_bit_nm * 1e-6
        self.total_sectors = preset.total_sectors // 16 * 16
        self.n_disc_frames = self.total_sectors * FRAMES_PER_SECTOR
        R = preset.outer_mm + 1.0
        self.box = (-R, R, -R, R)                                    # cprime.frame_inputs: the dither's grid
        self.lamp = np.asarray(design.lamp(), dtype=np.float64)
        self.thr = cp.asarray(TURN_THRESHOLD.astype(np.float32))
        self.dither = cp.asarray(CELL_DITHER.astype(np.float32).reshape(-1))
        self.s_full = 1.0
        D = design.eye_distance_mm
        c = cloud
        self.n_points = N = int(c["x"].size)
        L = np.asarray(c["L"], dtype=np.float64)
        lmax = L.max(axis=1)
        if not np.all(lmax > 0):
            raise ValueError("every point of a window cloud needs some light towards some eye")
        self.targets = np.asarray(c["T"], dtype=np.float64)
        self.w0 = np.sqrt(lmax / float(lmax.mean()))
        self.n_prof = int(L.shape[1])
        self.g_prof = cp.asarray(np.sqrt(L / lmax[:, None]).astype(np.float32).ravel())
        k = c["d"] / (D + c["d"])
        a, b = c["x"] + (c["xe_lo"] - c["x"]) * k, c["x"] + (c["xe_hi"] - c["x"]) * k
        self.flo, self.fhi = np.minimum(a, b), np.maximum(a, b)
        half = 0.5 * design.row_mm
        y = np.abs(c["ycr"])
        near = np.where((self.flo <= 0) & (self.fhi >= 0), 0.0, np.minimum(np.abs(self.flo), np.abs(self.fhi)))
        self.p_rmin = np.hypot(near, np.maximum(y - half, 0.0))
        self.p_rmax = np.hypot(np.maximum(np.abs(self.flo), np.abs(self.fhi)), y + half)
        self.cls = np.random.default_rng(seed).integers(0, self.deal, N)
        self.g_pt = cp.asarray(np.stack([c["x"], c["y"], c["d"], c["ycr"]], 1).astype(np.float32))
        # frames nearer 3 or 9 o'clock than this carry nothing for any eye of the eyebox
        X, Y = window._ring_grid(preset, 0.5)
        open_ = np.zeros(X.size, dtype=bool)
        for ex in np.linspace(*design.eyebox_rel, 5):
            open_ |= window.sees(design, preset, band, X, Y, ex)
        self.cos_live = max(0.0, float((np.abs(Y) / np.hypot(X, Y))[open_].min()) - 0.03) if open_.any() else 1.0
        self.blocks = []
        self.frames = np.zeros(0, dtype=np.int64)
        self.F = self.n_pairs = 0

    # ------------------------------------------------------------ geometry of frames
    def _view_geometry(self, f):
        r, th = self.spiral.locate(np.asarray(f, dtype=np.float64) * FRAME_BITS * self.t_mm)
        if "sector" in self.cloud:
            sector = radial.sector(th)
            return r, th - radial.ANGLES[sector], sector
        return r, th, None

    def locate(self, f):
        """Radius and unwrapped angle of the first bit, in its intended viewing orientation."""
        r, th, _ = self._view_geometry(f)
        return r, th

    @staticmethod
    def turn_of(th):
        """The turn a frame belongs to; turns change at 3 o'clock, inside a dark wedge."""
        return np.floor((th - 0.5 * np.pi) / (2.0 * np.pi)).astype(np.int64)

    def middle(self, f):
        """Canvas (X, Y) of the middle of frames f."""
        r, th = self.locate(np.asarray(f, dtype=np.float64) + 0.5)
        return r * np.sin(th), r * np.cos(th)

    def zone_of(self, f):
        return window.zone(self.design, self.band, *self.middle(f))

    def _extent(self, r, th):
        s = np.array([0.0, 744.0, 1487.0])
        phi = th[:, None] + s[None, :] * self.t_mm / r[:, None]
        X, Y = r[:, None] * np.sin(phi), r[:, None] * np.cos(phi)
        return X.min(1), X.max(1), Y.min(1), Y.max(1)

    # ------------------------------------------------------------ pairs of a block
    def _build(self, f0, f1, tol=2e-3, cell_x=0.25, cell_y=0.025, chunk_points=4000):
        """(frames, pair frame index, pair point) of the frames f0 .. f1 - 1: the frames that carry at least one point,
        and the pairs sorted by frame (index into those frames)."""
        f = np.arange(f0, f1, dtype=np.int64)
        r, th, frame_sector = self._view_geometry(f)
        sectors = self.cloud.get("sector")
        xlo, xhi, ylo, yhi = self._extent(r, th)
        ym = 0.5 * (ylo + yhi)
        live = np.flatnonzero(np.abs(ym) >= self.cos_live * r)
        empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32))
        sel = np.flatnonzero((self.p_rmax >= float(r.min()) - 0.3) & (self.p_rmin <= float(r.max()) + 0.3))
        if live.size == 0 or sel.size == 0:
            return empty
        xlo, xhi, ylo, yhi, ym = xlo[live], xhi[live], ylo[live], yhi[live], ym[live]
        xm = 0.5 * (xlo + xhi)
        hx = 0.5 * float(np.max(xhi - xlo)) + tol
        hy = 0.5 * float(np.max(yhi - ylo)) + tol
        x0 = y0 = self.box[0]
        nx = int(math.ceil((self.box[1] - x0) / cell_x)) + 1
        ix = np.floor((xm - x0) / cell_x).astype(np.int64)
        iy = np.floor((ym - y0) / cell_y).astype(np.int64)
        if frame_sector is not None:
            # Local coordinates overlap at twelve; keep the five cell grids disjoint.
            rows_per_sector = int(math.ceil((self.box[3] - y0) / cell_y)) + 2
            iy += frame_sector[live] * rows_per_sector
        key = iy * nx + ix
        order = np.argsort(key, kind="stable")
        skey = key[order]
        block = ((self.turn_of(th[live]) >> DEAL_BLOCK_BITS) % self.deal).astype(np.int64)
        half = 0.5 * self.design.row_mm
        ycr, flo, fhi, cls = self.cloud["ycr"], self.flo, self.fhi, self.cls
        pf, pj = [], []
        for a in range(0, sel.size, chunk_points):
            j = sel[a:a + chunk_points]
            iy_lo = np.floor((ycr[j] - half - hy - y0) / cell_y).astype(np.int64)
            iy_hi = np.floor((ycr[j] + half + hy - y0) / cell_y).astype(np.int64)
            if sectors is not None:
                shift = sectors[j].astype(np.int64) * rows_per_sector
                iy_lo += shift
                iy_hi += shift
            ix_lo = np.clip(np.floor((flo[j] - hx - x0) / cell_x).astype(np.int64), 0, nx - 1)
            ix_hi = np.clip(np.floor((fhi[j] + hx - x0) / cell_x).astype(np.int64), 0, nx - 1)
            for k in range(int((iy_hi - iy_lo).max()) + 1):
                row = iy_lo + k
                lo = np.searchsorted(skey, row * nx + ix_lo, "left")
                hi = np.where(row <= iy_hi, np.searchsorted(skey, row * nx + ix_hi, "right"), lo)
                cnt = hi - lo
                tot = int(cnt.sum())
                if tot == 0:
                    continue
                jj = np.repeat(j, cnt)
                fr = order[np.repeat(lo, cnt) + (np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt))]
                keep = block[fr] == cls[jj]
                jj, fr = jj[keep], fr[keep]
                keep = ((ycr[jj] >= ylo[fr] - half - tol) & (ycr[jj] <= yhi[fr] + half + tol)
                        & (flo[jj] <= xhi[fr] + tol) & (fhi[jj] >= xlo[fr] - tol))
                pf.append(fr[keep].astype(np.int32))
                pj.append(jj[keep].astype(np.int32))
        if not pf:
            return empty
        pf, pj = np.concatenate(pf), np.concatenate(pj)
        if pf.size == 0:
            return empty
        by_frame = np.argsort(pf, kind="stable")
        pf, pj = pf[by_frame], pj[by_frame]
        used, inv = np.unique(pf, return_inverse=True)
        return f[live[used]], inv.astype(np.int32), pj

    def _path(self, i):
        return os.path.join(self.work, f"block_{i:04d}.npz")

    def prepare(self, ring=None):
        """Cut the spiral into blocks, find every block's frames and pairs and keep them in the work folder.
        ring: (r0, r1) mm, only the frames between these radii (a trial)."""
        t0 = time.time()
        a0, n = 0, self.n_disc_frames
        if ring:
            lim = self.spiral.arc_at_radius(np.clip(np.asarray(ring, dtype=np.float64), self.preset.inner_mm,
                                                    self.preset.outer_mm)) / (FRAME_BITS * self.t_mm)
            a0, n = int(lim[0]), min(n, int(lim[1]) + 1)
        queue = [(a, min(n, a + self.block_frames)) for a in range(a0, n, self.block_frames)]
        frames, self.blocks = [], []
        offset = pairs = 0
        nxt = 0.1
        while queue:
            f0, f1 = queue.pop(0)
            fa, pf, pj = self._build(f0, f1)
            if pj.size > self.max_pairs and f1 - f0 > 100_000:
                mid = (f0 + f1) // 2
                queue[:0] = [(f0, mid), (mid, f1)]
                continue
            if fa.size:
                i = len(self.blocks)
                np.savez(self._path(i), f=fa, pf=pf, pj=pj)
                self.blocks.append({"frames": int(fa.size), "pairs": int(pj.size), "offset": offset,
                                    "range": [int(f0), int(f1)]})
                frames.append(fa)
                offset += int(fa.size)
                pairs += int(pj.size)
            done = (f1 - a0) / max(n - a0, 1)
            if done >= nxt:
                self.say(f"  pairs: {100 * done:.0f} % of the spiral, {offset} frames, {pairs} pairs, "
                         f"{time.time() - t0:.0f} s")
                nxt = math.floor(done * 10 + 1) / 10
        self.frames = np.concatenate(frames) if frames else np.zeros(0, dtype=np.int64)
        self.F, self.n_pairs = offset, pairs
        self.say(f"window: {self.F} of the disc's {self.n_disc_frames} sync frames carry the scene, in "
                 f"{len(self.blocks)} blocks; {self.n_points} points dealt out to {self.deal} class(es) of turns, "
                 f"{pairs} point-frame pairs ({time.time() - t0:.0f} s)")

    def load(self, i):
        with np.load(self._path(i)) as z:
            return Block(self, i, z["f"], z["pf"], z["pj"])

    def _phi(self, blk):
        """The pistons of a block's pairs: random, the same in every pass."""
        rng = np.random.default_rng([self.seed, blk.number])
        return cp.asarray(rng.uniform(-np.pi, np.pi, max(blk.n_pairs, 1)).astype(np.float32))

    def _field(self, blk, a, b, phi, w):
        d = self.design
        ex_lo, ex_hi = d.eyebox_rel
        g = kernels.frame_geometry(blk.r[a:b], blk.th[a:b], d.center_mm, self.lamp, d.k0)
        H, P = kernels.field(g, b - a, self.t_mm, blk.g_pstart[a:b + 1], blk.g_pj, phi, self.g_pt, w, 0.5 * d.row_mm,
                             ex_lo, ex_hi, d.eye_distance_mm, d.k0, d.rho_ref_mm, prof=self.g_prof, n_prof=self.n_prof)
        return g, H, P

    # ------------------------------------------------------------ passes
    def estimate_s_full(self, w, chunk=20000, stride=6, percentile=99.0):
        """The demand at which every turn is lit (engine.Engine.estimate_s_full), from one chunk in `stride`."""
        samples = []
        for i in range(len(self.blocks)):
            blk = self.load(i)
            phi = cp.zeros(max(blk.n_pairs, 1), dtype=cp.float32)
            for n, a in enumerate(range(0, blk.F, chunk)):
                if (n + i) % stride:
                    continue
                _, _, P = self._field(blk, a, min(blk.F, a + chunk), phi, w)
                v = kernels.box_mean(P, SMOOTH_BITS)[::17]
                samples.append(cp.asnumpy(v[v > 0]))
            del blk, phi
            cp.get_default_memory_pool().free_all_blocks()
        s = np.concatenate(samples) if samples else np.zeros(0)
        return float(np.percentile(s, percentile)) if s.size else 1.0

    def full_pass(self, w, out=None, chunk=20000, label=""):
        """One pass over every block with the amplitudes w (cupy, (N,)): the Viterbi of the fringes and what every
        point gets. out: an array (F, 91) the bytes go to (a memmap). Returns (power (N,), lit frames)."""
        tab = cprime.Tables()
        efm = FastEfm(cp)
        d = self.design
        ex_lo, ex_hi = d.eyebox_rel
        N = self.n_points
        I = cp.zeros(N, dtype=cp.float64)
        lit_frames = 0
        t0 = time.time()
        nxt = 0.1
        done = 0
        for i, meta in enumerate(self.blocks):
            blk = self.load(i)
            phi = self._phi(blk)
            for a in range(0, blk.F, chunk):
                b = min(blk.F, a + chunk)
                g, H, P = self._field(blk, a, b, phi, w)
                Pm = kernels.box_mean(P, SMOOTH_BITS)
                del P
                tgt, mode, forced, _ = cprime.frame_inputs(self, H, Pm, blk.f[a:b], blk.r[a:b], blk.th[a:b],
                                                           blk.turn[a:b], 0.0, po=True, t_mm=self.t_mm)
                del H, Pm
                lit_frames += int((mode == 1).any(axis=1).sum())
                kind = blk.kind[a:b]
                dark = cp.asarray(window.DARK_PLANS[blk.zone[a:b], kind])
                data, _ = cprime.search(tab, tgt, mode, forced, dark=dark)
                del tgt, mode, forced, dark
                lev = efm.encode(data, CATEGORY_OF[kind], np.ones(b - a, dtype=bool))
                p0, p1 = int(blk.pstart[a]), int(blk.pstart[b])
                n = p1 - p0
                if n:
                    Vre, Vim, K2 = (cp.zeros(n, dtype=cp.float32) for _ in range(3))
                    kernels.back(g, lev, a, blk.g_pf, p0, n, blk.g_pj, self.g_pt, 0.5 * d.row_mm, ex_lo, ex_hi,
                                 d.eye_distance_mm, d.k0, d.rho_ref_mm, self.t_mm, Vre, Vim, K2, prof=self.g_prof,
                                 n_prof=self.n_prof, out_base=p0)
                    pw = ((Vre * Vre + Vim * Vim) / cp.maximum(K2, 1e-12)).astype(cp.float64)
                    cp.add.at(I, blk.g_pj[p0:p1], pw)
                    del Vre, Vim, K2, pw
                if out is not None:
                    out[meta["offset"] + a:meta["offset"] + b] = cp.asnumpy(data)
                del g, lev, data
            done += blk.F
            del blk, phi
            cp.get_default_memory_pool().free_all_blocks()
            if done / max(self.F, 1) >= nxt:
                el = time.time() - t0
                self.say(f"  {label}{100 * done / self.F:.0f} % of the frames, {el:.0f} s (about "
                         f"{el * self.F / done - el:.0f} s to go)")
                nxt = math.floor(done / self.F * 10 + 1) / 10
        return cp.asnumpy(I), lit_frames

    def optimize(self, amp_iters=5, amp_lr=0.5, amp_clip=0.7, chunk=20000, s_percentile=99.0, stopper=None):
        """sgd.optimize's amplitude stage, streamed: pass 0 with the amplitudes of the radiances, then amp_iters passes
        that move them by -amp_lr / 2 log(I_j / (c T_j)). Returns (path of the bytes (F, 91) of the best pass, the
        history); the frames those bytes belong to are self.frames. stopper (realholo.stopping.EarlyStop, default
        from the environment) may end the passes early on fit_error."""
        stopper = stopper or stopping.from_env(self.say)
        T = self.targets
        N = self.n_points
        w = cp.asarray(self.w0.astype(np.float32))
        t0 = time.time()
        self.s_full = self.estimate_s_full(w, chunk, percentile=s_percentile)
        self.say(f"s_full {self.s_full:.4g} ({time.time() - t0:.0f} s)")
        seen = T > 0
        w_rms = math.sqrt(float(np.mean(self.w0[seen] ** 2)))
        history, best, I = [], None, None
        for it in range(amp_iters + 1):
            ta = time.time()
            if it:
                ok = seen & (I > 0)
                c = float((I[ok] * T[ok]).sum() / max((T[ok] ** 2).sum(), 1e-300))
                step = np.zeros(N)
                step[ok] = -0.5 * amp_lr * np.log(I[ok] / (c * T[ok]))
                wn = cp.asnumpy(w).astype(np.float64) * np.exp(np.clip(step, -amp_clip, amp_clip))
                wn *= w_rms / math.sqrt(float(np.mean(wn[seen] ** 2)))
                w = cp.asarray(wn.astype(np.float32))
            path = os.path.join(self.work, f"bytes_{it}.npy")
            out = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(max(self.F, 1), 91))
            stage = "pass 0, Viterbi of the fringes (Lee)" if it == 0 else f"amplitudes {it}"
            I, lf = self.full_pass(w, out, chunk, label=f"{stage}: ")
            out.flush()
            del out
            rec = {"stage": stage, **_figures(I, T), "share_into_points": float(I.sum() / max(lf * FRAME_BITS, 1)),
                   "lit_frames": int(lf), "seconds": round(time.time() - ta, 1)}
            self.say(f"{stage}: point power cv {rec['cv_points']:.3f}, fit error {rec['fit_error']:.4f}, share into "
                     f"points {rec['share_into_points']:.4f}, lit frames {lf}/{self.F}, {rec['seconds']} s")
            history.append(rec)
            if best is None or rec["fit_error"] < best[0]:
                if best is not None:
                    os.remove(best[1])
                best = (rec["fit_error"], path, it, I.copy(), cp.asnumpy(w))
            else:
                os.remove(path)
            if it < amp_iters and stopper.update(rec["fit_error"]):
                rec["early_stop"] = stopper.summary()
                break
        _, path, it, self.point_power, self.weights = best
        history[it]["kept"] = True
        self.say(f"kept {history[it]['stage']}")
        return path, history
