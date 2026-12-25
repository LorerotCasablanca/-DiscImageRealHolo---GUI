"""The hologram engine: frames of the patch, (point, frame) pairs, and the weighted Gerchberg-Saxton loop whose
projection onto what a DVD-R burner can write is the EFMPlus Viterbi search of Disc Diffraction Studio (cprime).

One GS pass over every sync frame of the patch:
  1. fringes H and demand P of every channel bit (kernels.rh_field) from the current pistons phi_p and weights w_j;
  2. the lit decision (cprime.frame_inputs): the demand averaged over 25 um of track, against the 32 turn thresholds
     and a 4 x 4 cell dither; a byte is lit where most of its bits are. The share of lit turns follows the demand,
     so a point alone in its rows is not brighter than one of many (a frame's diffracted power is fixed);
  3. projection: the 91 bytes of every frame that maximise sum_s b(s) H(s) among the byte sequences the recorder
     reproduces exactly (cprime.search), unlit bytes the 0xA5 filler, frames with nothing lit the dark filler;
  4. measurement: the channel levels b of the chosen bytes (FastEfm) correlated with every point's wave through
     every frame (kernels.rh_back): V_p, K2_p.
Then (as in WGS for spot arrays, and in Astarita's line WGS) phi_p <- arg V_p and
w_j <- w_j * mean(sqrt I) / sqrt(I_j), I_j = sum_p |V_p|^2 / K2_p.
Every frame keeps its own pistons: the recorder may invert any frame (DSV), so frames add incoherently, exactly as
the time-multiplexed binary frames of a DMD do. The PO rows (frames 24 and 25 of every sector) are searched like the
others (cprime po=True): their bytes become the targets of the PO steering (iso.steer_blocks).
"""
import math
import time

import numpy as np

from dvdgrating.geometry import Spiral
from dvdgrating.holo import cprime
from dvdgrating.holo.channel import CATEGORY_OF, FastEfm, FRAMES_PER_SECTOR
from dvdgrating.holo.pieces import Pieces

from . import kernels, stopping
from .target import footprint

try:
    import cupy as cp
except ImportError:                                   # pragma: no cover
    cp = None

SMOOTH_BITS = 188                 # the lit decision averages the demand over 25 um of track (as dvdgrating)
TURN_LEVELS = 32

# The dark filler of every frame with nothing lit (and of the whole background): a 3-byte cycle of safe bytes that
# starts in state 1 without trailing zeros (after a SYNC code, or after three 0xA5) and comes back there, found by
# exhaustive search over all such cycles for the least power at u = 0.30 .. 0.61 for 650 nm (the eyebox band with
# margin): 0.21 % there, 0.03 % and 0.02 % on its lines at u = 0.356 / 0.457, against 0.23 % / 0.16 % for
# Disc Diffraction Studio's A7 B1 A5 (chosen for white light). Its light goes to u = 0.66 (70 %) and 0.25 (4 %),
# 12 degrees outside the eyebox on either side. Same layout as cprime.DARK_PLAN: three 0xA5 after the sector header
# (and after the PO row's first 12 bytes) bring the modulator back to that state.
DARK_CYCLE = (0x80, 0xA0, 0x5B)
DARK_PLAN = np.array([[DARK_CYCLE[k % 3] for k in range(91)] for _ in range(26)], dtype=np.uint8)
DARK_PLAN[0, 12:15] = cprime.FILLER
DARK_PLAN[24, 12:15] = cprime.FILLER


def _bit_reverse(n_bits):
    k = np.arange(1 << n_bits)
    out = np.zeros_like(k)
    for b in range(n_bits):
        out |= ((k >> b) & 1) << (n_bits - 1 - b)
    return out


# (as dvdgrating.multiview) turn k is lit where level > TURN_THRESHOLD[k mod 32]; a 4 x 4 cell dither in between
TURN_THRESHOLD = (_bit_reverse(5) + 0.5) / TURN_LEVELS
_BAYER4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])
CELL_DITHER = ((_BAYER4 + 0.5) / 16 - 0.5) / TURN_LEVELS


def dark_sector_q():
    """The 2048 scrambled-domain payload bytes of a sector filled with the dark filler (DARK_PLAN)."""
    from dvdgrating.holo.channel import PAYLOAD_OF
    q = np.full(2048, cprime.FILLER, dtype=np.uint8)
    ok = PAYLOAD_OF >= 0
    q[PAYLOAD_OF[ok]] = DARK_PLAN[ok]
    return q


def band_limits(wavelength_nm, channel_bit_nm=133.3, margin=0.015):
    """(lo, hi) of u = (l + e) . t that the hologram may use: between the two lines of the dark filler nearest the
    design band (periods 96T / 5 and 96T / 13), which must stay out of the eyes."""
    k = wavelength_nm / channel_bit_nm
    return k * 5 / 96 + margin, k * 13 / 96 - margin


def ring_clearance(design, preset, cloud):
    """(inside, outside): how far the footprints of a cloud's points stay from the innermost and the outermost
    track, mm (negative: outside the recordable ring)."""
    cx, cy = design.center_mm
    flo, fhi = footprint(cloud, design.eye_distance_mm, design.eyebox_rel)
    half = 0.5 * design.row_mm
    near = np.clip(-cx, flo, fhi)                           # the footprint's x nearest the hub's vertical
    r_min = np.hypot(cx + near, np.minimum(np.abs(cy + cloud["ycr"] - half), np.abs(cy + cloud["ycr"] + half)))
    far = np.maximum(np.abs(cx + flo), np.abs(cx + fhi))
    r_max = np.hypot(far, np.maximum(np.abs(cy + cloud["ycr"] - half), np.abs(cy + cloud["ycr"] + half)))
    return float(r_min.min() - preset.inner_mm), float(preset.outer_mm - r_max.max())


def u_range(design, cloud):
    """(min, max) of u = (l + e) . t over the footprints' ends, each for the eye its ray reaches: the range of
    grating periods the hologram needs (lambda / u)."""
    D = design.eye_distance_mm
    cx, cy = design.center_mm
    lamp = design.lamp()
    us = []
    for xs in footprint(cloud, D, design.eyebox_rel):
        xe = np.clip(xs + (xs - cloud["x"]) * D / cloud["d"], *design.eyebox_rel)
        X, Y = cx + xs, cy + cloud["ycr"]
        gx = np.zeros_like(X)
        gy = np.zeros_like(X)
        for qx, qy, qz in ((lamp[0], lamp[1], lamp[2]), (cx + xe, cy, D)):
            dx, dy = qx - X, qy - Y
            n = np.sqrt(dx * dx + dy * dy + qz * qz)
            gx += dx / n
            gy += dy / n
        us.append((gx * Y - gy * X) / np.hypot(X, Y))
    u = np.concatenate(us)
    return float(u.min()), float(u.max())


class Patch:
    """The sync frames that cross the hologram's patch, where they are, and how the patch is looked at.

    cloud: points of the target (target.sample_lineset / wires_cloud); their footprints (the bits that send a
    point's light into the eyebox) and rows give the patch's box. Every footprint must lie inside the recordable
    ring; the box itself may reach beyond it (no frames there)."""

    def __init__(self, design, preset, cloud, margin_mm=0.25, ring_margin_mm=0.3, say=print):
        if cp is None:
            raise RuntimeError("CuPy (an NVIDIA graphics card) is needed")
        self.design, self.preset, self.say = design, preset, say
        self.spiral = Spiral(preset)
        self.t_mm = preset.channel_bit_nm * 1e-6
        D = design.eye_distance_mm
        cx, cy = design.center_mm
        self.cloud = cloud
        self.n_points = int(cloud["x"].size)
        self.flo, self.fhi = footprint(cloud, D, design.eyebox_rel)
        half = 0.5 * design.row_mm
        rel = (float(self.flo.min()) - margin_mm, float(self.fhi.max()) + margin_mm,
               float((cloud["ycr"] - half).min()) - margin_mm, float((cloud["ycr"] + half).max()) + margin_mm)
        self.box_rel = rel
        self.box = (cx + rel[0], cx + rel[1], cy + rel[2], cy + rel[3])          # canvas (cprime.frame_inputs)
        self.ring_clearance = ring_clearance(design, preset, cloud)
        if min(self.ring_clearance) < ring_margin_mm:
            raise ValueError(f"the hologram leaves the recordable ring {preset.inner_mm:.2f}..{preset.outer_mm:.2f} mm: "
                             f"clearance inside {self.ring_clearance[0]:.2f} mm, outside {self.ring_clearance[1]:.2f} mm "
                             f"(needs {ring_margin_mm} mm)")
        self.lamp = np.asarray(design.lamp(), dtype=np.float64)
        self.thr = cp.asarray(TURN_THRESHOLD.astype(np.float32))
        self.dither = cp.asarray(CELL_DITHER.astype(np.float32).reshape(-1))
        self.s_full = 1.0
        # the frames are found in the patch's own frame (the disc turned by the patch's angle); their angles are
        # kept in that frame too, so every engine works as at 12 o'clock. The frame numbers stay the disc's.
        self.theta_ref = design.theta_ref
        P = Pieces(preset, self.box, theta_ref=self.theta_ref, spiral=self.spiral)
        f, piece = P.frames()
        keep = f < preset.total_sectors * FRAMES_PER_SECTOR
        f, piece = f[keep], piece[keep]
        self.pieces = P
        self.f = f.astype(np.int64)
        self.piece = piece
        self.turn = P.pieces[piece, 0].astype(np.int64)
        self.r, self.th = P.frame_starts(self.f)
        self.th = self.th - self.theta_ref
        self.kind = (self.f % FRAMES_PER_SECTOR).astype(np.int64)
        self.F = int(self.f.size)
        self.clipped_frames = 0

    def retain_frames(self, keep):
        """Restrict a patch before pairing its wires/points, or when replaying it in the eye simulator."""
        if not np.any(keep):
            raise ValueError("No recording frames remain for this hologram.")
        self.f, self.piece, self.turn = self.f[keep], self.piece[keep], self.turn[keep]
        self.r, self.th, self.kind = self.r[keep], self.th[keep], self.kind[keep]
        self.clipped_frames += self.F - self.f.size
        self.F = int(self.f.size)

    def u_range(self):
        return u_range(self.design, self.cloud)

    # ------------------------------------------------------------ geometry of frames
    def frame_extent(self):
        """x, y ranges (relative to the patch centre) of every frame, from its first, middle and last bit."""
        cx, cy = self.design.center_mm
        s = np.array([0.0, 744.0, 1487.0])
        phi = self.th[:, None] + s[None, :] * self.t_mm / self.r[:, None]
        X = self.r[:, None] * np.sin(phi) - cx
        Y = self.r[:, None] * np.cos(phi) - cy
        return X.min(1), X.max(1), Y.min(1), Y.max(1)


class Engine(Patch):
    """Point cloud: every point's fringes on all the rows of its height, superposed with random pistons, levelled
    by a weighted Gerchberg-Saxton loop (see the module's text)."""
    g_prof, n_prof = None, 0                  # view profiles of the points (SceneEngine), none: the same everywhere

    def __init__(self, design, preset, cloud, margin_mm=0.25, dark=True, say=print, **kw):
        t0 = time.time()
        super().__init__(design, preset, cloud, margin_mm=margin_mm, say=say, **kw)
        self.dark = dark
        self._build_pairs()
        say(f"patch {self.box_rel[1] - self.box_rel[0]:.2f} x {self.box_rel[3] - self.box_rel[2]:.2f} mm, "
            f"{len(self.pieces.pieces)} turns, {self.F} sync frames, {self.n_points} points, {self.n_pairs} point-frame pairs "
            f"({time.time() - t0:.1f} s)")

    def _build_pairs(self, chunk=100_000, tol=2e-3):
        xlo, xhi, ylo, yhi = self.frame_extent()
        c = self.cloud
        half = 0.5 * self.design.row_mm
        order = np.argsort(c["ycr"], kind="stable")
        ys = c["ycr"][order]
        # every frame carries the hologram, PO rows (frames 24, 25) too: their bytes are steered (iso.steer_blocks)
        data = np.ones(self.F, dtype=bool)
        pf, pj = [], []
        for a in range(0, self.F, chunk):
            b = min(self.F, a + chunk)
            lo = np.searchsorted(ys, ylo[a:b] - half - tol, "left")
            hi = np.searchsorted(ys, yhi[a:b] + half + tol, "right")
            hi = np.where(data[a:b], hi, lo)
            cnt = hi - lo
            tot = int(cnt.sum())
            if tot == 0:
                continue
            fr = np.repeat(np.arange(a, b), cnt)
            offs = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            j = order[np.repeat(lo, cnt) + offs]
            ok = (self.flo[j] <= xhi[fr] + tol) & (self.fhi[j] >= xlo[fr] - tol)
            pf.append(fr[ok])
            pj.append(j[ok])
        pf = np.concatenate(pf) if pf else np.zeros(0, dtype=np.int64)
        pj = np.concatenate(pj) if pj else np.zeros(0, dtype=np.int64)
        self.n_pairs = int(pf.size)
        self.pstart_h = np.searchsorted(pf, np.arange(self.F + 1)).astype(np.int64)
        self.pf_h, self.pj_h = pf, pj
        self.g_pstart = cp.asarray(self.pstart_h.astype(np.int32))
        self.g_pf = cp.asarray(pf.astype(np.int32))
        self.g_pj = cp.asarray(pj.astype(np.int32))
        pt = np.stack([c["x"], c["y"], c["d"], c["ycr"]], 1).astype(np.float32)
        self.g_pt = cp.asarray(pt)

    # ------------------------------------------------------------ one pass
    def _field(self, a, b, phi, w):
        d = self.design
        ex_lo, ex_hi = d.eyebox_rel
        g = kernels.frame_geometry(self.r[a:b], self.th[a:b], d.center_mm, self.lamp, d.k0)
        H, P = kernels.field(g, b - a, self.t_mm, self.g_pstart[a:b + 1], self.g_pj, phi, self.g_pt, w,
                             0.5 * d.row_mm, ex_lo, ex_hi, d.eye_distance_mm, d.k0, d.rho_ref_mm,
                             prof=self.g_prof, n_prof=self.n_prof)
        return g, H, P

    def estimate_s_full(self, w, chunk, percentile=99.0):
        """The demand at which every turn is lit: a high percentile of the smoothed demand over the bits that have
        any (one pre-pass of the field)."""
        samples = []
        for a in range(0, self.F, chunk):
            b = min(self.F, a + chunk)
            _, _, P = self._field(a, b, None, w)
            Pm = kernels.box_mean(P, SMOOTH_BITS)
            v = Pm[::17]
            samples.append(cp.asnumpy(v[v > 0]))
        s = np.concatenate(samples)
        return float(np.percentile(s, percentile)) if s.size else 1.0

    def projection_pass(self, phi, w, tab, efm, chunk, out):
        """The common WGS and multi-plane projection and measurement, one chunk at a time."""
        d = self.design
        ex_lo, ex_hi = d.eyebox_rel
        Vre, Vim, K2 = (cp.zeros(max(self.n_pairs, 1), dtype=cp.float32) for _ in range(3))
        dark_plan = cp.asarray(DARK_PLAN) if self.dark else None
        lit_frames = lit_bytes = 0
        before, after = cp.cuda.Event(), cp.cuda.Event()
        t_search = 0.0
        for a in range(0, self.F, chunk):
            b = min(self.F, a + chunk)
            g, H, P = self._field(a, b, phi, w)
            Pm = kernels.box_mean(P, SMOOTH_BITS)
            del P
            kind = self.kind[a:b]
            tgt, mode, forced, _ = cprime.frame_inputs(self, H, Pm, self.f[a:b], self.r[a:b], self.th[a:b],
                                                       self.turn[a:b], po=True, t_mm=self.t_mm, geometry=g)
            del H, Pm, _
            lit = mode == 1
            lit_frames += lit.any(axis=1).sum()
            lit_bytes += lit.sum()
            dark = dark_plan[cp.asarray(kind)] if self.dark else None
            before.record()
            data, _ = cprime.search(tab, tgt, mode, forced, dark=dark)
            after.record()
            del tgt, mode, forced, dark, lit
            lev = efm.encode(data, CATEGORY_OF[kind], np.ones(b - a, dtype=bool))
            p0, p1 = int(self.pstart_h[a]), int(self.pstart_h[b])
            kernels.back(g, lev, a, self.g_pf, p0, p1 - p0, self.g_pj, self.g_pt, 0.5 * d.row_mm, ex_lo, ex_hi,
                         d.eye_distance_mm, d.k0, d.rho_ref_mm, self.t_mm, Vre, Vim, K2,
                         prof=self.g_prof, n_prof=self.n_prof)
            data.get(out=out[a:b])
            t_search += cp.cuda.get_elapsed_time(before, after) / 1000
            del lev, data, g
        return Vre, Vim, K2, int(lit_frames), int(lit_bytes), t_search

    def run(self, iterations=4, seed=1, chunk=20000, s_percentile=99.0, gamma=0.5, weight_clip=(0.5, 2.0),
            targets=None, w0=None, stopper=None):
        """Weighted GS with `iterations` updates (0 = random superposition only). The weights move by
        (mean sqrt I / sqrt I_j) ** gamma: the binarisation favours strong components ("capture"), so the full step
        (gamma = 1) of WGS for phase-only SLMs overshoots here. Returns the scrambled-domain bytes (F, 91) of the pass
        with the most uniform points, and the history of figures of merit (the chosen pass marked "best").
        targets: (N,) power each point should get relative to the others (a path-traced scene; None: the same for
        all): the loop then evens I_j / targets_j. w0: the starting amplitude weights (None: 1). stopper
        (realholo.stopping.EarlyStop, default from the environment) may end the loop early on cv_points."""
        stopper = stopper or stopping.from_env(self.say)
        rng = np.random.default_rng(seed)
        tab = cprime.Tables()
        efm = FastEfm(cp)
        N, M = self.n_points, max(self.n_pairs, 1)
        phi = cp.asarray(rng.uniform(-np.pi, np.pi, M).astype(np.float32))
        w = cp.ones(N, dtype=cp.float32) if w0 is None else cp.asarray(np.asarray(w0, dtype=np.float32))
        tj = np.ones(N) if targets is None else np.asarray(targets, dtype=np.float64)
        t0 = time.time()
        self.s_full = self.estimate_s_full(w, chunk, s_percentile)
        self.say(f"s_full {self.s_full:.4g} ({time.time() - t0:.1f} s)")
        out = np.zeros((self.F, 91), dtype=np.uint8)
        best = None
        history = []
        lines = self.cloud["line"]
        for it in range(iterations + 1):
            t_it = time.time()
            Vre, Vim, K2, lit_frames, lit_bytes, t_search = self.projection_pass(phi, w, tab, efm, chunk, out)
            # ---- measurement: the power of every point, summed incoherently over its frames
            pw = (Vre * Vre + Vim * Vim) / cp.maximum(K2, 1e-12)
            I = cp.zeros(N, dtype=cp.float32)
            cp.add.at(I, self.g_pj, pw[:self.n_pairs])
            In = cp.asnumpy(I).astype(np.float64)
            seen = (In > 0) & (tj > 0)
            rel = np.zeros(N)
            rel[seen] = In[seen] / tj[seen]
            mean = float(rel[seen].mean()) if seen.any() else 0.0
            cv = float(rel[seen].std() / mean) if mean > 0 else float("nan")
            per_line = np.array([rel[(lines == k) & seen].mean() if np.any((lines == k) & seen) else 0.0
                                 for k in range(int(lines.max()) + 1)])
            eff = float(In.sum() / max(lit_frames * kernels.FRAME_BITS, 1))
            rec = {"iteration": it, "mean_point_power": float(In[seen].mean()) if seen.any() else 0.0, "cv_points": cv,
                   "uniformity": float(1 - (rel[seen].max() - rel[seen].min()) / (rel[seen].max() + rel[seen].min())) if seen.any() else 0.0,
                   "p05_p95": [float(np.percentile(rel[seen], 5)), float(np.percentile(rel[seen], 95))] if seen.any() else [0, 0],
                   "cv_lines": float(per_line.std() / per_line.mean()) if per_line.mean() > 0 else float("nan"),
                   "share_into_points": eff, "lit_frames": lit_frames, "lit_bytes": lit_bytes,
                   "points_seen": int(seen.sum()), "seconds": round(time.time() - t_it, 1),
                   "search_seconds": round(t_search, 1)}
            history.append(rec)
            self.say(f"pass {it} ({'RS' if it == 0 else 'WGS'}): point power cv {cv:.3f}, line cv {rec['cv_lines']:.3f}, "
                     f"share into points {eff:.4f}, lit frames {lit_frames}/{self.F}, {rec['seconds']} s")
            if best is None or cv < best[0]:
                best = (cv, it, out.copy(), In.copy(), cp.asnumpy(w))
            stop = it < iterations and stopper.update(cv)
            if stop:
                rec["early_stop"] = stopper.summary()
            if it < iterations and not stop:
                phi = cp.arctan2(Vim, Vre).astype(cp.float32)
                ratio = np.ones(N)
                ratio[seen] = (np.sqrt(mean / rel[seen])) ** gamma
                ratio = np.clip(ratio, *weight_clip)
                wn = cp.asnumpy(w).astype(np.float64) * ratio
                wn /= math.sqrt(float(np.mean(wn[seen] ** 2))) if seen.any() else 1.0
                w = cp.asarray(wn.astype(np.float32))
            del Vre, Vim, K2, pw, I
            cp.get_default_memory_pool().free_all_blocks()
            if stop:
                break
        _, it_best, data, self.point_power, self.weights = best
        history[it_best]["best"] = True
        self.say(f"kept pass {it_best}")
        return data, history


DEAL_BLOCK_BITS = 3               # points are dealt out to blocks of 8 consecutive turns (see SceneEngine)
PAIR_BUDGET = 60_000_000          # deal="auto" deals out until the pairs are about this many (16 bytes each on the card)


class SceneEngine(Engine):
    """A path-traced scene (realholo.scene): a dense point cloud whose points send different light to different eye
    positions (shading, occlusion, what a mirror or a lens shows): cloud["L"] (N, K) is the radiance of every point
    towards K eye positions spread evenly over the eyebox (cloud["eyes"]).

    What changes with respect to Engine:
      * every point's wave follows its view profile prof_j = sqrt(L_j / max_k L_jk) in the field, the back-projection
        and the SGD's gradient (kernels, K > 0); its weight is w0_j = sqrt(max_k L_jk) (normalised) and its target
        power targets_j = mean_k L_jk, the light it should send over the whole eyebox;
      * the points are dealt out to the turns (deal > 1): a point is written only on the blocks of 8 turns of its class
        (turn // 8 mod deal), so a frame superposes about 1/deal of the 25-50 points a dense surface lets it show:
        fewer fringes per frame for the Viterbi search to follow, and deal times fewer pairs. Blocks of 8 turns still
        run over the whole scale of the lit decision's thresholds (bit-reversed over 32 turns); the eye's vertical
        resolution (~0.1 mm, ~130 turns) mixes the classes again. deal="auto" picks the smallest deal (at most 8)
        that keeps the pairs near PAIR_BUDGET;
      * the pairs are found point by point on a grid of frames (a row of a dense cloud has hundreds of points)."""

    def __init__(self, design, preset, cloud, deal="auto", seed=1, say=print, **kw):
        L = np.asarray(cloud["L"], dtype=np.float64)
        lmax = L.max(axis=1)
        if not np.all(lmax > 0):
            raise ValueError("every point of a scene cloud needs some light towards some eye (realholo.scene drops "
                             "the dark ones)")
        self.deal_request, self.seed = deal, seed
        self.targets = L.mean(axis=1)
        self.w0 = np.sqrt(lmax / float(lmax.mean()))
        self.n_prof = int(L.shape[1])
        self.g_prof = cp.asarray(np.sqrt(L / lmax[:, None]).astype(np.float32).ravel())
        super().__init__(design, preset, cloud, say=say, **kw)

    def _build_pairs(self, tol=2e-3, cell_x=0.25, cell_y=0.025, chunk_points=4000):
        xlo, xhi, ylo, yhi = self.frame_extent()
        c = self.cloud
        half = 0.5 * self.design.row_mm
        xm, ym = 0.5 * (xlo + xhi), 0.5 * (ylo + yhi)
        hx = 0.5 * float(np.max(xhi - xlo)) + tol
        hy = 0.5 * float(np.max(yhi - ylo)) + tol
        x0, y0 = float(xm.min()), float(ym.min())
        ix = np.floor((xm - x0) / cell_x).astype(np.int64)
        iy = np.floor((ym - y0) / cell_y).astype(np.int64)
        nx = int(ix.max()) + 1
        key = iy * nx + ix
        order = np.argsort(key, kind="stable")
        skey = key[order]
        # the deal: about sum_j (footprint + a frame) x (row + a frame's height) x frames per mm2 pairs undealt
        density = self.F / max(float((xm.max() - x0 + 2 * hx) * (ym.max() - y0 + 2 * hy)), 1e-9)
        undealt = float(np.sum((self.fhi - self.flo + 2 * hx) * (2 * half + 2 * hy))) * density
        if self.deal_request == "auto":
            self.deal = int(min(8, max(1, math.ceil(undealt / PAIR_BUDGET))))
        else:
            self.deal = max(1, int(self.deal_request))
        block = ((self.turn >> DEAL_BLOCK_BITS) % self.deal).astype(np.int64)
        cls = np.random.default_rng(self.seed).integers(0, self.deal, self.n_points)
        ycr, flo, fhi = c["ycr"], self.flo, self.fhi
        pf, pj = [], []
        for a in range(0, self.n_points, chunk_points):
            j = np.arange(a, min(self.n_points, a + chunk_points))
            iy_lo = np.floor((ycr[j] - half - hy - y0) / cell_y).astype(np.int64)
            iy_hi = np.floor((ycr[j] + half + hy - y0) / cell_y).astype(np.int64)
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
        pf = np.concatenate(pf) if pf else np.zeros(0, dtype=np.int32)
        pj = np.concatenate(pj) if pj else np.zeros(0, dtype=np.int32)
        by_frame = np.argsort(pf, kind="stable")
        pf, pj = pf[by_frame], pj[by_frame]
        del by_frame
        self.n_pairs = int(pf.size)
        self.pstart_h = np.searchsorted(pf, np.arange(self.F + 1)).astype(np.int64)
        self.pf_h, self.pj_h = pf, pj
        self.g_pstart = cp.asarray(self.pstart_h.astype(np.int32))
        self.g_pf = cp.asarray(pf)
        self.g_pj = cp.asarray(pj)
        pt = np.stack([c["x"], c["y"], c["d"], c["ycr"]], 1).astype(np.float32)
        self.g_pt = cp.asarray(pt)
        self.say(f"points dealt out to {self.deal} class(es) of turns: {self.n_pairs} point-frame pairs "
                 f"(about {undealt / 1e6:.0f} M without dealing)")
