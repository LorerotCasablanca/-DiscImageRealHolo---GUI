"""Wireframe holography on a disc: the line primitive of Astarita et al. (Opt. Express 33, 30162) for a hologram
that controls light along the track only and is looked at from 40-50 cm.

In the paper a line is one astigmatic lens over the whole modulator (a cylindrical lens across the line, a second
one along it for its length), and the eye's pupil takes in the whole aperture. Neither holds on a disc: the marks
shape the light along the track only (across the tracks it fans out), and an eye sees about 0.1 mm of the hologram
through any one image point. What carries over is the idea of one smooth lens per line instead of many random
points:

  * the cylindrical lens is kept in the direction the disc controls: on every turn that crosses the wire's height
    there is one zone plate along the track, centred on the wire where the line of sight from the central eye to
    it crosses that turn. Its focal distance is the wire's depth there, so the wire's tilt in depth is the change
    of focal distance from turn to turn (Eq. 5 of the paper);
  * the second lens is not needed: the zone plate is cut where its rays leave the eyebox, and the wire's length is
    the range of turns that carry it;
  * a wire has a thickness h on the disc. A sync frame at height Y shows one point of the wire, drawn at random
    among those the frame can show: within h/2 of Y and with the frame inside the point's footprint. For a steep
    wire that is practically one point; for a wire along the tracks it is any point within a footprint, which is how
    such a wire, that no cylindrical lens along the track can make, gets filled.

A frame therefore carries one zone plate (a few where wires cross), not the 4 to 16 superposed ones of a point
cloud: the Viterbi search follows one chirped grating instead of a sum of them. On the same target (8 mm cubes,
simulated eye views) the lines came out 1.4 to 1.65 times brighter than with points and the background 0.36 to
0.43 times as bright.
Where wires share frames, the turns are dealt out between them (turn n of 32 goes to the wire whose share of the
threshold scale it falls in), so even there most frames carry one wire.

Levelling is the weighted Gerchberg-Saxton of the paper's cubes, with the weight of a stretch of wire realised as
its share q of lit turns (a binary frame has no amplitude to weight): every pass measures the light each 0.25 mm of
wire gets (kernels.rh_back), sets q so that all stretches get what the poorest 3 % can get fully lit, and takes the
pistons of the frames' wires from the measurement.

The pairing treats the tracks as horizontal. Away from 12 o'clock they are tilted by a (up to 36 degrees at the lower
corners of a full-width patch), and a frame's light fans out across its track, not vertically: a frame dy above a
wire's axis sends the wire's light dy tan(a) (D + d) / d to the side of where the pairing assumes. With dy up to h / 2
that is a few mm at the eyes for thin wires behind the disc (h 0.15 mm, depth 6 mm, a 36 degrees: 3.7 mm), which is
why wires must be thin (MAX_THICKNESS_MM) and a filled area is made of thin wires (target.marker_wires).
"""
import math
import time

import numpy as np

from dvdgrating.holo import cprime
from dvdgrating.holo.channel import CATEGORY_OF, FastEfm

from . import kernels, stopping
from .engine import DARK_PLAN, TURN_THRESHOLD, Patch, band_limits

try:
    import cupy as cp
except ImportError:                                   # pragma: no cover
    cp = None

MAX_THICKNESS_MM = 0.4            # of a wire on the disc (see the module's last paragraph)


def mono_interval(f0, f1, a, b, ra, rb):
    """Where a monotonic function f on [0, 1] lies in [a, b]: (lo, hi), empty when lo > hi. f0, f1: its values at 0
    and 1; ra, rb: the t where it equals a and b (used only when that value is reached inside [0, 1])."""
    inc = f1 >= f0
    lo_i = np.where(f0 >= a, 0.0, np.where(f1 < a, 2.0, ra))
    hi_i = np.where(f1 <= b, 1.0, np.where(f0 > b, -1.0, rb))
    lo_d = np.where(f0 <= b, 0.0, np.where(f1 > b, 2.0, rb))
    hi_d = np.where(f1 >= a, 1.0, np.where(f0 < a, -1.0, ra))
    return np.where(inc, lo_i, lo_d), np.where(inc, hi_i, hi_d)


def wire_interval(p0, p1, h, X, Y, D, ex_lo, ex_hi):
    """(t1, t2) of the points p0 + t (p1 - p0) of a wire that a frame at (X, Y) can show: seen from the central eye
    within h/2 of the frame's height, and sending their light through the frame into the eyebox. Empty: t1 > t2."""
    x0, y0, d0 = p0
    x1, y1, d1 = p1
    dx, dy, dd = x1 - x0, y1 - y0, d1 - d0
    with np.errstate(divide="ignore", invalid="ignore"):
        ya, yb = Y - 0.5 * h, Y + 0.5 * h
        ra = (ya * (D + d0) - D * y0) / (D * dy - ya * dd)
        rb = (yb * (D + d0) - D * y0) / (D * dy - yb * dd)
        lo1, hi1 = mono_interval(D * y0 / (D + d0), D * y1 / (D + d1), ya, yb, ra, rb)
        ca, cb = (ex_lo - X) / D, (ex_hi - X) / D
        sa = (X - x0 - ca * d0) / (dx + ca * dd)
        sb = (X - x0 - cb * d0) / (dx + cb * dd)
        lo2, hi2 = mono_interval((X - x0) / d0, (X - x1) / d1, ca, cb, sa, sb)
    return np.maximum(lo1, lo2), np.minimum(hi1, hi2)


class WireEngine(Patch):
    def __init__(self, design, preset, wires, cloud, bin_mm=0.25, seed=1, say=print, **kw):
        t0 = time.time()
        super().__init__(design, preset, cloud, say=say, **kw)
        self.wires = wires
        self._build_pairs(bin_mm, seed)
        say(f"patch {self.box_rel[1] - self.box_rel[0]:.2f} x {self.box_rel[3] - self.box_rel[2]:.2f} mm, "
            f"{len(self.pieces.pieces)} turns, {self.F} sync frames, {len(wires['h'])} wires in {self.n_bins} stretches, "
            f"{self.n_pairs} wire-frame pairs ({time.time() - t0:.1f} s)")

    # ------------------------------------------------------------ which frame can show which point of which wire
    def _build_pairs(self, bin_mm, seed, low_percentile=3.0):
        d = self.design
        D = d.eye_distance_mm
        ex_lo, ex_hi = d.eyebox_rel
        cx, cy = d.center_mm
        mid = self.th + 744 * self.t_mm / self.r
        xm = self.r * np.sin(mid) - cx
        ym = self.r * np.cos(mid) - cy
        rng = np.random.default_rng(seed)
        W = self.wires
        pf, pb, pxyz, ps = [], [], [], []
        bin_len, bin_fixed, bin_wire = [], [], []
        for l in range(len(W["h"])):
            p0, p1, h = W["p0"][l], W["p1"][l], float(W["h"][l])
            if p0[2] * p1[2] <= 0 or min(abs(p0[2]), abs(p1[2])) < d.d_min_mm:
                raise ValueError(f"wire {l} touches or crosses the disc plane (depths {p0[2]:.2f}, {p1[2]:.2f} mm): "
                                 f"keep every wire at least {d.d_min_mm} mm on one side")
            if h > MAX_THICKNESS_MM:
                raise ValueError(f"wire {l} is {h:.2f} mm thick: more than {MAX_THICKNESS_MM} mm is not drawn "
                                 f"correctly where the tracks are tilted; build a filled area from thin wires")
            s0, s1 = D / (D + p0[2]), D / (D + p1[2])
            xc0, yc0, xc1, yc1 = p0[0] * s0, p0[1] * s0, p1[0] * s1, p1[1] * s1
            ends = [x + (e - x) * dep / (D + dep) for x, dep in ((p0[0], p0[2]), (p1[0], p1[2])) for e in (ex_lo, ex_hi)]
            cand = np.flatnonzero((ym >= min(yc0, yc1) - 0.5 * h - 0.02) & (ym <= max(yc0, yc1) + 0.5 * h + 0.02)
                                  & (xm >= min(ends) - 0.12) & (xm <= max(ends) + 0.12))
            t1, t2 = wire_interval(p0, p1, h, xm[cand], ym[cand], D, ex_lo, ex_hi)
            ok = t2 >= t1
            cand, t1, t2 = cand[ok], t1[ok], t2[ok]
            t = t1 + rng.random(cand.size) * (t2 - t1)
            q = p0[None, :] + t[:, None] * (p1 - p0)[None, :]
            s = D / (D + q[:, 2])
            length = math.hypot(xc1 - xc0, yc1 - yc0)
            nb = max(1, int(round(length / bin_mm)))
            along = np.hypot(q[:, 0] * s - xc0, q[:, 1] * s - yc0) / max(length, 1e-9)
            b = np.minimum((along * nb).astype(np.int64), nb - 1)
            # a frame near an end of the wire can show less of it than one in the middle, and would put all its
            # light on that little: it is written for a share of the turns only, as large as what it can show
            # against the most any frame of the same stretch can. Every point then gets the same light from every
            # frame it is seen through, that is towards every eye
            span = t2 - t1
            most = np.zeros(nb)
            np.maximum.at(most, b, span)
            ps.append(np.where(most[b] > 0, span / np.maximum(most[b], 1e-30), 1.0))
            pf.append(cand)
            pb.append(len(bin_len) + b)
            pxyz.append(q.astype(np.float32))
            bin_len += [max(length, bin_mm) / nb] * nb
            bin_fixed += [bool(W["fixed"][l])] * nb
            bin_wire += [l] * nb
        pf = np.concatenate(pf)
        order = np.argsort(pf, kind="stable")
        self.pair_frame = pf[order]
        self.pair_bin = np.concatenate(pb)[order]
        self.pair_xyz = np.concatenate(pxyz)[order]
        self.pair_share = np.concatenate(ps)[order]
        self.pair_first = np.searchsorted(self.pair_frame, self.pair_frame, side="left")
        self.n_pairs = int(pf.size)
        self.bin_len = np.asarray(bin_len)
        self.bin_fixed = np.asarray(bin_fixed, dtype=bool)
        self.bin_wire = np.asarray(bin_wire)
        self.n_bins = self.bin_len.size
        self.bin_count = np.bincount(self.pair_bin, weights=self.pair_share, minlength=self.n_bins)
        # the threshold of every frame: its turn's, of 32 in bit-reversed order, and a sixty-fourth of jitter
        self.tau = TURN_THRESHOLD[self.turn & 31] + (rng.random(self.F) - 0.5) / 32
        self.free = ~self.bin_fixed & (self.bin_count > 0)
        dens = self.bin_count / self.bin_len
        ref = np.percentile(dens[self.free], low_percentile) if self.free.any() else 1.0
        self.q0 = np.where(self.bin_fixed, 1.0, np.clip(ref / np.maximum(dens, 1e-9), 0.0, 1.0))

    def _active(self, q):
        """The pairs whose wire is written on their frame: within a frame the wires take consecutive stretches of
        the threshold scale, as long as their shares of lit turns (the stretch's, times the pair's own; wrapping
        round when they sum to more than 1)."""
        qp = q[self.pair_bin] * self.pair_share
        start = np.cumsum(qp) - qp
        return np.mod(self.tau[self.pair_frame] - (start - start[self.pair_first]), 1.0) < qp

    # ------------------------------------------------------------ weighted Gerchberg-Saxton
    def run(self, iterations=4, seed=1, chunk=20000, gamma=0.8, low_percentile=3.0, stopper=None, progress=None):
        """`iterations` updates of pistons and shares after the first pass (0: random superposition). Returns the
        scrambled-domain bytes (F, 91) of the last pass and the history of figures of merit. stopper
        (realholo.stopping.EarlyStop, default from the environment) may end the loop early on cv_stretches.
        progress(done, total), if supplied, reports completed active frames within each pass."""
        stopper = stopper or stopping.from_env(self.say)
        rng = np.random.default_rng(seed)
        tab = cprime.Tables()
        efm = FastEfm(cp)
        dark_plan = cp.asarray(DARK_PLAN)
        d = self.design
        ex_lo, ex_hi = d.eyebox_rel
        phi = rng.uniform(-np.pi, np.pi, max(self.n_pairs, 1)).astype(np.float32)
        q = self.q0.copy()
        free = self.free
        out = DARK_PLAN[self.kind]
        written = np.zeros(0, dtype=np.int64)
        history = []
        for it in range(iterations + 1):
            t_it = time.time()
            out[written] = DARK_PLAN[self.kind[written]]
            ia = np.flatnonzero(self._active(q))
            frames_a, inv = np.unique(self.pair_frame[ia], return_inverse=True)
            nF, n = int(frames_a.size), int(ia.size)
            pstart = np.searchsorted(inv, np.arange(nF + 1))
            g_pstart = cp.asarray(pstart.astype(np.int32))
            g_pf = cp.asarray(inv.astype(np.int32))
            g_pj = cp.arange(n, dtype=cp.int32)
            pt = np.zeros((n, 4), dtype=np.float32)
            pt[:, :3] = self.pair_xyz[ia]
            g_pt = cp.asarray(pt)
            g_phi = cp.asarray(phi[ia])
            g_w = cp.ones(n, dtype=cp.float32)
            Vre, Vim, K2 = (cp.zeros(max(n, 1), dtype=cp.float32) for _ in range(3))
            lit_bytes = 0
            if progress:
                progress(0, nF)
            for a in range(0, nF, chunk):
                b = min(nF, a + chunk)
                idx = frames_a[a:b]
                kind = self.kind[idx]
                g = kernels.frame_geometry(self.r[idx], self.th[idx], d.center_mm, self.lamp, d.k0)
                H, P = kernels.field(g, b - a, self.t_mm, g_pstart[a:b + 1], g_pj, g_phi, g_pt, g_w, 1e9, ex_lo, ex_hi,
                                     d.eye_distance_mm, d.k0, d.rho_ref_mm)
                lit = cp.where(P > 0, cp.float32(2.0), cp.float32(-1.0))       # a bit is lit where a wire's fringes are
                del P
                tgt, mode, forced, _ = cprime.frame_inputs(self, H, lit, self.f[idx], self.r[idx], self.th[idx],
                                                           self.turn[idx], 0.0, po=True, t_mm=self.t_mm, geometry=g)
                del H, lit, _
                lit_bytes += (mode == 1).sum()
                data, _ = cprime.search(tab, tgt, mode, forced, dark=dark_plan[cp.asarray(kind)])
                del tgt, mode, forced
                lev = efm.encode(data, CATEGORY_OF[kind], np.ones(b - a, dtype=bool))
                p0, p1 = int(pstart[a]), int(pstart[b])
                kernels.back(g, lev, a, g_pf, p0, p1 - p0, g_pj, g_pt, 1e9, ex_lo, ex_hi, d.eye_distance_mm, d.k0,
                             d.rho_ref_mm, self.t_mm, Vre, Vim, K2)
                out[idx] = cp.asnumpy(data)
                del lev, data, g
                if progress:
                    progress(b, nF)
            written = frames_a
            energy = cp.asnumpy((Vre * Vre + Vim * Vim) / cp.maximum(K2, 1e-12)).astype(np.float64)[:n]
            light = np.bincount(self.pair_bin[ia], weights=energy, minlength=self.n_bins) / self.bin_len
            cap = light / np.maximum(q, 1e-9)                    # what the stretch would get fully lit
            level = float(np.percentile(cap[free], low_percentile))
            rec = {"iteration": it,
                   "cv_stretches": float(light[free].std() / light[free].mean()),
                   "stretches_below_80pct": float((light[free] < 0.8 * level).mean()),
                   "level": level, "mean_share_of_lit_turns": float(np.average(q[free], weights=self.bin_len[free])),
                   "light_per_lit_frame": float(energy.sum() / max(nF * kernels.FRAME_BITS, 1)),
                   "lit_frames": nF, "lit_bytes": int(lit_bytes), "active_pairs": n,
                   "pairs_per_lit_frame": round(n / max(nF, 1), 3), "seconds": round(time.time() - t_it, 1)}
            history.append(rec)
            self.say(f"pass {it} ({'RS' if it == 0 else 'WGS'}): stretches cv {rec['cv_stretches']:.3f}, "
                     f"{rec['stretches_below_80pct'] * 100:.1f} % below 80 % of the level, share of lit turns "
                     f"{rec['mean_share_of_lit_turns']:.3f}, light per lit frame {rec['light_per_lit_frame']:.3f}, "
                     f"lit frames {nF}/{self.F} ({rec['pairs_per_lit_frame']} wires each), {rec['seconds']} s")
            stop = it < iterations and stopper.update(rec["cv_stretches"])
            if stop:
                rec["early_stop"] = stopper.summary()
            if it < iterations and not stop:
                phi[ia] = cp.asnumpy(cp.arctan2(Vim, Vre))[:n]
                want = np.clip(level / np.maximum(cap, 1e-30), 0.0, 1.0)
                q[free] = np.clip(q[free] * (want[free] / np.maximum(q[free], 1e-9)) ** gamma, 1e-3, 1.0)
            del Vre, Vim, K2, g_pt, g_phi, g_pf, g_pj, g_w, g_pstart
            cp.get_default_memory_pool().free_all_blocks()
            if stop:
                break
        self.q, self.light = q, light
        return out, history

    def band_check(self):
        """The u range the wires need and the range the dark filler leaves free."""
        lo, hi = self.u_range()
        b_lo, b_hi = band_limits(self.design.wavelength_nm, self.preset.channel_bit_nm)
        return {"u_min": round(lo, 4), "u_max": round(hi, 4), "band_lo": round(b_lo, 4), "band_hi": round(b_hi, 4),
                "inside": bool(lo >= b_lo and hi <= b_hi)}
