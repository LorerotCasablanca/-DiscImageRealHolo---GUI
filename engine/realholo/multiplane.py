"""Layer-based multi-plane Gerchberg-Saxton (experimental), for the point engines (Engine, SceneEngine).

Multi-plane GS for 3D targets constrains a hologram against a stack of planes at different depths, one plane at a
time (the sequential, or "ping-pong", form): propagate the hologram to plane k, impose plane k's amplitudes and keep
the propagated phase, come back, go on with plane k + 1. Light that the other planes defocus into plane k is pushed
out at every step, at the price of many passes.

A disc patch is millions of EFMPlus-coded frames along a spiral, not a pixel grid: no FFT propagation reaches its
planes. Here, as in the engine's 3D WGS (realholo.engine.Engine.run), the planes are sampled by the target's points:
  * the points are grouped into `layers` slabs of equal thickness between the nearest and the deepest point (empty
    slabs dropped); the points keep their exact depths (no 2.5D flattening);
  * every pass computes the whole hologram from all the points (their pistons and weights), projects it onto what a
    DVD-R burner writes (the lit decision and the EFMPlus Viterbi search, exactly as Engine.run) and measures what
    every point receives through every frame (V_p, K2_p): the light the other layers take or scatter is in that
    measurement;
  * then only ONE layer is constrained: its points' pistons take the phase of the measured field (phi_p <- arg V_p)
    and their weights move towards the common mean brightness (w_j <- w_j (mean / I_j) ** (gamma / 2), clipped), as
    in WGS; the other layers keep their pistons and weights for that pass;
  * the layers are swept near -> far, then far -> near (ping-pong), one layer per pass.

Against the 3D WGS, which updates every point in every pass: one pass costs the same (one projection), but a layer
is updated once per sweep, so it needs about `layers` times as many passes to move every point as often. Whether it
ends more even, or evens the layers better, depends on the target: this is an experiment, which is why every pass
records the figures of every layer. The pass with the most even points is kept, as in WGS; early stopping waits at
least one full sweep.
"""
import math
import time

import numpy as np

from dvdgrating.holo import cprime
from dvdgrating.holo.channel import CATEGORY_OF, FastEfm

from . import kernels, stopping
from .engine import DARK_PLAN, SMOOTH_BITS

try:
    import cupy as cp
except ImportError:                                   # pragma: no cover
    cp = None


def depth_layers(depth, layers):
    """Layer index (0 = nearest) of every point: slabs of equal thickness, the empty ones dropped. Returns the
    index (N,) and the [near, far] depth of every layer, mm."""
    depth = np.asarray(depth, dtype=np.float64)
    layers = max(int(layers), 1)
    lo, hi = float(depth.min()), float(depth.max())
    if hi - lo < 1e-9 or layers == 1:
        return np.zeros(depth.size, dtype=np.int16), [[round(lo, 3), round(hi, 3)]]
    edges = np.linspace(lo, hi, layers + 1)
    raw = np.clip(np.searchsorted(edges, depth, side="right") - 1, 0, layers - 1)
    used = np.unique(raw)
    remap = np.full(layers, -1, dtype=np.int64)
    remap[used] = np.arange(used.size)
    index = remap[raw].astype(np.int16)
    ranges = [[round(float(edges[k]), 3), round(float(edges[k + 1]), 3)] for k in used]
    return index, ranges


def sweep(n_layers, step):
    """The layer constrained after pass `step` (1, 2, ...): near -> far, then far -> near."""
    s, k = divmod(step - 1, n_layers)
    return k if s % 2 == 0 else n_layers - 1 - k


def _pass(eng, phi, w, tab, efm, chunk, out):
    """One projection of the whole hologram and the measurement of every point through every frame."""
    d = eng.design
    ex_lo, ex_hi = d.eyebox_rel
    M = max(eng.n_pairs, 1)
    Vre = cp.zeros(M, dtype=cp.float32)
    Vim = cp.zeros(M, dtype=cp.float32)
    K2 = cp.zeros(M, dtype=cp.float32)
    lit_frames = lit_bytes = 0
    t_search = 0.0
    for a in range(0, eng.F, chunk):
        b = min(eng.F, a + chunk)
        g, H, P = eng._field(a, b, phi, w)
        Pm = kernels.box_mean(P, SMOOTH_BITS)
        del P
        fr, kind = eng.f[a:b], eng.kind[a:b]
        tgt, mode, forced, _ = cprime.frame_inputs(eng, H, Pm, fr, eng.r[a:b], eng.th[a:b], eng.turn[a:b], 0.0,
                                                   po=True, t_mm=eng.t_mm)
        del H, Pm
        lit = mode == 1
        lit_frames += int(lit.any(axis=1).sum())
        lit_bytes += int(lit.sum())
        dark = cp.asarray(DARK_PLAN[kind]) if eng.dark else None
        ts = time.time()
        data, _ = cprime.search(tab, tgt, mode, forced, dark=dark)
        cp.cuda.Device().synchronize()
        t_search += time.time() - ts
        del tgt, mode, forced, dark
        lev = efm.encode(data, CATEGORY_OF[kind], np.ones(b - a, dtype=bool))
        p0, p1 = int(eng.pstart_h[a]), int(eng.pstart_h[b])
        kernels.back(g, lev, a, eng.g_pf, p0, p1 - p0, eng.g_pj, eng.g_pt, 0.5 * d.row_mm, ex_lo, ex_hi,
                     d.eye_distance_mm, d.k0, d.rho_ref_mm, eng.t_mm, Vre, Vim, K2,
                     prof=eng.g_prof, n_prof=eng.n_prof)
        out[a:b] = cp.asnumpy(data)
        del lev, data, g
    return Vre, Vim, K2, lit_frames, lit_bytes, t_search


def run_layers(eng, layers=4, iterations=4, seed=1, chunk=20000, s_percentile=99.0, gamma=0.5,
               weight_clip=(0.5, 2.0), targets=None, w0=None, stopper=None):
    """Layer-based multi-plane GS with `iterations` layer updates after the random-superposition pass. Same
    arguments and returns as Engine.run (the bytes (F, 91) of the most even pass and the history); also sets
    eng.point_power, eng.weights and eng.layer_info."""
    stopper = stopper or stopping.from_env(eng.say)
    say = eng.say
    rng = np.random.default_rng(seed)
    tab = cprime.Tables()
    efm = FastEfm(cp)
    N, M = eng.n_points, max(eng.n_pairs, 1)
    layer, ranges = depth_layers(eng.cloud["d"], layers)
    L = len(ranges)
    counts = np.bincount(layer, minlength=L)
    g_pair_layer = cp.asarray(layer)[eng.g_pj] if eng.n_pairs else cp.zeros(1, dtype=cp.int16)
    eng.layer_info = {"layers_requested": int(layers), "layers": L, "depth_mm": ranges,
                      "points": [int(c) for c in counts], "order": "near to far, then far to near"}
    say("multi-plane GS (experimental): " + ", ".join(
        f"layer {k + 1} at {r[0]:+.1f}..{r[1]:+.1f} mm ({c} points)" for k, (r, c) in enumerate(zip(ranges, counts))))
    if L == 1:
        say("multi-plane GS: the target has a single depth layer: every pass updates all of it, as the 3D WGS does")
    if stopper.patience < L:
        say(f"multi-plane GS: early stopping waits for a full sweep ({L} passes) instead of {stopper.patience}")
        stopper.patience = L
    phi = cp.asarray(rng.uniform(-np.pi, np.pi, M).astype(np.float32))
    w = cp.ones(N, dtype=cp.float32) if w0 is None else cp.asarray(np.asarray(w0, dtype=np.float32))
    tj = np.ones(N) if targets is None else np.asarray(targets, dtype=np.float64)
    t0 = time.time()
    eng.s_full = eng.estimate_s_full(w, chunk, s_percentile)
    say(f"s_full {eng.s_full:.4g} ({time.time() - t0:.1f} s)")
    out = np.zeros((eng.F, 91), dtype=np.uint8)
    best = None
    history = []
    lines = eng.cloud["line"]
    for it in range(iterations + 1):
        t_it = time.time()
        Vre, Vim, K2, lit_frames, lit_bytes, t_search = _pass(eng, phi, w, tab, efm, chunk, out)
        pw = (Vre * Vre + Vim * Vim) / cp.maximum(K2, 1e-12)
        I = cp.zeros(N, dtype=cp.float32)
        cp.add.at(I, eng.g_pj, pw[:eng.n_pairs])
        In = cp.asnumpy(I).astype(np.float64)
        seen = (In > 0) & (tj > 0)
        rel = np.zeros(N)
        rel[seen] = In[seen] / tj[seen]
        mean = float(rel[seen].mean()) if seen.any() else 0.0
        cv = float(rel[seen].std() / mean) if mean > 0 else float("nan")
        per_line = np.array([rel[(lines == k) & seen].mean() if np.any((lines == k) & seen) else 0.0
                             for k in range(int(lines.max()) + 1)])
        per_layer = []
        for k in range(L):
            s = seen & (layer == k)
            m = float(rel[s].mean()) if s.any() else 0.0
            per_layer.append({"mean_rel": round(m / mean, 4) if mean > 0 else 0.0,
                              "cv": round(float(rel[s].std() / m), 4) if m > 0 else None, "seen": int(s.sum())})
        layer_means = np.array([p["mean_rel"] for p in per_layer])
        eff = float(In.sum() / max(lit_frames * kernels.FRAME_BITS, 1))
        nxt = sweep(L, it + 1) if it < iterations else None
        rec = {"iteration": it, "mean_point_power": float(In[seen].mean()) if seen.any() else 0.0, "cv_points": cv,
               "uniformity": float(1 - (rel[seen].max() - rel[seen].min()) / (rel[seen].max() + rel[seen].min()))
               if seen.any() else 0.0,
               "p05_p95": [float(np.percentile(rel[seen], 5)), float(np.percentile(rel[seen], 95))]
               if seen.any() else [0, 0],
               "cv_lines": float(per_line.std() / per_line.mean()) if per_line.mean() > 0 else float("nan"),
               "cv_layers": float(layer_means.std() / layer_means.mean()) if layer_means.mean() > 0 else float("nan"),
               "layers": per_layer, "share_into_points": eff, "lit_frames": lit_frames, "lit_bytes": lit_bytes,
               "points_seen": int(seen.sum()), "seconds": round(time.time() - t_it, 1),
               "search_seconds": round(t_search, 1)}
        history.append(rec)
        say(f"pass {it} ({'RS' if it == 0 else 'MPGS'}): point power cv {cv:.3f}, line cv {rec['cv_lines']:.3f}, "
            f"layer brightness " + " ".join(f"{m:.2f}" for m in layer_means)
            + f", share into points {eff:.4f}, lit frames {lit_frames}/{eng.F}, {rec['seconds']} s")
        if best is None or cv < best[0]:
            best = (cv, it, out.copy(), In.copy(), cp.asnumpy(w))
        stop = it < iterations and stopper.update(cv)
        if stop:
            rec["early_stop"] = stopper.summary()
        if it < iterations and not stop:
            rec["next_layer"] = nxt
            in_k = g_pair_layer == nxt
            phi = cp.where(in_k, cp.arctan2(Vim, Vre), phi).astype(cp.float32)
            ratio = np.ones(N)
            upd = seen & (layer == nxt)
            ratio[upd] = (np.sqrt(mean / rel[upd])) ** gamma
            ratio = np.clip(ratio, *weight_clip)
            wn = cp.asnumpy(w).astype(np.float64) * ratio
            wn /= math.sqrt(float(np.mean(wn[seen] ** 2))) if seen.any() else 1.0
            w = cp.asarray(wn.astype(np.float32))
            del in_k
        del Vre, Vim, K2, pw, I
        cp.get_default_memory_pool().free_all_blocks()
        if stop:
            break
    _, it_best, data, eng.point_power, eng.weights = best
    history[it_best]["best"] = True
    say(f"kept pass {it_best}")
    return data, history
