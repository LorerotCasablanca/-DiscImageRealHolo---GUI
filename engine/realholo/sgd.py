"""Binary SGD for the disc, the way Binary Path Tracing finds the DMD frames (binpath.binarize.encode_binary,
binpath.recon.refine_intensity_binary, binpath.sequential), with the EFMPlus Viterbi search as the binarisation.

On a DMD every mirror is free and the binarisation is a threshold. On a disc a sync frame can only hold byte sequences
the recorder writes exactly, and the binarisation is the Viterbi search of Disc Diffraction Studio (cprime.search):
of those sequences, the one that maximises sum_s z(s) b(s) for a per-bit target z. It takes the place of "z > 0" in
the straight-through estimator:

    forward   b = Viterbi(z): the channel levels +-1 of the chosen bytes (efm.encode)
    backward  dL/dz = dL/db * tanh'(z / T) / T on the bits of lit bytes (the others are filler or not ours)

with Adam on the logits z. They start from the hologram's own fringes, z = z_init H (H normalised as for the search):
the "Lee pattern" of the disc. As on the DMD there are two losses:

  complex (stage 1, as encode_binary): a frame's light inside the band of grating periods that reach the eyebox,
      rec = P+ b (P+: the band u_lo..u_hi of the frame's spectrum, the disc's "iris"), against the band of the target
      fringes t = P+ (H lit), with the closed-form complex scale s = <rec, t> / |rec|^2 of the frame (it absorbs
      1/pi and the frame's random sign):  err_f = |s rec - t|^2 / |t|^2,  eff_f = |rec|^2 / 1488,
      loss = sum_f err_f + w_eff (1 - eff_f);
  intensity (stage 2, as refine_intensity_binary): what the eye adds up, the power each point gets from the frames,
      I_j = sum_p |V_p|^2 / K2_p (kernels.rh_back), against the target T_j (path-traced, or even for line drawings):
      loss = sum_j (I_j^gamma - T_j^gamma)^2 / sum_j T_j^(2 gamma) + w_eff (1 - eff),  eff = sum_p I_p / lit bits,
      with dL/db from kernels.rh_grad.

The recorder gives every frame a random sign, so the eye adds the frames' intensities, exactly as it adds a DMD's
bit-planes; and a patch has millions of frames. They are optimised in groups of consecutive frames (along the
spiral: a group is a band of turns) with the sequential compensation of binpath.sequential. Pass 0 (the Viterbi of
the fringes, no optimisation) gives I0 and the image -> target scale s = sum I0 T / sum I0^2 (fit_global_scale), so
the fixed target is T_hat = brightness T / s. Group g then aims at
    T_jg = max(T_hat_j k_jg / k_j + alpha E_j k_jg / k_j,rem, 0),   E_j = sum_{g' < g} (T_hat_j k_jg' / k_j - I_jg')
with k_jg the capacity of point j in group g (the sum of K2 over its pairs there), k_j its total and k_j,rem what is
left in this and the later groups: every point's error so far is diffused into its frames still to come (alpha = 0:
independent groups). Each group keeps the bytes of its iteration with the lowest loss (iteration 0 is the plain
Viterbi of the fringes), so the SGD never ends worse than the projection it starts from.

What the disc changes, measured on cube clouds (the runs behind the defaults):
  * the grey level of a point is its share of lit turns, set by the lit decision from the points' amplitudes, and no
    bit flip inside a lit byte can change it. So the amplitudes are variables too, moved first (amp_iters full
    passes, see optimize): from uniform weights to targets in a 3:1 ratio the fit error went 0.21 -> 0.003 in four
    passes (a weighted GS with the same budget: 0.004), and the bit SGD then took another ~20 % off (Adam step 0.2);
    on path-traced scenes the amplitudes do nearly all of it (fit error 0.0154 -> 0.0005 on the mirror / magnifier
    showcase) and the bit SGD adds 2-6 % (best with steps of 0.02-0.05: the default is 0.05);
  * the complex stage finds nothing to improve: unlike Lee's threshold on a DMD, the Viterbi search already gives the
    realisable frame with the highest correlation with the fringes, which is the complex loss up to its scale, and
    every step away from it raised the loss. It is kept (complex_iters, default 0) for parity with the DMD.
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

FRAME_BITS = kernels.FRAME_BITS
SYNC_BITS = 32                    # a frame's first 32 channel bits are its SYNC code; then 91 bytes x 16 bits


def band_mask(wavelength_mm, t_mm, u_lo, u_hi, n=FRAME_BITS):
    """(n,) complex64 on the card: 1 on the FFT bins of a frame whose grating period sends light into u_lo..u_hi
    (u = lambda f / t for f cycles per bit; the +1 order only)."""
    u = cp.fft.fftfreq(n) * (wavelength_mm / t_mm)
    return ((u >= u_lo) & (u <= u_hi)).astype(cp.complex64)


def p_plus(x, mask):
    """The band of every frame (rows of x): P+ x."""
    return cp.fft.ifft(cp.fft.fft(x, axis=-1) * mask, axis=-1).astype(cp.complex64)


def complex_loss_grad(lev, t, t_energy, mask, w_eff):
    """Stage 1 of a group: (err, eff) per frame and dL/db (G, 1488) of sum_f err_f + w_eff (1 - eff_f) (the
    manual adjoint of binpath.binarize._complex_loss_grad, with P+ for the window filter)."""
    rec = p_plus(lev.astype(cp.float32), mask)
    rec_energy = (cp.abs(rec) ** 2).sum(axis=1)
    s = (rec.conj() * t).sum(axis=1) / cp.maximum(rec_energy, 1e-30)
    r = s[:, None] * rec - t
    adj = p_plus((s.conj() / t_energy)[:, None] * r - (w_eff / FRAME_BITS) * rec, mask)
    err = (cp.abs(r) ** 2).sum(axis=1) / t_energy
    return err, rec_energy / FRAME_BITS, 2.0 * adj.real


class Adam:
    """Adam on a cupy array (in place), as torch.optim.Adam with its defaults."""

    def __init__(self, z, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.z, self.lr, self.b1, self.b2, self.eps = z, lr, b1, b2, eps
        self.m = cp.zeros_like(z)
        self.v = cp.zeros_like(z)
        self.t = 0

    def step(self, g):
        self.t += 1
        self.m *= self.b1
        self.m += (1 - self.b1) * g
        self.v *= self.b2
        self.v += (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        self.z -= self.lr * mh / (cp.sqrt(vh) + self.eps)


def _scatter(n, idx, vals):
    out = cp.zeros(n, dtype=cp.float32)
    cp.add.at(out, idx, vals)
    return out


def fit_error(I, T):
    """1 - <I, T>^2 / (|I|^2 |T|^2): the squared error left after the best scale, relative to |T|^2 (0 = the
    targets up to a factor)."""
    I, T = np.asarray(I, dtype=np.float64), np.asarray(T, dtype=np.float64)
    den = float((I * I).sum() * (T * T).sum())
    return float(1.0 - (I * T).sum() ** 2 / den) if den > 0 else float("nan")


def _figures(I, T):
    """cv of I / T over the points not darker than 5 % of the brightest (near-black ones sit on the binarisation's
    noise floor and would dominate it), and the fit error over all."""
    seen = (T > 0) & (I > 0)
    bright = seen & (T >= 0.05 * float(np.percentile(T[seen], 99))) if seen.any() else seen
    rel = I[bright] / T[bright]
    m = float(rel.mean()) if rel.size else 0.0
    return {"cv_points": float(rel.std() / m) if m > 0 else float("nan"), "fit_error": fit_error(I, T),
            "points_seen": int(seen.sum())}


def optimize(eng, w, phi, targets, amp_iters=4, amp_lr=0.5, amp_clip=0.7, complex_iters=0, intensity_iters=6,
             group=10000, alpha=1.0, lr=0.05, w_eff=0.0, z_init=0.2, temperature=1.0, gamma=1.0, brightness=1.0,
             chunk=20000, s_percentile=99.0, say=print, stopper=None, progress=None):
    """Bytes (F, 91) of every frame of an Engine (or SceneEngine) and the history, by the binary SGD of the module's
    text. w: (N,) cupy amplitude weights of the points, phi: (n_pairs,) cupy pistons (the random phases, like the
    GRF of the DMD), targets: (N,) the power each point should get (any scale).

    amp_iters full passes first move the points' amplitudes (the lit decision, i.e. the share of lit turns, is the
    disc's grey level, and flipping bits inside lit bytes cannot change it): the straight-through gradient of the
    intensity loss with respect to log w_j, preconditioned by its Gauss-Newton curvature (I_j grows as w_j^2), is
    the step -amp_lr / 2 log(I_j / (c T_j)) with the best global scale c (clipped to +-amp_clip). On this variable
    it is the weight update of a weighted GS, without its phase retrieval: the pistons stay random. stopper
    (realholo.stopping.EarlyStop, default from the environment) may end the amplitude passes early on fit_error."""
    stopper = stopper or stopping.from_env(say)
    tab = cprime.Tables()
    efm = FastEfm(cp)
    dark_plan = cp.asarray(DARK_PLAN)
    d = eng.design
    ex_lo, ex_hi = d.eyebox_rel
    N, M = eng.n_points, eng.n_pairs
    half_row = 0.5 * d.row_mm
    T = np.asarray(targets, dtype=np.float64)
    t_start = time.time()
    eng.s_full = eng.estimate_s_full(w, chunk, s_percentile)
    say(f"s_full {eng.s_full:.4g} ({time.time() - t_start:.1f} s)")

    def inputs(a, b, wv=None):
        g, H, P = eng._field(a, b, phi, w if wv is None else wv)
        Pm = kernels.box_mean(P, SMOOTH_BITS)
        del P
        tgt, mode, forced, lit = cprime.frame_inputs(eng, H, Pm, eng.f[a:b], eng.r[a:b], eng.th[a:b], eng.turn[a:b],
                                                     0.0, po=True, t_mm=eng.t_mm, geometry=g)
        return g, H, tgt, mode, forced, lit

    def channel_inputs(a, b):
        kind = eng.kind[a:b]
        return dark_plan[cp.asarray(kind)], cp.asarray(CATEGORY_OF[kind]), cp.ones(b - a, dtype=bool)

    def project(z, mode, forced, dark, categories, start):
        data, _ = cprime.search(tab, z, mode, forced, dark=dark)
        return data, efm.encode(data, categories, start)

    def measure(g, lev, a, p0, p1):
        n = p1 - p0
        Vre, Vim, K2 = (cp.zeros(max(n, 1), dtype=cp.float32) for _ in range(3))
        kernels.back(g, lev, a, eng.g_pf, p0, n, eng.g_pj, eng.g_pt, half_row, ex_lo, ex_hi, d.eye_distance_mm, d.k0,
                     d.rho_ref_mm, eng.t_mm, Vre, Vim, K2, prof=eng.g_prof, n_prof=eng.n_prof, out_base=p0)
        return Vre[:n], Vim[:n], K2[:n]

    # ---- full passes: the Viterbi of the fringes ("Lee"), the measured powers (and, once, every pair's capacity)
    K2_all = cp.zeros(max(M, 1), dtype=cp.float32)

    def full_pass(wv, capacities=False):
        out_p = np.zeros((eng.F, 91), dtype=np.uint8)
        I_p = cp.zeros(N, dtype=cp.float32)
        lf = 0
        for a in range(0, eng.F, chunk):
            b = min(eng.F, a + chunk)
            g, H, tgt, mode, forced, _ = inputs(a, b, wv)
            del H
            lf += (mode == 1).any(axis=1).sum()
            data, lev = project(tgt, mode, forced, *channel_inputs(a, b))
            data.get(out=out_p[a:b])
            p0, p1 = int(eng.pstart_h[a]), int(eng.pstart_h[b])
            if p1 > p0:
                Vre, Vim, K2 = measure(g, lev, a, p0, p1)
                if capacities:
                    K2_all[p0:p1] = K2
                I_p += _scatter(N, eng.g_pj[p0:p1], (Vre * Vre + Vim * Vim) / cp.maximum(K2, 1e-12))
            del g, tgt, mode, forced, data, lev
        return out_p, cp.asnumpy(I_p).astype(np.float64), int(lf)

    def record(stage, I_p, lf, t_from):
        rec = {"stage": stage, **_figures(I_p, T), "share_into_points": float(I_p.sum() / max(lf * FRAME_BITS, 1)),
               "lit_frames": lf, "seconds": round(time.time() - t_from, 1)}
        say(f"{stage}: point power cv {rec['cv_points']:.3f}, fit error {rec['fit_error']:.4f}, share into points "
            f"{rec['share_into_points']:.4f}, lit frames {lf}/{eng.F}, {rec['seconds']} s")
        return rec

    t0 = time.time()
    out, I0n, lit_frames = full_pass(w, capacities=True)
    rec0 = record("pass 0, Viterbi of the fringes (Lee)", I0n, lit_frames, t0)
    eff0 = rec0["share_into_points"]
    history = [rec0]

    # ---- amplitude stage: preconditioned gradient steps on the points' log-amplitudes, a full pass each
    best = (rec0["fit_error"], 0, out, I0n, w, lit_frames)
    seen = T > 0
    w_rms = math.sqrt(float(np.mean(cp.asnumpy(w)[seen] ** 2)))
    w_a, I_a = w, I0n
    stopper.update(rec0["fit_error"])
    for it in range(1, amp_iters + 1):
        ta = time.time()
        ok = seen & (I_a > 0)
        c = float((I_a[ok] * T[ok]).sum() / max((T[ok] ** 2).sum(), 1e-300))
        step = np.zeros(N)
        step[ok] = -0.5 * amp_lr * np.log(I_a[ok] / (c * T[ok]))
        wn = cp.asnumpy(w_a).astype(np.float64) * np.exp(np.clip(step, -amp_clip, amp_clip))
        wn *= w_rms / math.sqrt(float(np.mean(wn[seen] ** 2)))
        w_a = cp.asarray(wn.astype(np.float32))
        out_a, I_a, lf = full_pass(w_a)
        rec = record(f"amplitudes {it}", I_a, lf, ta)
        history.append(rec)
        if rec["fit_error"] < best[0]:
            best = (rec["fit_error"], it, out_a, I_a, w_a, lf)
        del out_a
        if it < amp_iters and stopper.update(rec["fit_error"]):
            rec["early_stop"] = stopper.summary()
            break
    _, it_amp, out, I0n, w, lit_frames = best
    if amp_iters:
        history[it_amp]["kept"] = True
    iters = complex_iters + intensity_iters
    if iters <= 0 or M == 0:
        eng.point_power, eng.weights = I0n, cp.asnumpy(w)
        return out, history

    # ---- fixed target in measured units, capacities, compensator
    ok = (T > 0) & (I0n > 0)
    scale = float((I0n[ok] * T[ok]).sum() / max((I0n[ok] ** 2).sum(), 1e-300))
    T_hat = cp.asarray(brightness * T / scale)
    kappa = _scatter(N, eng.g_pj, K2_all[:M]).astype(cp.float64)
    kappa_rem = kappa.copy()
    E = cp.zeros(N, dtype=cp.float64)
    I_all = cp.zeros(N, dtype=cp.float64)
    mask = band_mask(d.wavelength_mm, eng.t_mm, *eng.u_range()) if complex_iters else None
    starts = [a for a in range(0, eng.F, group) if eng.pstart_h[min(eng.F, a + group)] > eng.pstart_h[a]]
    say(f"SGD: {len(starts)} groups of {group} frames, {complex_iters} complex + {intensity_iters} intensity "
        f"iterations each (lr {lr}, w_eff {w_eff}, alpha {alpha}, gamma {gamma}, brightness {brightness})")
    groups = []
    t1 = time.time()
    next_report = 0.1
    if progress is not None:
        progress(0, len(starts))
    for gi, a in enumerate(starts):
        b = min(eng.F, a + group)
        G = b - a
        p0, p1 = int(eng.pstart_h[a]), int(eng.pstart_h[b])
        pj = eng.g_pj[p0:p1]
        kap_g = _scatter(N, pj, K2_all[p0:p1]).astype(cp.float64)
        members = kap_g > 0
        safe = cp.maximum(kappa, 1e-30)
        # what is left of the point's capacity is at least this group's (float rounding of the running difference)
        rem = cp.maximum(kappa_rem, kap_g)
        T_g = cp.where(members, cp.maximum(T_hat * kap_g / safe + alpha * E * kap_g / cp.maximum(rem, 1e-30), 0),
                       0).astype(cp.float32)
        Tm = T_g[members]
        norm = float((Tm.astype(cp.float64) ** (2 * gamma)).sum()) or 1.0
        g, H, tgt, mode, forced, lit = inputs(a, b)
        litb = (mode == 1)
        n_lit = max(int(litb.sum()) * 16, 1)
        bitmask = litb[:, :, None].astype(cp.float32)
        z = (z_init * tgt).astype(cp.float32)
        del tgt
        if complex_iters:
            t_c = p_plus(H.reshape(G, FRAME_BITS) * lit.reshape(G, FRAME_BITS).astype(cp.float32), mask)
            t_energy = (cp.abs(t_c) ** 2).sum(axis=1)
            lit_frame = t_energy > 0
            t_energy = cp.maximum(t_energy, 1e-30)
        del H, lit
        opt = Adam(z, lr)
        best, losses = None, []
        channel = channel_inputs(a, b)
        for it in range(iters + 1):
            data, lev = project(z, mode, forced, *channel)
            Vre, Vim, K2 = measure(g, lev, a, p0, p1)
            Ip = (Vre * Vre + Vim * Vim) / cp.maximum(K2, 1e-12)
            I_g = _scatter(N, pj, Ip)
            eff = float(Ip.sum()) / n_lit
            Ig_m = cp.maximum(I_g[members], 1e-30)
            diff = Ig_m ** gamma - Tm ** gamma
            loss = float((diff * diff).sum()) / norm + w_eff * (1.0 - eff)
            stage1 = it < complex_iters
            if stage1 or (it == complex_iters and intensity_iters == 0):
                err, eff_f, grad_lev = complex_loss_grad(lev, t_c, t_energy, mask, w_eff)
                closs = float((err[lit_frame] + w_eff * (1 - eff_f[lit_frame])).mean()) if bool(lit_frame.any()) else 0.0
            key = loss if intensity_iters else closs
            losses.append(round(key, 6))
            if best is None or key < best[0]:
                best = (key, it, data, I_g)
            if it == iters:
                break
            if not stage1:
                coef = cp.zeros(N, dtype=cp.float32)
                coef[members] = (2.0 * gamma * diff * Ig_m ** (gamma - 1.0) / norm).astype(cp.float32)
                cp_ = coef[pj] - w_eff / n_lit
                scale_p = 2.0 * cp_ / cp.maximum(K2, 1e-12)
                grad_lev = kernels.grad(g, G, eng.t_mm, eng.g_pstart[a:b + 1], eng.g_pj, eng.g_pt, half_row, ex_lo, ex_hi,
                                        d.eye_distance_mm, d.k0, d.rho_ref_mm, (scale_p * Vre).astype(cp.float32),
                                        (-scale_p * Vim).astype(cp.float32), prof=eng.g_prof, n_prof=eng.n_prof,
                                        beta_base=p0, mode=mode).reshape(G, FRAME_BITS)
            gz = grad_lev[:, SYNC_BITS:].reshape(G, 91, 16)
            th = cp.tanh(z / temperature)
            opt.step(gz * ((1.0 - th * th) / temperature) * bitmask)
            del data, lev, Vre, Vim, K2, Ip, grad_lev, gz, th
        key0, it_best, data_best, I_best = best
        data_best.get(out=out[a:b])
        E += cp.where(members, T_hat * kap_g / safe - I_best, 0)
        kappa_rem -= kap_g
        I_all += I_best
        groups.append({"group": gi, "frames": [int(a), int(b)], "points": int(members.sum()), "kept_iteration": it_best,
                       "loss": losses})
        del g, z, opt, mode, forced, bitmask, kap_g, members, T_g, Tm, rem
        if complex_iters:
            del t_c, t_energy, lit_frame
        del best, data_best, data, lev, channel
        done = (gi + 1) / len(starts)
        if progress is not None:
            progress(gi + 1, len(starts))
        if done >= next_report or gi + 1 == len(starts):
            el = time.time() - t1
            say(f"  SGD {gi + 1}/{len(starts)} groups, {el:.0f} s (about {el / done - el:.0f} s to go); loss of the last "
                f"group {losses[0]:.4f} -> {min(losses):.4f}")
            next_report = math.floor(done * 10 + 1) / 10
    In = cp.asnumpy(I_all).astype(np.float64)
    gain = [min(r["loss"]) / r["loss"][0] for r in groups if r["loss"][0] > 0]
    rec = {"stage": "binary SGD (Viterbi in the loop)", **_figures(In, T),
           "share_into_points": float(In.sum() / max(lit_frames * FRAME_BITS, 1)), "groups": len(groups),
           "groups_improved": int(sum(r["kept_iteration"] > 0 for r in groups)),
           "mean_loss_ratio": float(np.mean(gain)) if gain else 1.0, "seconds": round(time.time() - t1, 1),
           "settings": {"complex_iters": complex_iters, "intensity_iters": intensity_iters, "group": group,
                        "alpha": alpha, "lr": lr, "w_eff": w_eff, "z_init": z_init, "temperature": temperature,
                        "gamma": gamma, "brightness": brightness, "target_scale": scale}}
    history.append(rec)
    say(f"SGD: point power cv {rec0['cv_points']:.3f} -> {rec['cv_points']:.3f}, fit error {rec0['fit_error']:.4f} -> "
        f"{rec['fit_error']:.4f}, share into points {eff0:.4f} -> {rec['share_into_points']:.4f}; "
        f"{rec['groups_improved']}/{len(groups)} groups improved, {rec['seconds']} s")
    eng.point_power, eng.weights, eng.sgd_groups = In, cp.asnumpy(w), groups
    return out, history
