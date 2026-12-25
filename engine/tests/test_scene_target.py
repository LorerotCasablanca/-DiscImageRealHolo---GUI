"""Checks of the scene targets and of the binary SGD (realholo.scene, realholo.engine.SceneEngine, realholo.sgd).

    python tests/test_scene_target.py

1. With a view profile, the field kernel (H, P) and the back-projection (V, K2) == numpy at random bits / pairs.
2. rh_grad is the adjoint of rh_back: sum_s G(s) x(s) == Re sum_p beta_p V_p(x) for random levels x.
3. A flat mirror: the camera sees a sphere and, through the mirror, its virtual image at the unfolded depth.
4. A sphere in front of a wall: eyes at the eyebox's edges find wall points hidden from the centre, and some wall
   points are seen from one edge and not from the other (occlusion in the radiance profiles).
5. A whole-disc window scene (realholo.scene.trace_window): a sphere between the eye and the disc gives points in
   front of the disc (negative depth), and a sphere across the disc has its points nearest the disc's plane moved to
   d_min from it instead of dropped.
6. The binary SGD (amplitudes, then bits with the Viterbi in the loop) ends with a lower fit error than the plain
   Viterbi of the fringes, on a cube cloud with targets in a 3:1 ratio from uniform weights.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cupy as cp                                                   # noqa: E402

from dvdgrating.geometry import resolve_preset                      # noqa: E402
from realholo import kernels, sgd                                   # noqa: E402
from realholo.config import Design                                  # noqa: E402
from realholo.engine import Engine                                  # noqa: E402
from realholo.target import cube_lineset, sample_lineset            # noqa: E402

PRESET = "verbatim-dvd-r-azo-43533"
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"[{'ok' if ok else 'FAIL'}] {name} {detail}")


def cube_engine(edge=3.0, depth=6.0):
    d = Design()
    pts, lines = cube_lineset(edge, (0, 0, -depth), 30, 20)
    cloud = sample_lineset(pts, lines, d.eye_distance_mm, d.spacing_mm, d.d_min_mm)
    return Engine(d, resolve_preset(PRESET), cloud, say=lambda *_: None)


def lerp(p, u):
    t = np.clip(u, 0, 1) * (len(p) - 1)
    i = min(int(t), len(p) - 2)
    return p[i] + (t - i) * (p[i + 1] - p[i])


def t_profile_kernels(eng):
    rng = np.random.default_rng(4)
    d = eng.design
    K = 7
    prof = rng.uniform(0.0, 1.0, (eng.n_points, K)).astype(np.float32)
    eng.g_prof, eng.n_prof = cp.asarray(prof.ravel()), K
    w = rng.uniform(0.5, 1.5, eng.n_points).astype(np.float32)
    phi = rng.uniform(-np.pi, np.pi, eng.n_pairs).astype(np.float32)
    c = eng.cloud
    ex_lo, ex_hi = d.eyebox_rel
    lamp = np.asarray(d.lamp())
    cx, cy = d.center_mm

    def bit(i, s):
        x, y, X, Y = kernels.bit_positions_ref(eng.r[i], eng.th[i], s, eng.t_mm, (cx, cy))
        return x, y, np.sqrt((X - lamp[0]) ** 2 + (Y - lamp[1]) ** 2 + lamp[2] ** 2)

    def wave(j, x, y):
        """amplitude without w, phase sigma k rho, or None where the point does not count at that bit"""
        if abs(c["ycr"][j] - y) > 0.5 * d.row_mm:
            return None
        dX = x - c["x"][j]
        xe = x + dX * d.eye_distance_mm / c["d"][j]
        if not (ex_lo <= xe <= ex_hi):
            return None
        rho = np.sqrt(dX ** 2 + (y - c["y"][j]) ** 2 + c["d"][j] ** 2)
        return lerp(prof[j], (xe - ex_lo) / (ex_hi - ex_lo)) * np.sqrt(d.rho_ref_mm / rho), np.sign(c["d"][j]) * d.k0 * rho

    worst = 0.0
    for i in rng.choice(np.flatnonzero(np.diff(eng.pstart_h) > 0), 4, replace=False):
        _, H, P = eng._field(int(i), int(i) + 1, cp.asarray(phi), cp.asarray(w))
        _, unused, demand = eng._field(int(i), int(i) + 1, None, cp.asarray(w))
        assert unused is None and cp.array_equal(demand, P)
        H, P = cp.asnumpy(H), cp.asnumpy(P)
        for s in rng.integers(0, 1488, 30):
            x, y, rl = bit(i, s)
            acc, pw = 0j, 0.0
            for p in range(eng.pstart_h[i], eng.pstart_h[i + 1]):
                j = eng.pj_h[p]
                v = wave(j, x, y)
                if v is None:
                    continue
                A = w[j] * v[0]
                acc += A * np.exp(1j * (v[1] + phi[p] - d.k0 * rl))
                pw += A * A
            worst = max(worst, abs(acc.real - H[s]) / max(np.sqrt(pw), 1e-6), abs(pw - P[s]) / max(pw, 1e-6))
    check("field kernel with view profiles == numpy", worst < 0.03, f"(worst relative error {worst:.4f})")

    i = int(np.argmax(np.diff(eng.pstart_h)))
    p0, p1 = int(eng.pstart_h[i]), int(eng.pstart_h[i + 1])
    lev = np.where(rng.random(1488) < 0.5, -1, 1).astype(np.int8)
    g = kernels.frame_geometry(eng.r[i:i + 1], eng.th[i:i + 1], d.center_mm, eng.lamp, d.k0)
    Vre, Vim, K2 = (cp.zeros(p1 - p0, dtype=cp.float32) for _ in range(3))
    kernels.back(g, cp.asarray(lev[None, :]), i, eng.g_pf, p0, p1 - p0, eng.g_pj, eng.g_pt, 0.5 * d.row_mm, ex_lo,
                 ex_hi, d.eye_distance_mm, d.k0, d.rho_ref_mm, eng.t_mm, Vre, Vim, K2, prof=eng.g_prof, n_prof=K,
                 out_base=p0)
    V, K2 = cp.asnumpy(Vre + 1j * Vim), cp.asnumpy(K2)
    worst = 0.0
    for p in range(p0, p1):
        j = eng.pj_h[p]
        acc, k2 = 0j, 0.0
        for s in range(1488):
            x, y, rl = bit(i, s)
            v = wave(j, x, y)
            if v is None:
                continue
            acc += lev[s] * v[0] * np.exp(-1j * (v[1] - d.k0 * rl))
            k2 += v[0] ** 2
        if k2 > 0:
            worst = max(worst, abs(acc - V[p - p0]) / np.sqrt(k2 * 1488), abs(k2 - K2[p - p0]) / k2)
    check("back-projection with view profiles == numpy", worst < 0.01, f"(worst {worst:.5f}, {p1 - p0} pairs)")

    a, b = i, i + 3
    p0, p1 = int(eng.pstart_h[a]), int(eng.pstart_h[b])
    n = p1 - p0
    g = kernels.frame_geometry(eng.r[a:b], eng.th[a:b], d.center_mm, eng.lamp, d.k0)
    x = cp.asarray(np.where(rng.random((b - a, 1488)) < 0.5, -1, 1).astype(np.int8))
    Vre, Vim, K2 = (cp.zeros(n, dtype=cp.float32) for _ in range(3))
    kernels.back(g, x, a, eng.g_pf, p0, n, eng.g_pj, eng.g_pt, 0.5 * d.row_mm, ex_lo, ex_hi, d.eye_distance_mm, d.k0,
                 d.rho_ref_mm, eng.t_mm, Vre, Vim, K2, prof=eng.g_prof, n_prof=K, out_base=p0)
    br = cp.asarray(rng.normal(size=n).astype(np.float32))
    bi = cp.asarray(rng.normal(size=n).astype(np.float32))
    args = (g, b - a, eng.t_mm, eng.g_pstart[a:b + 1], eng.g_pj, eng.g_pt, 0.5 * d.row_mm, ex_lo, ex_hi,
            d.eye_distance_mm, d.k0, d.rho_ref_mm, br, bi, eng.g_prof, K, p0)
    G = kernels.grad(*args)
    mode = cp.arange((b - a) * 91).reshape(b - a, 91) % 3
    masked = kernels.grad(*args, mode=mode)
    trainable = cp.pad(cp.repeat(mode == 1, 16, axis=1), ((0, 0), (32, 0)))
    check("SGD gradient only over trainable bytes", bool(cp.array_equal(masked, cp.where(trainable.ravel(), G, 0))))
    lhs = float((G * x.ravel().astype(cp.float32)).sum())
    rhs = float((br * Vre - bi * Vim).sum())
    scale = float(cp.sqrt((br * br + bi * bi).sum() * K2.sum()))
    check("rh_grad is the adjoint of rh_back", abs(lhs - rhs) / scale < 0.01,
          f"({lhs:.3f} vs {rhs:.3f}, error / (|beta| sqrt(sum K2)) {abs(lhs - rhs) / scale:.5f})")
    eng.g_prof, eng.n_prof = None, 0


def t_mirror():
    from realholo import scene as sc
    mi = sc.mi
    s = mi.load_dict({
        "type": "scene",
        "cam": {"type": "perspective", "fov": 20.0, "film": {"type": "hdrfilm", "width": 64, "height": 64},
                "to_world": mi.ScalarTransform4f().look_at(origin=[0, 0, 0], target=[0, 0, 1], up=[0, 1, 0])},
        "mirror": {"type": "rectangle", "bsdf": {"type": "conductor", "material": "none"},
                   "to_world": mi.ScalarTransform4f().translate([0, 0, 1.0]).rotate([0, 1, 0], 180).scale(0.5)},
        "ball": {"type": "sphere", "center": [0.05, 0.0, 0.5], "radius": 0.02, "bsdf": {"type": "diffuse"}},
        "light": {"type": "constant"}})
    P, _ = sc.probe(s, n=200)
    near = P[np.abs(P[:, 2] - 0.5) < 0.03]
    virt = P[np.abs(P[:, 2] - 1.5) < 0.03]
    ok = (len(near) > 20 and len(virt) > 5 and abs(np.median(virt[:, 2]) - 1.48) < 0.01
          and abs(np.median(near[:, 2]) - 0.48) < 0.01 and len(P) == len(near) + len(virt))
    check("mirror: the sphere at 0.48 m and its virtual image at 2 x 1.0 - 0.52 = 1.48 m", ok,
          f"({len(near)} direct points, median z {np.median(near[:, 2]):.4f}; {len(virt)} virtual, median z "
          f"{np.median(virt[:, 2]) if len(virt) else float('nan'):.4f})")


def t_occlusion():
    import tempfile
    from realholo import scene as sc
    xml = """<scene version="3.0.0">
  <sensor type="perspective"><float name="fov" value="6"/>
    <transform name="to_world"><lookat origin="0, 0, 0" target="0, 0, 1" up="0, 1, 0"/></transform>
    <film type="hdrfilm"><integer name="width" value="96"/><integer name="height" value="64"/></film></sensor>
  <emitter type="directional"><vector name="direction" value="0, 0, 1"/><rgb name="irradiance" value="2"/></emitter>
  <shape type="rectangle"><bsdf type="diffuse"/>
    <transform name="to_world"><scale value="0.08"/><rotate y="1" angle="180"/><translate z="0.8"/></transform></shape>
  <shape type="sphere"><point name="center" x="0" y="0" z="0.6"/><float name="radius" value="0.008"/>
    <bsdf type="diffuse"/></shape>
</scene>"""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "occ.xml")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(xml)
        d = Design(row_mm=0.15, spacing_mm=0.1, eyebox_mm=100.0, lamp_distance_mm=800.0)
        opt = sc.SceneOptions(size_mm=12.0, eye_samples=9, sample_eyes=3, spp=4, depth_scale=1.0, max_depth_mm=60.0)
        cloud, _, info = sc.trace_scene(path, d, resolve_preset(PRESET), opt, say=lambda *_: None)
        for centred in (False, True):
            opt = sc.SceneOptions(size_mm=5.0, eye_samples=5, spp=2, near_mm=-12.0,
                                  max_depth_mm=12.0 if centred else -1.0, center_depth=centred)
            points, _, _ = sc.trace_scene(path, d, resolve_preset(PRESET), opt, say=lambda *_: None)
            lo, hi = points["d"].min(), points["d"].max()
            check("shallow patch centred on the disc" if centred else "relief patch wholly in front",
                  lo < 0 < hi and abs(lo + hi) < 0.2 if centred else lo < hi < 0,
                  f"({lo:.2f} to {hi:.2f} mm)")
    L = cloud["L"]
    wall = cloud["d"] > np.percentile(cloud["d"], 50)
    left_only = int((wall & (L[:, 0] > 0) & (L[:, -1] == 0)).sum())
    right_only = int((wall & (L[:, -1] > 0) & (L[:, 0] == 0)).sum())
    side = sum(info["points_per_sampling_eye"][1:])
    check("occlusion: side eyes find hidden wall points, and the profiles hide them from the other side",
          side > 20 and left_only > 20 and right_only > 20,
          f"({side} points found by the side eyes; wall points seen from the left edge only {left_only}, from the "
          f"right edge only {right_only})")


def t_window_front():
    import tempfile
    from realholo import scene as sc, window
    xml = """<scene version="3.0.0">
  <sensor type="perspective"><float name="fov" value="18"/>
    <transform name="to_world"><lookat origin="0, 0, 0" target="0, 0, 1" up="0, 1, 0"/></transform>
    <film type="hdrfilm"><integer name="width" value="64"/><integer name="height" value="64"/></film></sensor>
  <emitter type="directional"><vector name="direction" value="0, 0, 1"/><rgb name="irradiance" value="2"/></emitter>
  <shape type="sphere"><point name="center" x="0" y="0.040" z="0.370"/><float name="radius" value="0.004"/>
    <bsdf type="diffuse"/></shape>
  <shape type="sphere"><point name="center" x="0" y="-0.040" z="0.400"/><float name="radius" value="0.005"/>
    <bsdf type="diffuse"/></shape>
</scene>"""
    preset = resolve_preset(PRESET)
    d = Design(center_mm=(0.0, 0.0), eyebox_mm=100.0, lamp_distance_mm=800.0, carrier_u=0.5, row_mm=0.15)
    band = window.Band.of(d, preset)
    d = window.fit_carrier(d, preset, band)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "front.xml")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(xml)
        opt = sc.SceneOptions(max_depth_mm=60.0, max_front_mm=60.0, eye_samples=9, sample_eyes=3, spp=4)
        cloud, _ = sc.trace_window(path, d, preset, band, opt, say=lambda *_: None)
    top = cloud["d"][cloud["ycr"] > 0]
    low = cloud["d"][cloud["ycr"] < 0]
    on_plane = int((np.abs(low) < d.d_min_mm + 1e-9).sum())
    ok = (top.size > 500 and abs(top.min() + 34.0) < 0.3 and top.max() < -29.0 and low.size > 500
          and abs(low.min() + 5.0) < 0.3 and np.abs(low).min() > d.d_min_mm - 1e-9 and on_plane > 20)
    check("window scene: a sphere in front of the disc is kept, one across the disc has no gap at its plane", ok,
          f"(sphere 30 mm in front: {top.size} points, depth {top.min() if top.size else float('nan'):.2f}.."
          f"{top.max() if top.size else float('nan'):.2f} mm; sphere across the disc: {low.size} points from "
          f"{low.min() if low.size else float('nan'):.2f} mm, {on_plane} of them moved to {d.d_min_mm} mm from the plane)")


def t_sgd(eng):
    rng = np.random.default_rng(0)
    N = eng.n_points
    T = np.ones(N)
    T[: N // 2] = 3.0
    phi = cp.asarray(rng.uniform(-np.pi, np.pi, eng.n_pairs).astype(np.float32))
    _, hist = sgd.optimize(eng, cp.ones(N, dtype=cp.float32), phi, T, amp_iters=3, intensity_iters=3, group=8000,
                           say=lambda *_: None)
    e0, e1 = hist[0]["fit_error"], hist[-1]["fit_error"]
    check("binary SGD improves on the Viterbi of the fringes", e1 < 0.2 * e0,
          f"(fit error {e0:.4f} -> {e1:.4f}, cv {hist[0]['cv_points']:.3f} -> {hist[-1]['cv_points']:.3f})")


def main():
    t0 = time.time()
    eng = cube_engine()
    t_profile_kernels(eng)
    t_mirror()
    t_occlusion()
    t_window_front()
    t_sgd(eng)
    print(f"{sum(RESULTS)}/{len(RESULTS)} passed in {time.time() - t0:.0f} s")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
