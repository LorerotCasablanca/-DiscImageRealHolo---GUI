"""Checks of the whole-disc window (realholo.window, realholo.disc).

    python tests/test_window.py

1. The dark fillers: a frame of zone 1's filler (6F repeated) has no light below u = 0.58; at random places of the
   ring no line of a place's filler reaches an eye of the eyebox.
2. The window: nothing is seen through the hub, beyond the rim or at 3 and 9 o'clock; at 12 and 6 o'clock every eye
   of the eyebox sees.
3. Physics, where the patch holograms never went. Single points written with the streamed engine at 12 o'clock, where
   the track is tilted by 50 degrees, in the bottom fan (the grating periods have the other sign there) and near the
   end of a fan (long periods), then looked at with an eye whose pupil is sampled in two dimensions (the tracks
   scatter across themselves, which is vertical only at 12 o'clock): every point is where the line of sight to it
   crosses the disc, for an eye at -30, 0 and +30 mm, so it moves with the head by the full parallax of its depth.
   A point's row of height h lies across tracks tilted by a, and shows over h tan(a) sideways: 0.18 mm at 50
   degrees, 0.29 mm at 63; the position is asked to that accuracy. Two of the points are in front of the disc
   (negative depth: a real image, the fringes of a converging wave): they move against the head.
4. realholo.eye2d (the eye of scripts/simulate_window.py, which tabulates every frame's light over the pupil) gives
   the same pupil fields as the plain sum over the channel bits used in 3.
"""
import os
import shutil
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cupy as cp                                                   # noqa: E402

from dvdgrating.geometry import resolve_preset                      # noqa: E402
from dvdgrating.holo.channel import CATEGORY_OF, FRAME_BITS, FastEfm  # noqa: E402
from realholo import radial, window                                 # noqa: E402
from realholo.config import Design, tangential_u                    # noqa: E402
from realholo.disc import DiscEngine                                # noqa: E402
from realholo.eye import EyeSim                                     # noqa: E402
from realholo.eye2d import Eye2D                                    # noqa: E402

PRESET = "verbatim-dvd-r-azo-43533"
RESULTS = []
TABLE = []
# where the central eye sees the point on the disc (degrees from 12 o'clock, radius mm), and its depth, mm (> 0 behind)
POINTS = (("12 o'clock", 0.0, 40.0, 20.0), ("track tilted 50 deg", 50.0, 40.0, 25.0),
          ("bottom fan, 220 deg", 220.0, 40.0, 15.0), ("end of the fan, 63 deg", 63.0, 42.0, 12.0),
          ("12 o'clock", 0.0, 40.0, -20.0), ("track tilted 50 deg", 50.0, 40.0, -25.0))


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"[{'ok' if ok else 'FAIL'}] {name} {detail}")


def setup():
    preset = resolve_preset(PRESET)
    d = Design(center_mm=(0.0, 0.0), eyebox_mm=100.0, lamp_distance_mm=800.0, carrier_u=0.5, row_mm=0.15)
    band = window.Band.of(d, preset)
    return window.fit_carrier(d, preset, band), preset, band


def t_fillers(d, preset, band):
    efm = FastEfm(np)
    lam_t = d.wavelength_nm / preset.channel_bit_nm
    lines = []
    for z in (0, 1):
        lev = efm.encode(window.DARK_PLANS[z][3:4], CATEGORY_OF[[3]], np.ones(1, bool))[0, 32:32 + 1440].astype(float)
        sp = 2 * np.abs(np.fft.rfft(lev)) ** 2 / lev.size ** 2
        u = np.fft.rfftfreq(lev.size) * lam_t
        lines.append(u[(sp > 2e-3) & (u < 1.0)])
        if z == 1:
            check("zone 1's filler (6F) sends no light below u = 0.58", sp[(u > 0.01) & (u < 0.58)].sum() < 1e-6,
                  f"(its lines below u = 1: {np.round(lines[1], 3).tolist()})")
    rng = np.random.default_rng(0)
    r = rng.uniform(preset.inner_mm, preset.outer_mm, 20000)
    a = rng.uniform(0, 2 * np.pi, r.size)
    X, Y = r * np.sin(a), r * np.cos(a)
    z = window.zone(d, band, X, Y)
    worst = np.inf
    for ex in np.linspace(*d.eyebox_rel, 11):
        u = np.abs(tangential_u(X, Y, d.eye(ex), d.lamp()))
        for k in (0, 1):
            gap = np.abs(u[z == k][:, None] - lines[k][None, :]).min()
            worst = min(worst, float(gap))
    check("no line of a place's dark filler reaches an eye of the eyebox", worst > 0.008,
          f"(nearest: {worst:.4f} in u; zone 0 {100 * (z == 0).mean():.0f} % of the ring)")


def t_window(d, preset, band):
    eyes = np.linspace(*d.eyebox_rel, 21)
    x = np.array([0.0, 0.0, 45.0, -45.0, 0.0, 0.0, 70.0])
    y = np.array([40.0, -40.0, 0.5, -0.5, 10.0, 0.0, 0.0])
    eta = window.support(d, preset, band, x, np.full(x.size, 1e-3), y, eyes)
    ok = (eta[0] > 0.9).all() and (eta[1] > 0.9).all() and not eta[2:].any()
    check("window: open at 12 and 6 o'clock for every eye, shut at 3 and 9 o'clock, at the hub and beyond the rim", ok,
          f"(efficiency at 12 o'clock {eta[0].min():.2f}..{eta[0].max():.2f})")


def point_cloud(d, preset, band, phi_deg, radius, depth, K=21):
    """One point whose line of sight from the central eye crosses the disc at (phi, radius)."""
    D = d.eye_distance_mm
    xc, yc = radius * np.sin(np.radians(phi_deg)), radius * np.cos(np.radians(phi_deg))
    x, y = np.array([xc * (D + depth) / D]), np.array([yc * (D + depth) / D])
    dd = np.array([depth])
    eyes = np.linspace(*d.eyebox_rel, K)
    eta = window.support(d, preset, band, x, dd, np.array([yc]), eyes)
    L = (eta > 0).astype(np.float32)
    seen = np.flatnonzero(L[0])
    step = eyes[1] - eyes[0]
    return {"x": x, "y": y, "d": dd, "xcr": np.array([xc]), "ycr": np.array([yc]), "line": np.zeros(1, dtype=np.int64),
            "L": L, "eyes": eyes.astype(np.float32), "T": (L * eta).mean(axis=1).astype(np.float64),
            "xe_lo": np.array([max(eyes[seen[0]] - step, eyes[0])]), "xe_hi": np.array([min(eyes[seen[-1]] + step, eyes[-1])])}


def retina(d, U, xp, ex, depth, xa, ya):
    """|R|^2 (ya, xa): the image of the pupil field U (rows: pupil height, columns: pupil x) for an eye at ex focused
    `depth` behind the disc; xa, ya: where the line of sight crosses the disc."""
    D, k0 = d.eye_distance_mm, d.k0
    zf = D + depth
    PX, PY = np.meshgrid(ex + xp, xp)
    a = ((PX - ex) ** 2 + PY ** 2 <= (0.5 * d.pupil_mm) ** 2)
    px, py = cp.asarray(PX[a]), cp.asarray(PY[a])
    u = cp.asarray(U)[cp.asarray(a)]
    qx = cp.asarray(ex + (xa - ex) * zf / D)
    out = np.zeros((ya.size, xa.size))
    for i, yv in enumerate(ya):
        qy = yv * zf / D
        dist = cp.sqrt((px[:, None] - qx[None, :]) ** 2 + (py[:, None] - qy) ** 2 + zf * zf)
        out[i] = cp.asnumpy(cp.abs((u[:, None] * cp.exp(-1j * cp.mod(k0 * dist, 2 * np.pi))).sum(axis=0)) ** 2)
    return out


def t_points(d, preset, band, work, n_pupil=64):
    efm = FastEfm(cp)
    D = d.eye_distance_mm
    for name, phi, radius, depth in POINTS:
        cloud = point_cloud(d, preset, band, phi, radius, depth)
        eng = DiscEngine(d, preset, cloud, band, os.path.join(work, f"p{phi:.0f}"), deal=1, say=lambda *_: None)
        eng.prepare((float(eng.p_rmin[0]) - 0.4, float(eng.p_rmax[0]) + 0.4))
        path, _ = eng.optimize(amp_iters=0)
        data = np.load(path, mmap_mode="r")
        X, Y = eng.middle(eng.frames)
        rng = np.random.default_rng(5)
        seen, errs = {}, []
        eyes = [e for e in (-30.0, 0.0, 30.0) if cloud["xe_lo"][0] + 5 <= e <= cloud["xe_hi"][0] - 5]
        for ex in eyes:
            xc = ex + (cloud["x"][0] - ex) * D / (D + depth)
            yc = cloud["ycr"][0]
            sel = np.flatnonzero((np.abs(X - xc) < 1.5) & (np.abs(Y - yc) < 0.6))
            lev = efm.encode(cp.asarray(np.asarray(data[sel])), CATEGORY_OF[eng.frames[sel] % 26], rng.random(sel.size) < 0.5)
            r, th = eng.locate(eng.frames[sel])
            sim = EyeSim(d, r, th, eng.t_mm, (yc - 5.0, yc + 5.0), ybin_mm=10.0, n_pupil=n_pupil)
            U = np.stack([cp.asnumpy(sim.pupil_field(lambda a, b: lev[a:b], ex, eye_dy_mm=float(yp))[0]) for yp in sim.xp])
            if ex == eyes[0]:
                PX, PY = np.meshgrid(sim.xp, sim.xp)
                U2 = Eye2D(d, r, th, eng.t_mm).pupil_field(lambda a, b: lev[a:b], ex, PX.ravel(), PY.ravel())
                TABLE.append(float(np.linalg.norm(U2.reshape(U.shape) - U) / np.linalg.norm(U)))
            xa = xc + np.arange(-0.8, 0.8001, 0.01)
            ya = yc + np.arange(-0.5, 0.5001, 0.02)
            img = retina(d, U, sim.xp, ex, depth, xa, ya)
            prof = img.sum(axis=0)
            peak = prof.max()
            top = prof > 0.5 * peak
            cx = float((xa[top] * prof[top]).sum() / prof[top].sum())
            cy = float((ya * img.sum(axis=1)).sum() / img.sum())
            edge = float(np.median(prof))
            seen[ex] = cx
            w = np.flatnonzero(top)
            errs.append((cx - xc, cy - yc, peak / max(edge, 1e-30), xa[w[-1]] - xa[w[0]]))
        worst_x = max(abs(e[0]) for e in errs)
        worst_y = max(abs(e[1]) for e in errs)
        par = seen[eyes[-1]] - seen[eyes[0]]
        want = (eyes[-1] - eyes[0]) * depth / (D + depth)
        u0 = float(np.abs(tangential_u(cloud["xcr"][0], cloud["ycr"][0], d.eye(0.0), d.lamp())))
        # a row of height h on a track tilted by a shows its point over h tan(a) across (window.py)
        smear = d.row_mm * abs(np.tan(np.radians(phi)))
        tol = 0.04 + 0.5 * smear
        ok = len(eyes) >= 2 and worst_x < tol and worst_y < 0.12 and abs(par - want) < 0.03 * abs(want) + tol
        side = "behind" if depth > 0 else "in front of"
        check(f"point {abs(depth):.0f} mm {side} the disc, {name}", ok,
              f"(|u| {u0:.3f}; eyes {[int(e) for e in eyes]}: off by at most {1e3 * worst_x:.0f} um across (allowed "
              f"{1e3 * tol:.0f}), {1e3 * worst_y:.0f} um up, at most {1e3 * max(e[3] for e in errs):.0f} um wide; parallax "
              f"{par:+.3f} mm, want {want:+.3f}; peak / median {min(e[2] for e in errs):.0f})")
        del eng


def t_radial(d, preset, band, work):
    # Identical local footprints must go to five *different* physical sectors.
    point = point_cloud(d, preset, band, 0, 40, -20)
    cloud = {k: (v if k == "eyes" else np.concatenate([v] * 5)) for k, v in point.items()}
    cloud["sector"] = np.arange(5)
    eng = DiscEngine(d, preset, cloud, band, work, deal=1, say=lambda *_: None)
    eng.prepare((39.99, 40.01))
    counts = np.zeros(5, dtype=int)
    expected = {"Bunny": -30, "Dragon": 30, "Shark": 180, "Tesseract": -90, "Icosahedron": 90}
    for i in range(len(eng.blocks)):
        with np.load(eng._path(i)) as b:
            f = b["f"][b["pf"]]
            _, physical = eng.spiral.locate(f * FRAME_BITS * eng.t_mm)
            for j, name in enumerate(radial.NAMES):
                sel = b["pj"] == j
                angles = physical[sel] - np.radians(expected[name])
                assert (np.cos(angles) > np.cos(np.radians(5))).all(), name
                x, y = eng.middle(f[sel])
                assert (np.abs(x) < 3.2).all() and (y > 39.8).all(), name
                counts[j] += sel.sum()
    check("five local footprints go to their own clock positions and return upright to twelve",
          (counts > 0).all(), str(counts.tolist()))


def main():
    t0 = time.time()
    d, preset, band = setup()
    t_fillers(d, preset, band)
    t_window(d, preset, band)
    work = tempfile.mkdtemp(prefix="realholo_window_")
    try:
        t_radial(d, preset, band, os.path.join(work, "radial"))
        t_points(d, preset, band, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    check("eye2d's tabulated frames == the plain sum over the bits", max(TABLE) < 0.03,
          f"(pupil fields of {len(TABLE)} sets of frames differ by at most {max(TABLE):.4f} of their norm)")
    print(f"{sum(RESULTS)}/{len(RESULTS)} passed in {time.time() - t0:.0f} s")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
