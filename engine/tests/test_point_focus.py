"""End-to-end physics check: a hologram of three points at known depths, its bytes searched as for the disc, its
channel levels pushed through the eye model. Every point must come out where the line of sight to it crosses
the disc and must move with the eye by the parallax of its depth (60 mm of head movement at 40 cm: 0.74 mm for
a point 5 mm behind the disc, -0.30 mm for one 2 mm in front). Accommodation is printed but not required: a
few mm of depth at 40 cm are some 0.03 dioptres, far inside the eye's depth of field, so depth is seen through
stereo and motion parallax.

    python tests/test_point_focus.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dvdgrating.geometry import resolve_preset                     # noqa: E402
from realholo.config import Design                                 # noqa: E402
from realholo.engine import Engine                                 # noqa: E402
from realholo.simulate import engine_levels, render                # noqa: E402

POINTS = [(-1.5, 1.0, 5.0), (1.5, 0.0, -2.0), (0.0, -1.0, 0.8)]   # x, y, depth (mm, > 0 behind the disc)


def cloud_of(points, D):
    p = np.asarray(points, dtype=np.float64)
    s = D / (D + p[:, 2])
    return {"x": p[:, 0], "y": p[:, 1], "d": p[:, 2], "xcr": p[:, 0] * s, "ycr": p[:, 1] * s,
            "line": np.arange(len(p))}


def fwhm(x, v):
    m = v.max()
    above = np.flatnonzero(v >= 0.5 * m)
    return x[above[-1]] - x[above[0]] if above.size else np.nan


def main():
    d = Design()
    preset = resolve_preset("auto")
    cloud = cloud_of(POINTS, d.eye_distance_mm)
    eng = Engine(d, preset, cloud)
    data, _ = eng.run(iterations=1)
    lev = engine_levels(eng, data)
    cx, cy = d.center_mm
    xr, yr = (cx - 3.0, cx + 3.0), (cy - 1.8, cy + 1.8)
    nx = 1200
    focus = [-2.0, 0.0, 0.8, 2.0, 5.0, 8.0]
    eyes = [-30.0, 0.0, 30.0]
    imgs, _ = render(eng, lev, eyes, focus, nx=nx, ybin_mm=0.05, window=(xr, yr), say=lambda *_: None)
    xs = np.linspace(xr[0], xr[1], nx)
    ok = True
    D = d.eye_distance_mm
    for (x, y, dep) in POINTS:
        ycr = cy + y * D / (D + dep)
        print(f"point x={x:+.1f} y={y:+.1f} depth={dep:+.1f} mm")
        seen = {}
        for ex in eyes:
            exa = cx + ex
            want = exa + (cx + x - exa) * D / (D + dep)
            widths = {}
            peaks = {}
            for fz in focus:
                img = imgs[(ex, fz)]
                ny = img.shape[0]
                rows = np.arange(ny)
                yc = yr[1] - (rows + 0.5) * (yr[1] - yr[0]) / ny
                band = np.abs(yc - ycr) <= 0.06
                prof = img[band].sum(0)
                near = np.abs(xs - want) < 0.6
                v = np.where(near, prof, 0)
                peaks[fz] = xs[int(np.argmax(v))]
                widths[fz] = fwhm(xs, v)
            nearest = min(focus, key=lambda f: abs(f - dep))
            err = peaks[nearest] - want
            seen[ex] = peaks[nearest]
            line = ", ".join(f"f{fz:+.1f}:{widths[fz] * 1e3:.0f}um" for fz in focus)
            print(f"  eye {ex:+.0f}: peak {peaks[nearest]:+.4f} (want {want:+.4f}, err {err * 1e3:+.0f} um); FWHM {line}")
            ok &= abs(err) < 0.04
        par, want_par = seen[eyes[-1]] - seen[eyes[0]], (eyes[-1] - eyes[0]) * dep / (D + dep)
        print(f"  parallax {par * 1e3:+.0f} um (want {want_par * 1e3:+.0f} um)")
        ok &= abs(par - want_par) < 0.1 * abs(want_par) + 0.01
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
