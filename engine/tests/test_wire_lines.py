"""End-to-end physics check of the wire primitive (realholo.wire): three wires at known depths, their bytes
searched as for the disc, the channel levels pushed through the eye model at three head positions.

  * a steep wire and a shallow one, both slanted in depth: at several points the line must pass where the line of
    sight to that point crosses the disc (measured across the line), and move with the eye by the parallax of the
    point's depth, so the depth changes along the wire as designed;
  * a wire along the track, which no lens along the track can draw as a whole: from every head position it must
    be lit from end to end, as bright near its ends as in the middle, and its ends must move with the eye by the
    parallax of its depth.

    python tests/test_wire_lines.py
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dvdgrating.geometry import resolve_preset                     # noqa: E402
from realholo.config import Design                                 # noqa: E402
from realholo.simulate import engine_levels, render                # noqa: E402
from realholo.target import wires_cloud                            # noqa: E402
from realholo.wire import WireEngine                               # noqa: E402

H = 0.15
SLANTED = {"steep": ((-3.0, -2.0, 5.0), (-1.5, 1.6, 15.0)), "shallow": ((0.5, -2.2, 20.0), (3.5, -0.8, 6.0))}
ALONG = ((0.5, 2.3, 10.0), (3.5, 2.3, 10.0))                       # x, y, depth (mm, > 0 behind the disc)
EYES = [-30.0, 0.0, 30.0]
YBIN = 0.05


def seen_at(p, ex, D):
    """Where the eye at ex sees the point p = (x, y, depth) on the disc, relative to the patch centre."""
    return (p[0] * D + ex * p[2]) / (D + p[2]), p[1] * D / (D + p[2])


def main():
    d = Design()
    D = d.eye_distance_mm
    ends = list(SLANTED.values()) + [ALONG]
    wires = {"p0": np.array([e[0] for e in ends]), "p1": np.array([e[1] for e in ends]),
             "h": np.full(len(ends), H), "fixed": np.zeros(len(ends), dtype=bool)}
    eng = WireEngine(d, resolve_preset("auto"), wires, wires_cloud(wires, D, 0.05))
    data, _ = eng.run(iterations=2)
    lev = engine_levels(eng, data)
    cx, cy = d.center_mm
    xr, yr = (cx - 4.6, cx + 5.4), (cy - 2.6, cy + 2.8)
    nx = 1000
    imgs, _ = render(eng, lev, EYES, (None,), nx=nx, ybin_mm=YBIN, window=(xr, yr), say=lambda *_: None)
    xs = np.linspace(xr[0], xr[1], nx) - cx
    ny = imgs[(0.0, None)].shape[0]
    yc = yr[1] - (np.arange(ny) + 0.5) * (yr[1] - yr[0]) / ny - cy
    XX, YY = np.meshgrid(xs, yc)
    ok = True
    for name, (p0, p1) in SLANTED.items():
        p0, p1 = np.asarray(p0), np.asarray(p1)
        print(f"wire {name}: {p0.tolist()} -> {p1.tolist()}")
        for t in (0.25, 0.5, 0.75):
            p = p0 + t * (p1 - p0)
            off = {}
            for ex in EYES:
                (wx, wy), (ax, ay), (bx, by) = seen_at(p, ex, D), seen_at(p0, ex, D), seen_at(p1, ex, D)
                beta = math.atan2(by - ay, bx - ax)                 # the line's direction on the disc for this eye
                across = -(XX - wx) * math.sin(beta) + (YY - wy) * math.cos(beta)
                along = (XX - wx) * math.cos(beta) + (YY - wy) * math.sin(beta)
                near = (np.abs(across) < 0.35) & (np.abs(along) < 0.4)
                w = imgs[(ex, None)][near]
                off[ex] = float((across[near] * w).sum() / w.sum()) / abs(math.sin(beta))   # as a shift along x
                ok &= abs(off[ex]) * abs(math.sin(beta)) < 0.03
            par_err = off[EYES[-1]] - off[EYES[0]]
            want = (EYES[-1] - EYES[0]) * p[2] / (D + p[2])
            print(f"  t={t:.2f} depth {p[2]:5.2f} mm: line off by " + ", ".join(f"{off[ex] * 1e3:+.0f}" for ex in EYES)
                  + f" um along x for the three eyes; parallax {(want + par_err) * 1e3:+.0f} um (want {want * 1e3:+.0f})")
            ok &= abs(par_err) < 0.08 * abs(want) + 0.02
    p0, p1 = np.asarray(ALONG[0]), np.asarray(ALONG[1])
    print(f"wire along the track: {p0.tolist()} -> {p1.tolist()}")
    box = np.ones(31) / 31.0                                       # 0.3 mm
    edges = {}
    for ex in EYES:
        (a, wy), (b, _) = seen_at(p0, ex, D), seen_at(p1, ex, D)
        prof = np.convolve(imgs[(ex, None)][np.abs(yc - wy) <= 0.5 * H + 0.5 * YBIN].sum(0), box, "same")
        inside = (xs > a + 0.3) & (xs < b - 0.3)
        level = np.median(prof[inside])
        lit = np.flatnonzero(prof > 0.5 * level)
        edges[ex] = (xs[lit[0]], xs[lit[-1]])
        first = prof[(xs > a + 0.15) & (xs < a + 0.75)].mean() / level
        last = prof[(xs > b - 0.75) & (xs < b - 0.15)].mean() / level
        print(f"  eye {ex:+.0f}: lit from {edges[ex][0]:+.2f} to {edges[ex][1]:+.2f} mm (want {a:+.2f} to {b:+.2f}); "
              f"first and last 0.6 mm at {first:.2f} and {last:.2f} of the median")
        ok &= abs(edges[ex][0] - a) < 0.3 and abs(edges[ex][1] - b) < 0.3 and 0.6 < first < 1.6 and 0.6 < last < 1.6
    want = (EYES[-1] - EYES[0]) * p0[2] / (D + p0[2])
    for k, end in enumerate(("left", "right")):
        par = edges[EYES[-1]][k] - edges[EYES[0]][k]
        print(f"  {end} end: parallax {par * 1e3:+.0f} um (want {want * 1e3:+.0f})")
        ok &= abs(par - want) < 0.3
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
