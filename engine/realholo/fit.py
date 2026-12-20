"""The largest target the disc can hold, and the viewing geometry that goes with it.

The hologram sits at 12 o'clock, where the track runs across the line between the eyes. What limits it:
  * the recordable ring: every footprint (the stretch of track that sends a point's light into the eyebox) must lie
    between the innermost and the outermost track, with a margin;
  * the grating periods a burner can write and the dark filler's own two lines: u = (l + e) . t of every footprint
    must stay inside engine.band_limits. u changes by about x (1 / D + cos^2 a / L) across the patch and by
    eyebox / D across the eyes, so a wider patch leaves a narrower eyebox, and a longer viewing distance a wider one.
"""
import dataclasses
import math

import numpy as np

from . import target
from .engine import band_limits, ring_clearance, u_range


def cubes_lineset(edge_mm, inner_ratio, yaw_deg, pitch_deg, near_mm):
    """Two concentric cubes with the same orientation, the nearest corner of the outer one near_mm behind the disc
    (so every wire lies behind it, where a footprint is long enough to carry it); near_mm < 0: that far in front of
    the disc (a relief, the cubes come out of it)."""
    depth = near_mm + 0.5 * target.depth_extent(yaw_deg, pitch_deg) * edge_mm
    c = (0.0, 0.0, -depth)
    sets = [target.cube_lineset(edge_mm, c, yaw_deg, pitch_deg)]
    if inner_ratio > 0:
        sets.append(target.cube_lineset(edge_mm * inner_ratio, c, yaw_deg, pitch_deg))
    return target.merge(*sets)


def fit_cubes(design, preset, inner_ratio=0.45, yaw_deg=35.0, pitch_deg=25.0, near_mm=6.0, inside_mm=0.5,
              outside_mm=1.0, edge_range=(3.0, 45.0), y_range=(28.0, 52.0), tol=0.02, far_mm=None):
    """The largest outer edge (mm) whose footprints stay inside_mm from the innermost and outside_mm from the
    outermost track, and the distance of the patch centre from the hub that allows it: (edge, y_centre).
    far_mm: the farthest corner no deeper than this (e.g. -d_min: the cubes wholly in front of the disc)."""
    ys = np.arange(y_range[0], y_range[1] + 1e-9, 0.1)
    if far_mm is not None:
        cap = (far_mm - near_mm) / target.depth_extent(yaw_deg, pitch_deg)
        if cap < edge_range[0]:
            raise ValueError(f"cubes from {-near_mm:g} mm in front of the disc to {-far_mm:g} mm in front are at most "
                             f"{max(cap, 0):.1f} mm wide: bring the nearest corner farther out")
        edge_range = (edge_range[0], min(edge_range[1], cap))

    def room(edge):
        pts, lines = cubes_lineset(edge, inner_ratio, yaw_deg, pitch_deg, near_mm)
        wires = target.lineset_to_wires(pts, lines, design.row_mm)
        cloud = target.wires_cloud(wires, design.eye_distance_mm, 0.3)
        ok = []
        for y in ys:
            a, b = ring_clearance(dataclasses.replace(design, center_mm=(0.0, float(y))), preset, cloud)
            if a >= inside_mm and b >= outside_mm:
                ok.append(y)
        return ok

    lo, hi = edge_range
    if not room(lo):
        raise ValueError("not even the smallest cube fits the ring")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if room(mid) else (lo, mid)
    edge = math.floor(lo * 20.0) / 20.0
    ok = room(edge)
    return edge, round(float(0.5 * (ok[0] + ok[-1])), 2)


def centre_carrier(design, cloud, preset):
    """The design with its lamp angle set so that the u range of the cloud sits in the middle of the usable band,
    and that range with the band: (design, (u_min, u_max), (band_lo, band_hi))."""
    band = band_limits(design.wavelength_nm, preset.channel_bit_nm)
    for _ in range(4):
        lo, hi = u_range(design, cloud)
        shift = 0.5 * (band[0] + band[1]) - 0.5 * (lo + hi)
        if abs(shift) < 1e-4:
            break
        design = dataclasses.replace(design, carrier_u=round(design.carrier_u + shift, 4))
    return design, u_range(design, cloud), band


def fits(design, preset, cloud, inside_mm=0.5, outside_mm=1.0, y_range=(28.0, 52.0), band=True, arc_gap_mm=2.5):
    """The patch-centre distances from the hub (mm, on a 0.1 mm grid) at which the cloud's footprints stay inside_mm
    from the innermost and outside_mm from the outermost track and, band=True, at whose middle its u range fits the
    usable band with the lamp angle centred and the dark filler's arcs stay arc_gap_mm from the drawing for every eye
    in the eyebox (make_cube_hologram refuses less than 2 mm). Empty: it does not fit."""
    ys = np.arange(y_range[0], y_range[1] + 1e-9, 0.1)
    ok = []
    for y in ys:
        a, b = ring_clearance(dataclasses.replace(design, center_mm=(0.0, float(y))), preset, cloud)
        if a >= inside_mm and b >= outside_mm:
            ok.append(float(y))
    if ok and band:
        mid = round(0.5 * (ok[0] + ok[-1]), 2)
        dsg, (lo, hi), (b_lo, b_hi) = centre_carrier(dataclasses.replace(design, center_mm=(0.0, mid)), cloud, preset)
        if lo < b_lo or hi > b_hi:
            return []
        arcs = filler_lines(dsg, cloud, preset, far_mm=0.0)
        if any(v is not None and v < arc_gap_mm for a_ in arcs.values() for v in a_["gap_mm"]):
            return []
    return ok


def fit_scale(design, preset, make_cloud, lo, hi, rtol=0.01, **kw):
    """The largest scale in lo..hi (bisection on its logarithm, to rtol) for which make_cloud(scale) fits the disc
    (fits), and the patch centre's distance from the hub that allows it: (scale, y_centre)."""
    if not fits(design, preset, make_cloud(lo), **kw):
        raise ValueError("not even the smallest size fits the disc: make the eyebox or the viewing distance smaller, "
                         "or the target shallower")
    if fits(design, preset, make_cloud(hi), **kw):
        lo = hi
    while hi / lo > 1.0 + rtol:
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if fits(design, preset, make_cloud(mid), **kw) else (lo, mid)
    ok = fits(design, preset, make_cloud(lo), **kw)
    return lo, round(float(0.5 * (ok[0] + ok[-1])), 2)


def load_lineset(path):
    """An Astarita line set (JSON with "points" (N, 3) and "lines" (M, 2), as target_lineset.json): points in any
    unit, x right, y up, z towards the viewer."""
    import json
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    pts = np.asarray(d["points"], dtype=np.float64).reshape(-1, 3)
    lines = np.asarray(d["lines"], dtype=np.int64).reshape(-1, 2)
    if lines.size == 0 or lines.min() < 0 or lines.max() >= len(pts):
        raise ValueError(f"{path}: every line must join two of the {len(pts)} points")
    return pts, lines


def place_lineset(points, size_mm, yaw_deg=0.0, pitch_deg=0.0, near_mm=6.0):
    """The line set turned by yaw and pitch about its centre, scaled so that the longest side of its bounding box is
    size_mm, with its nearest point near_mm behind the disc (< 0: in front of it) and its centre on the line of
    sight."""
    p = np.asarray(points, dtype=np.float64)
    p = p - 0.5 * (p.min(0) + p.max(0))
    p = p @ target.rotation(yaw_deg, pitch_deg).T
    side = float((p.max(0) - p.min(0)).max())
    if side <= 0:
        raise ValueError("the line set has no extent")
    p *= size_mm / side
    p[:, 2] -= p[:, 2].max() + near_mm
    return p


def fit_lineset(design, preset, points, lines, yaw_deg=0.0, pitch_deg=0.0, near_mm=6.0, size_range=(2.0, 60.0),
                far_mm=None):
    """The largest size (mm, the bounding box's longest side) of a line set that fits the disc, as fit_cubes does for
    the cubes, and the patch centre's distance from the hub: (size, y_centre). far_mm: as for fit_cubes."""
    def make(size):
        wires = target.lineset_to_wires(place_lineset(points, size, yaw_deg, pitch_deg, near_mm), lines, design.row_mm)
        return target.wires_cloud(wires, design.eye_distance_mm, 0.3)
    if far_mm is not None:
        cap = (far_mm - near_mm) / max(float(np.ptp(place_lineset(points, 1.0, yaw_deg, pitch_deg, 0.0)[:, 2])), 1e-9)
        if cap < size_range[0]:
            raise ValueError(f"a drawing from {-near_mm:g} mm in front of the disc to {-far_mm:g} mm in front is at "
                             f"most {max(cap, 0):.1f} mm wide: bring its nearest point farther out")
        size_range = (size_range[0], min(size_range[1], cap))
    size, yc = fit_scale(design, preset, make, *size_range)
    return math.floor(size * 20.0) / 20.0, yc


def widest_eyebox(design, preset, make_cloud, step_mm=2.0, most_mm=200.0):
    """The widest eyebox (mm) for which the cloud's u range, the lamp angle centred, still fits the band."""
    best = None
    e = 60.0
    while e <= most_mm:
        dsg = dataclasses.replace(design, eyebox_mm=e)
        dsg, (lo, hi), band = centre_carrier(dsg, make_cloud(dsg), preset)
        if lo < band[0] or hi > band[1]:
            break
        best = e
        e += step_mm
    return best


def filler_lines(design, cloud, preset, half_width=0.003, step_mm=0.25, far_mm=150.0):
    """Where the dark filler's two lines (engine.band_limits) show on the disc as bright arcs, for eyes in the
    eyebox: per line, its u, the distance (mm) of the arc from the nearest line of the drawing as seen by an eye at
    the left edge, the centre and the right edge of the eyebox (None: the arc is not on the disc for that eye),
    where its nearest point is (x, y from the patch centre), and how far beyond the eyebox (mm, on which side) an
    eye first has the arc on the drawing."""
    from .config import tangential_u
    k = design.wavelength_nm / preset.channel_bit_nm
    cx, cy = design.center_mm
    D = design.eye_distance_mm
    g = np.arange(-preset.outer_mm, preset.outer_mm + 1e-9, step_mm)
    X, Y = np.meshgrid(g, g)
    r = np.hypot(X, Y)
    ring = (r > preset.inner_mm) & (r < preset.outer_mm)
    X, Y = X[ring], Y[ring]
    sub = slice(None, None, max(1, cloud["x"].size // 3000))
    kap = (cloud["d"] / (D + cloud["d"]))[sub]
    lamp = design.lamp()

    def gap(ex, ul):
        """(distance, x, y): the arc's point nearest the drawing, relative to the patch centre; None: no arc."""
        m = np.abs(tangential_u(X, Y, design.eye(ex), lamp) - ul) < half_width
        if not m.any():
            return None
        px, py = cx + cloud["xcr"][sub] + ex * kap, cy + cloud["ycr"][sub]
        dist = np.sqrt((X[m][:, None] - px[None, :]) ** 2 + (Y[m][:, None] - py[None, :]) ** 2).min(1)
        i = int(np.argmin(dist))
        return float(dist[i]), float(X[m][i] - cx), float(Y[m][i] - cy)

    def on_drawing(ex, ul):
        v = gap(ex, ul)
        return v is not None and v[0] < 0.5

    half = 0.5 * design.eyebox_mm
    out = {}
    for name, ul in (("weak", k * 5 / 96), ("strong", k * 13 / 96)):
        gaps = [gap(ex, ul) for ex in (-half, 0.0, half)]
        seen = [v for v in gaps if v is not None]
        beyond = None
        for extra in np.arange(2.5, far_mm, 2.5):
            hit = [s for s in (-1, 1) if on_drawing(s * (half + extra), ul)]
            if hit:
                beyond = {"mm": float(extra), "side": "left" if hit[0] < 0 else "right"}
                break
        out[name] = {"u": round(float(ul), 4), "gap_mm": [None if v is None else round(v[0], 1) for v in gaps],
                     "nearest_at_mm": [round(v, 1) for v in min(seen)[1:]] if seen else None,
                     "on_drawing_beyond_eyebox": beyond}
    return out


def marker_place(cloud, size_mm, clear_mm=0.8):
    """Where a filled square of side size_mm fits beside the drawing: the lower corner of the drawing's bounding box
    (seen from the central eye) that is farther from every line. Returns (x, y) of its centre relative to the patch
    centre, and its distance from the nearest line; raises when neither corner is clear."""
    x, y = cloud["xcr"], cloud["ycr"]
    best = None
    for cx in (x.min() + 0.5 * size_mm, x.max() - 0.5 * size_mm):
        cy = y.min() + 0.5 * size_mm
        gap = float(np.hypot(x - cx, y - cy).min()) - size_mm / math.sqrt(2.0)
        if best is None or gap > best[2]:
            best = (float(cx), float(cy), gap)
    if best[2] < clear_mm:
        raise ValueError(f"no room for a {size_mm} mm marker beside the drawing (gap {best[2]:.2f} mm)")
    return best
