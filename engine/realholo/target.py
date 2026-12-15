"""Targets as line sets, the input format of M. Astarita's wireframe holography (points (N, 3), lines (M, 2)),
turned into the point cloud the disc hologram is computed from.

Astarita, Bassi and Pozzi write each line with one Frere line-segment phase pattern (a cylindrical lens across the
line, a second one along it that sets its length) and run RS / GS / WGS over the lines. That works when the eye
pupil collects the whole SLM aperture (the AR set-up). A disc looked at from 40 cm gives every eye position only
a ~0.1 mm footprint of the hologram, and a Frere segment sends each of its points into one direction only, so the
eye would see a single point of it. Here every line is therefore sampled into points, each of which radiates into
the whole eyebox; the WGS keeps Astarita's structure (pistons and weights per element, intensities measured at the
elements), with one piston per point and sync frame and one weight per point.

Design frame: mm, origin at the patch centre, x right, y up, z towards the viewer (z < 0: behind the disc).
"""
import math

import numpy as np


def rotation(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
    """R = Rx(pitch) Ry(yaw) Rz(roll): yaw turns about the vertical axis (positive: right side away from the
    viewer), pitch about the horizontal one (positive: top towards the viewer)."""
    a, b, c = (math.radians(v) for v in (yaw_deg, pitch_deg, roll_deg))
    ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return rx @ ry @ rz


def cube_lineset(edge_mm, center=(0.0, 0.0, 0.0), yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
    """The 8 vertices and 12 edges of a cube (Astarita's points / lines arrays)."""
    v = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]) * float(edge_mm)
    lines = np.array([(i, j) for i in range(8) for j in range(i + 1, 8) if np.count_nonzero(v[i] != v[j]) == 1])
    pts = v @ rotation(yaw_deg, pitch_deg, roll_deg).T + np.asarray(center, dtype=np.float64)
    return pts, lines


def merge(*linesets):
    pts, lines, n = [], [], 0
    for p, l in linesets:
        pts.append(np.asarray(p, dtype=np.float64))
        lines.append(np.asarray(l, dtype=np.int64) + n)
        n += len(p)
    return np.concatenate(pts), np.concatenate(lines)


def nested_cubes(outer_mm=8.0, inner_mm=3.6, depth_mm=4.0, yaw_deg=35.0, pitch_deg=25.0):
    """The default target: two concentric wireframe cubes with the same orientation (a "tesseract" view), centred
    depth_mm behind the disc. With 8 mm / 35 deg / 25 deg the outer cube spans about -2.7 .. 10.7 mm in depth: its
    nearest corner floats in front of the disc, the farthest sinks ~1 cm behind it, and the inner cube shifts against
    the outer one when the head moves (true parallax, no Necker ambiguity)."""
    c = (0.0, 0.0, -float(depth_mm))
    return merge(cube_lineset(outer_mm, c, yaw_deg, pitch_deg), cube_lineset(inner_mm, c, yaw_deg, pitch_deg))


def sample_lineset(points, lines, eye_distance_mm, spacing_mm, d_min_mm):
    """Point cloud of a line set, every line sampled at (k + 1/2) / n so that the n points are about spacing_mm
    apart as seen from the central eye (0, 0, D); the end points are left out, so vertices shared by lines are not
    doubled.

    Returns a dict of float64 arrays (design frame): x, y (the point), d (depth, > 0 behind the disc, |d| >= d_min),
    ycr (height where the line from the central eye to the point crosses the disc: the rows that carry it), xcr (the
    same for x), line (index of the line it samples)."""
    D = float(eye_distance_mm)
    P = np.asarray(points, dtype=np.float64)
    out = {k: [] for k in ("x", "y", "d", "line")}
    for li, (a, b) in enumerate(np.asarray(lines, dtype=np.int64)):
        p0, p1 = P[a], P[b]
        s0, s1 = D / (D - p0[2]), D / (D - p1[2])
        proj = math.hypot(p1[0] * s1 - p0[0] * s0, p1[1] * s1 - p0[1] * s0)
        n = max(1, int(math.ceil(proj / float(spacing_mm))))
        t = (np.arange(n) + 0.5) / n
        q = p0[None, :] + t[:, None] * (p1 - p0)[None, :]
        out["x"].append(q[:, 0])
        out["y"].append(q[:, 1])
        out["d"].append(-q[:, 2])
        out["line"].append(np.full(n, li))
    c = {k: np.concatenate(v) for k, v in out.items()}
    d = c["d"]
    c["d"] = np.where(np.abs(d) < d_min_mm, np.where(d < 0, -d_min_mm, d_min_mm), d)
    s = D / (D + c["d"])
    c["xcr"] = c["x"] * s
    c["ycr"] = c["y"] * s
    c["line"] = c["line"].astype(np.int64)
    return c


def footprint(cloud, eye_distance_mm, eyebox_rel):
    """(lo, hi) x on the disc (design frame) of the bits that send a point's light into the eyebox:
    X = x + (x_e - x) d / (D + d) for the eyebox edges x_e (mirrored for points in front of the disc)."""
    D = float(eye_distance_mm)
    x, d = cloud["x"], cloud["d"]
    k = d / (D + d)
    a = x + (eyebox_rel[0] - x) * k
    b = x + (eyebox_rel[1] - x) * k
    return np.minimum(a, b), np.maximum(a, b)


# ---------------------------------------------------------------- wires (the line primitive on a disc)
def lineset_to_wires(points, lines, thickness_mm, fixed=False):
    """Wires of a line set: {"p0", "p1": (M, 3) end points as (x, y, depth), depth > 0 behind the disc; "h": (M,)
    vertical thickness on the disc, mm; "fixed": (M,) bool, a wire written at full strength (a marker) instead of
    being levelled with the others}."""
    P = np.asarray(points, dtype=np.float64)
    L = np.asarray(lines, dtype=np.int64)
    p0, p1 = P[L[:, 0]].copy(), P[L[:, 1]].copy()
    p0[:, 2], p1[:, 2] = -p0[:, 2], -p1[:, 2]
    return {"p0": p0, "p1": p1, "h": np.full(len(L), float(thickness_mm)), "fixed": np.full(len(L), bool(fixed))}


def merge_wires(*wires):
    return {k: np.concatenate([w[k] for w in wires]) for k in ("p0", "p1", "h", "fixed")}


def marker_wires(xc_mm, yc_mm, size_mm, depth_mm, eye_distance_mm, row_mm=0.15):
    """A filled square of side size_mm seen at (xc, yc) on the disc, depth_mm behind it: thin wires along the track,
    one above the other, written at full strength. Something bright to find the viewing position with.
    (Not one thick wire: away from 12 o'clock the tracks are tilted, and the light of a frame fans out across its
    track, not vertically; a frame far from a wire's axis would send it past the eyebox.)"""
    k = (eye_distance_mm + depth_mm) / eye_distance_mm
    n = max(1, int(round(size_mm / row_mm)))
    y = yc_mm + ((np.arange(n) + 0.5) / n - 0.5) * size_mm
    p0 = np.stack([np.full(n, (xc_mm - 0.5 * size_mm) * k), y * k, np.full(n, float(depth_mm))], axis=1)
    p1 = np.stack([np.full(n, (xc_mm + 0.5 * size_mm) * k), y * k, np.full(n, float(depth_mm))], axis=1)
    return {"p0": p0, "p1": p1, "h": np.full(n, size_mm / n), "fixed": np.ones(n, dtype=bool)}


def wires_cloud(wires, eye_distance_mm, spacing_mm):
    """Points along (and, for thick wires, across) the wires, about spacing_mm apart as seen from the central eye:
    the same dict as sample_lineset. Used for the patch's extent and for drawing what the eye should see."""
    D = float(eye_distance_mm)
    out = {k: [] for k in ("x", "y", "d", "xcr", "ycr", "line")}
    for li in range(len(wires["h"])):
        p0, p1, h = wires["p0"][li], wires["p1"][li], float(wires["h"][li])
        s0, s1 = D / (D + p0[2]), D / (D + p1[2])
        proj = math.hypot(p1[0] * s1 - p0[0] * s0, p1[1] * s1 - p0[1] * s0)
        n = max(2, int(math.ceil(proj / float(spacing_mm))) + 1)
        t = np.linspace(0.0, 1.0, n)
        q = p0[None, :] + t[:, None] * (p1 - p0)[None, :]
        rows = max(1, int(round(h / float(spacing_mm)))) if h > 2.5 * spacing_mm else 1
        for off in (np.arange(rows) + 0.5) / rows * h - 0.5 * h if rows > 1 else (0.0,):
            s = D / (D + q[:, 2])
            ycr = q[:, 1] * s + off
            out["x"].append(q[:, 0])
            out["d"].append(q[:, 2])
            out["xcr"].append(q[:, 0] * s)
            out["ycr"].append(ycr)
            out["y"].append(ycr / s)
            out["line"].append(np.full(n, li))
    c = {k: np.concatenate(v) for k, v in out.items()}
    c["line"] = c["line"].astype(np.int64)
    return c


def depth_extent(yaw_deg, pitch_deg):
    """Front-to-back extent of a unit cube turned by yaw and pitch."""
    return float(np.abs(rotation(yaw_deg, pitch_deg)[2]).sum())
