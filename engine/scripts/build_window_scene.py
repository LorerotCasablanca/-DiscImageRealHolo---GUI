"""Build the Mitsuba scene for a whole-disc window hologram: a bunny and a dragon side by side in the upper half of
the disc, a tesseract and an icosahedron in the lower half, all floating in the dark behind the disc (--side
behind, the default) or in front of it, between the disc and the viewer (--side front).

    python scripts/build_window_scene.py --targets "...\\Path Tracing\\Targets" --out "...\\scenes\\window_dragon_bunny.xml"

The scene is written at true scale (metres) for scripts/make_window_hologram.py: the eye (the scene's camera) at the
origin looks along +z, the disc is the window at z = eye distance, centred on the axis. World +x is the left of the
picture (Mitsuba's camera), +y is up. The objects keep their orientation either way; --side only says on which side
of the disc they stand, --near how far from it.

A disc steers light along its tracks only, so its window is two fans, above and below the hub, and two dark wedges at
3 and 9 o'clock (realholo.window). Each fan holds two objects side by side, each as large as it can be with its
surface seen at nearly full brightness by both eyes (eyes at +-32.5 mm). In each pair the left object is farther
from the viewer than the right one, so that they shift against each other when the head moves and the key light,
from the upper left, throws no shadow of one onto the other. An object in front of
the disc is seen only where the disc is behind it: with --side front no part of an object may fall on the hub or
past the window's edge (--clip 0), where it would be cut by something farther away than itself.

  top     bunny (left) and dragon (right): the meshes of the Targets folder, turned towards each other;
  bottom  a tesseract (left): two cubes, one inside the other, joined corner to corner, made of thin rods; and an
          icosahedron (right) with flat faces, written as a .ply next to the scene.
"""
import argparse
import dataclasses
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from realholo import calibrations, window                            # noqa: E402
from realholo.config import Design                                   # noqa: E402
from realholo.target import rotation                                 # noqa: E402

EYES = (-32.5, 0.0, 32.5)
SIDES = ("behind", "front")
LEGACY_SIDES = {"entrante": "behind", "uscente": "front"}      # the Italian names of earlier versions, still accepted


def side_of(value):
    """behind or front, from the English name or from the Italian one of earlier versions."""
    return LEGACY_SIDES.get(value, value)


def add_side_option(ap, default, help):
    """--side behind|front; the hidden --verso entrante|uscente of earlier versions sets it too."""
    ap.add_argument("--side", type=side_of, choices=SIDES, default=default, help=help)
    ap.add_argument("--verso", dest="side", type=side_of, choices=SIDES, default=argparse.SUPPRESS,
                    help=argparse.SUPPRESS)


def depth_text(d):
    """Where an object stands, from the depths of its points (mm, > 0 behind the disc)."""
    lo, hi = float(np.min(d)), float(np.max(d))
    if lo >= 0:
        return f"{lo:.0f}..{hi:.0f} mm behind the disc"
    if hi <= 0:
        return f"{-hi:.0f}..{-lo:.0f} mm in front of the disc"
    return f"from {-lo:.0f} mm in front of the disc to {hi:.0f} mm behind it"


def read_ply_vertices(path):
    """(n, 3) vertex positions of an ASCII or binary little-endian PLY whose first vertex properties are x, y, z."""
    with open(path, "rb") as fh:
        fmt, n, props, in_vertex = None, 0, [], False
        while True:
            line = fh.readline().decode("ascii", "replace").strip()
            if line.startswith("format"):
                fmt = line.split()[1]
            elif line.startswith("element"):
                in_vertex = line.split()[1] == "vertex"
                if in_vertex:
                    n = int(line.split()[2])
            elif line.startswith("property") and in_vertex:
                props.append(line.split()[1])
            elif line == "end_header":
                break
        if fmt == "ascii":
            return np.loadtxt(fh, max_rows=n, usecols=(0, 1, 2), dtype=np.float64)
        if fmt != "binary_little_endian":
            raise ValueError(f"{path}: PLY format {fmt} not handled")
        kinds = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1", "uint8": "u1",
                 "int": "<i4", "int32": "<i4"}
        dt = np.dtype([(f"p{i}", kinds[p]) for i, p in enumerate(props)])
        a = np.frombuffer(fh.read(n * dt.itemsize), dtype=dt, count=n)
        return np.stack([a["p0"], a["p1"], a["p2"]], axis=1).astype(np.float64)


def rot_y(deg):
    """Mitsuba's rotate about +y."""
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def rgb(v):
    return f'<rgb name="reflectance" value="{v}, {v}, {v}"/>'


class Thing:
    """An object of the scene at unit size: sample points of its surface in world axes about its own origin
    (self.w), from which its size and place are fitted; xml() writes it at a size (mm per unit) and a world position
    of that origin (m). out: the object stands in front of the disc instead of behind it."""
    name = ""
    out = False

    def _set(self, w, keep=2500, seed=0):
        self.lo, self.hi = w.min(0), w.max(0)
        if len(w) > keep:
            sel = np.random.default_rng(seed).choice(len(w), keep, replace=False)
            w = w[np.concatenate([sel, w.argmin(0), w.argmax(0)])]
        self.w = w

    def design(self, size, xc, yb, near):
        """Design-frame (x right, y up, depth behind the disc), mm, of the sample points: bounding box centred at
        x = xc, its bottom at y = yb, its point nearest the disc `near` from it: behind the disc, or in front of it
        (negative depths) for an object that comes out. A negative `near` lets the object cross the disc by that
        much."""
        x = -(self.w[:, 0] - 0.5 * (self.lo[0] + self.hi[0])) * size + xc
        y = (self.w[:, 1] - self.lo[1]) * size + yb
        if self.out:
            d = (self.w[:, 2] - self.hi[2]) * size - near
        else:
            d = (self.w[:, 2] - self.lo[2]) * size + near
        return x, y, d

    def origin(self, size, xc, yb, near, eye_distance):
        """World position (m) of the object's origin for that placement."""
        depth = -near - self.hi[2] * size if self.out else near - self.lo[2] * size
        return ((-xc - 0.5 * (self.lo[0] + self.hi[0]) * size) * 1e-3, (yb - self.lo[1] * size) * 1e-3,
                (eye_distance + depth) * 1e-3)


class Mesh(Thing):
    """A .ply turned by yaw about the vertical; its origin is the centre of the mesh's bounding box."""

    texture = None

    def __init__(self, name, path, yaw, reflectance):
        v = read_ply_vertices(path)
        self.name, self.path, self.yaw, self.reflectance = name, path, yaw, reflectance
        self.centre = 0.5 * (v.min(0) + v.max(0))
        self._set((v - self.centre) @ rot_y(yaw).T)

    def xml(self, size, pos, rel):
        c = self.centre
        material = (f'<texture type="bitmap" name="reflectance"><string name="filename" '
                    f'value="{rel(self.texture)}"/></texture>') if self.texture else rgb(self.reflectance)
        return f"""    <shape type="ply">
        <string name="filename" value="{rel(self.path)}"/>
        <bsdf type="diffuse">
            {material}
        </bsdf>
        <transform name="to_world">
            <translate x="{-c[0]:.6f}" y="{-c[1]:.6f}" z="{-c[2]:.6f}"/>
            <rotate x="0" y="1" z="0" angle="{self.yaw:g}"/>
            <scale value="{size * 1e-3:.6f}"/>
            <translate x="{pos[0]:.6f}" y="{pos[1]:.6f}" z="{pos[2]:.6f}"/>
        </transform>
    </shape>
"""


class Tesseract(Thing):
    """Two concentric cubes (edges 1 and `inner`) joined corner to corner, of rods of radius `rod` (in outer edges),
    turned by yaw and pitch: the usual picture of a tesseract."""

    def __init__(self, name, inner=0.45, rod=0.022, yaw=32.0, pitch=22.0, reflectance=0.85):
        self.name, self.rod, self.reflectance = name, rod, reflectance
        v = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
        cube = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.count_nonzero(v[i] != v[j]) == 1]
        R = rotation(yaw, pitch)
        self.v = np.concatenate([v, v * inner]) @ R.T
        self.edges = cube + [(i + 8, j + 8) for i, j in cube] + [(i, i + 8) for i in range(8)]
        t = np.linspace(0.0, 1.0, 9)
        axis = np.concatenate([self.v[i] + t[:, None] * (self.v[j] - self.v[i]) for i, j in self.edges])
        off = rod * 1.3 * np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
        self._set((axis[:, None, :] + off[None, :, :]).reshape(-1, 3), keep=10 ** 9)

    def xml(self, size, pos, rel):
        s = size * 1e-3
        P = self.v * s + np.asarray(pos)
        mat = f"""        <bsdf type="twosided">
            <bsdf type="diffuse">
                {rgb(self.reflectance)}
            </bsdf>
        </bsdf>
"""
        out = []
        for i, j in self.edges:
            out.append(f"""    <shape type="cylinder">
        <point name="p0" x="{P[i, 0]:.6f}" y="{P[i, 1]:.6f}" z="{P[i, 2]:.6f}"/>
        <point name="p1" x="{P[j, 0]:.6f}" y="{P[j, 1]:.6f}" z="{P[j, 2]:.6f}"/>
        <float name="radius" value="{self.rod * s:.6f}"/>
{mat}    </shape>
""")
        for p in P:
            out.append(f"""    <shape type="sphere">
        <point name="center" x="{p[0]:.6f}" y="{p[1]:.6f}" z="{p[2]:.6f}"/>
        <float name="radius" value="{1.3 * self.rod * s:.6f}"/>
        <bsdf type="diffuse">
            {rgb(self.reflectance)}
        </bsdf>
    </shape>
""")
        return "".join(out)


class Icosahedron(Thing):
    """A regular icosahedron of circumscribed diameter 1 with flat faces, turned so that no face looks straight at
    the eye; written as a .ply (its vertices already turned) next to the scene."""

    def __init__(self, name, path, yaw=20.0, pitch=14.0, reflectance=0.85):
        self.name, self.path, self.reflectance = name, path, reflectance
        g = (1.0 + math.sqrt(5.0)) / 2.0
        v = np.array([[0, s1, s2 * g] for s1 in (-1, 1) for s2 in (-1, 1)], dtype=np.float64)
        v = np.concatenate([v, v[:, [1, 2, 0]], v[:, [2, 0, 1]]])
        v *= 0.5 / np.linalg.norm(v[0])
        edge = 2.0 * 0.5 / np.linalg.norm([0, 1, g])
        faces = [(i, j, k) for i in range(12) for j in range(i + 1, 12) for k in range(j + 1, 12)
                 if all(abs(np.linalg.norm(v[a] - v[b]) - edge) < 1e-6 for a, b in ((i, j), (j, k), (i, k)))]
        self.v = v @ rotation(yaw, pitch).T
        self.faces = []
        for i, j, k in faces:                     # outward winding
            n = np.cross(self.v[j] - self.v[i], self.v[k] - self.v[i])
            self.faces.append((i, j, k) if np.dot(n, self.v[i]) > 0 else (i, k, j))
        self._set(self.v)

    def xml(self, size, pos, rel):
        with open(self.path, "w", encoding="ascii", newline="\n") as fh:
            fh.write("ply\nformat ascii 1.0\ncomment regular icosahedron, circumscribed diameter 1 "
                     "(scripts/build_window_scene.py)\n"
                     f"element vertex {len(self.v)}\nproperty float x\nproperty float y\nproperty float z\n"
                     f"element face {len(self.faces)}\nproperty list uchar int vertex_indices\nend_header\n")
            fh.writelines(f"{p[0]:.8f} {p[1]:.8f} {p[2]:.8f}\n" for p in self.v)
            fh.writelines(f"3 {i} {j} {k}\n" for i, j, k in self.faces)
        return f"""    <shape type="ply">
        <string name="filename" value="{rel(self.path)}"/>
        <boolean name="face_normals" value="true"/>
        <bsdf type="diffuse">
            {rgb(self.reflectance)}
        </bsdf>
        <transform name="to_world">
            <scale value="{size * 1e-3:.6f}"/>
            <translate x="{pos[0]:.6f}" y="{pos[1]:.6f}" z="{pos[2]:.6f}"/>
        </transform>
    </shape>
"""


def fits(thing, design, preset, band, size, xc, yb, near, side, split, gap, clip=0.0):
    """The sample points are seen through the window by the three eyes (all but a share `clip` of them, which may
    hide behind the hub or the window's edge, never beyond the disc's rim), and for the central eye the object stays
    on its side of split."""
    x, y, d = thing.design(size, xc, yb, near)
    D = design.eye_distance_mm
    k = d / (D + d)
    Y = y * (1 - k)
    for ex in EYES:
        X = x + (ex - x) * k
        if np.hypot(X, Y).max() > preset.outer_mm - band.ring_margin_mm:
            return False
        if float(np.mean(~window.sees(design, preset, band, X, Y, ex))) > clip:
            return False
        if ex == 0.0 and ((side < 0 and X.max() > split - 0.5 * gap) or (side > 0 and X.min() < split + 0.5 * gap)):
            return False
    return True


def largest(thing, design, preset, band, near, side, split, gap, clip, bottoms, sizes=(8.0, 420.0)):
    """(size, xc, yb): the largest size (mm per unit) at which the object fits, and where; bottoms: the heights
    tried for the bottom of its bounding box."""
    best = (0.0, 0.0, 0.0)
    for xc in np.arange(6.0, 42.0, 1.0) * side + split:
        for yb in bottoms:
            lo, hi = best[0], sizes[1]
            if not fits(thing, design, preset, band, max(lo, sizes[0]), xc, yb, near, side, split, gap, clip):
                continue
            lo = max(lo, sizes[0])
            while hi - lo > 0.005 * lo:
                mid = 0.5 * (lo + hi)
                ok = fits(thing, design, preset, band, mid, xc, yb, near, side, split, gap, clip)
                lo, hi = (mid, hi) if ok else (lo, mid)
            if lo > best[0]:
                best = (lo, float(xc), float(yb))
    return best


def place_pair(left, right, design, preset, band, nears, gap, clip, bottoms, say=print):
    """The two objects of a fan, as large as each other on the disc as they can be: [(size, xc, yb), ...]."""
    best = None
    for split in np.arange(-14.0, 14.1, 2.0):
        a = largest(left, design, preset, band, nears[0], -1, split, gap, clip, bottoms)
        b = largest(right, design, preset, band, nears[1], +1, split, gap, clip, bottoms)
        ha, hb = a[0] * (left.hi[1] - left.lo[1]), b[0] * (right.hi[1] - right.lo[1])
        if a[0] > 0 and b[0] > 0 and (best is None or min(ha, hb) + 0.25 * max(ha, hb) > best[0]):
            best = (min(ha, hb) + 0.25 * max(ha, hb), a, b)
    if best is None:
        raise SystemExit(f"{left.name} and {right.name} do not fit their fan")
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", required=True, help="folder with dragon_vrip.ply and bun_zipper.ply")
    ap.add_argument("--out", required=True, help="the scene .xml to write")
    ap.add_argument("--preset", default="verbatim-dvd-r-azo-43533")
    ap.add_argument("--eye-distance", type=float, default=400.0)
    ap.add_argument("--eyebox", type=float, default=100.0)
    ap.add_argument("--lamp-distance", type=float, default=800.0)
    ap.add_argument("--u-full", type=float, default=0.25,
                    help="the objects stay where both eyes have |u| above this (0.25: at least 63 %% of full brightness)")
    ap.add_argument("--bunny-yaw", type=float, default=-30.0)
    ap.add_argument("--dragon-yaw", type=float, default=-150.0)
    add_side_option(ap, SIDES[0], "behind: the objects behind the disc, seen inside it; front: in front of it, coming "
                                  "out of it")
    ap.add_argument("--near", type=float, nargs=4, default=None,
                    help="distance from the disc of each object's point nearest to it, mm: bunny, dragon, tesseract, "
                         "icosahedron (negative: the object crosses the disc by that much). Default 20 8 18 8, and "
                         "8 20 8 18 with --side front: either way the left object of a pair is the farther from "
                         "the viewer")
    ap.add_argument("--gap", type=float, default=2.0, help="clear space between two neighbours for the central eye, mm")
    ap.add_argument("--clip", type=float, default=None,
                    help="share of the bunny's and the dragon's surface that may hide behind the hub or the window's "
                         "lower edge (their feet): they get larger. Default 0.05, and 0 with --side front")
    ap.add_argument("--preview", default=None, help="also render the central eye's view to this .png")
    a = ap.parse_args()
    out = a.side == "front"
    if a.clip is None:
        a.clip = 0.0 if out else 0.05
    if a.near is None:
        a.near = (8.0, 20.0, 8.0, 18.0) if out else (20.0, 8.0, 18.0, 8.0)

    preset = calibrations.resolve(a.preset)
    d = Design(center_mm=(0.0, 0.0), eye_distance_mm=a.eye_distance, eyebox_mm=a.eyebox,
               lamp_distance_mm=a.lamp_distance, carrier_u=0.5)
    band = window.Band.of(d, preset)
    d = window.fit_carrier(d, preset, band)
    strict = dataclasses.replace(band, u_lo=a.u_full, ring_margin_mm=1.0)
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.out))[0]
    things = [Mesh("bunny", os.path.join(a.targets, "bun_zipper.ply"), a.bunny_yaw, 0.85),
              Mesh("dragon", os.path.join(a.targets, "dragon_vrip.ply"), a.dragon_yaw, 0.8),
              Tesseract("tesseract"),
              Icosahedron("icosahedron", os.path.join(out_dir, stem + "_icosahedron.ply"))]
    for t in things:
        t.out = out
    top = place_pair(things[0], things[1], d, preset, strict, a.near[0:2], a.gap, a.clip, np.arange(6.0, 34.0, 1.0))
    bottom = place_pair(things[2], things[3], d, preset, strict, a.near[2:4], a.gap, 0.0, np.arange(-57.0, -24.0, 1.0))
    E = a.eye_distance

    def rel(p):
        try:
            return os.path.relpath(p, out_dir).replace("\\", "/")
        except ValueError:                                          # another drive
            return os.path.abspath(p).replace("\\", "/")

    where = ("the objects are in front of the disc, between it and the eye (they come out of it)" if out
             else "everything is behind the disc, in the dark")

    xml = [f"""<scene version="3.0.0">
    <!-- Whole-disc window hologram (scripts/build_window_scene.py; made for scripts/make_window_hologram.py).
         Units: metres, true scale. The eye (this camera) is at the origin and looks along +z; the disc is the window
         at z = {E * 1e-3:.3f}, centred on the axis (recordable ring {preset.inner_mm:.1f}..{preset.outer_mm:.1f} mm).
         World +x is the LEFT of the picture, +y is up; {where}.
         The window is two fans, above and below the hub (the tracks are vertical at 3 and 9 o'clock): bunny and
         dragon in the top fan, tesseract and icosahedron in the bottom fan.
         Only the camera's position and direction are used by the hologram; fov and film are for previews. -->
{camera_and_lights(E)}
"""]
    for t, (size, xc, yb), near in zip(things, list(top) + list(bottom), a.near):
        x, y, dd = t.design(size, xc, yb, near)
        print(f"{t.name}: {np.ptp(x):.1f} x {np.ptp(y):.1f} mm, {depth_text(dd)}, centre "
              f"x {xc:+.1f} mm, y {yb:+.1f}..{yb + np.ptp(y):+.1f} mm ({size:.1f} mm per unit)")
        xml.append(f"    <!-- {t.name}: {np.ptp(x):.1f} x {np.ptp(y):.1f} mm, {depth_text(dd)} -->\n")
        xml.append(t.xml(size, t.origin(size, xc, yb, near, E), rel))
    xml.append("</scene>\n")
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("".join(xml))
    print(f"lamp {d.lamp_angle_deg:.1f} deg; window fans for the central eye at r = 40 mm: {window.fan_angles(d, band)}")
    print(f"scene -> {a.out}")
    if a.preview:
        render_preview(a.out, a.preview, d, preset, band, E)


def camera_and_lights(E, ambient=0.12, key=2.5):
    """The scene's camera (the eye) and lights, for a disc at E mm: a uniform ambient radiance and a key light's
    irradiance."""
    fov = 2.0 * math.degrees(math.atan(62.0 / E))
    return f"""    <sensor type="perspective">
        <transform name="to_world">
            <lookat origin="0, 0, 0" target="0, 0, 1" up="0, 1, 0"/>
        </transform>
        <float name="fov" value="{fov:.3f}"/>
        <film type="hdrfilm">
            <integer name="width" value="720"/>
            <integer name="height" value="720"/>
        </film>
    </sensor>

    <emitter type="constant">
        <spectrum name="radiance" value="{ambient:g}"/>
    </emitter>

    <!-- Key light from the upper left, a little in front of the objects: faces turned away from it stay dim -->
    <emitter type="directional">
        <vector name="direction" value="-0.75, -0.7, 0.7"/>
        <spectrum name="irradiance" value="{key:g}"/>
    </emitter>
"""


def render_preview(scene, png, d, preset, band, E):
    """The central eye's view of the scene, with the recordable ring and the window's fans drawn on it."""
    os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    img = mi.render(mi.load_file(scene), integrator=mi.load_dict({"type": "path", "max_depth": 6, "hide_emitters": True}),
                    spp=64)
    mi.util.write_bitmap(png, img, write_async=False)
    from PIL import Image, ImageDraw
    im = Image.open(png).convert("RGB")
    dr = ImageDraw.Draw(im)
    s = im.width / (2 * 62.0)
    c = im.width / 2
    for r in (preset.inner_mm, preset.outer_mm):
        dr.ellipse([c - r * s, c - r * s, c + r * s, c + r * s], outline=(255, 80, 80))
    fa = window.fan_angles(d, band)
    for sign, key in ((1, "lamp_side"), (-1, "far_side")):
        for kind, col in (("ends_deg", (255, 200, 0)), ("full_deg", (120, 255, 120))):
            t = math.radians(fa[key][kind])
            for up in (1, -1):
                dr.line([c, c, c + sign * 60 * s * math.sin(t), c - up * 60 * s * math.cos(t)], fill=col)
    im.save(png)
    print(f"preview -> {png} (red: recordable ring; yellow: where the window ends for the central eye; green: "
          f"where it has faded to 73 %)")


if __name__ == "__main__":
    main()
