"""Build the Mitsuba scene for a whole-disc window hologram of a great white shark with its jaws wide open, coming at
the viewer out of the top fan of the window: its head in front of the disc, its tail still behind it (--side
front, the default), or the whole shark behind the disc, inside it (--side behind).

    python scripts/build_shark_scene.py --glb "...\\female_white_shark_rigged_9anims.glb" --out out\\shark\\shark.xml

The model is a rigged glTF binary (.glb, or a folder holding one): its mesh is posed at one instant of one of its
animations (default WS_Attack_Bite at 1.333 s, where the jaws are widest; no animation: the rest pose) by linear
blend skinning, and written as a .ply next to the scene, in the model's units, with its texture turned to grey (its
luminance): the hologram shows one colour, and in red light red gums would be as bright as the teeth, in grey they
are dark. The scene is at true scale for scripts/make_window_hologram.py, in the frame of
scripts/build_window_scene.py (the eye at the origin looking along +z, the disc at z = eye distance, world +x the
left of the picture), with its camera and lights.

The shark faces the viewer, turned by --yaw (its head to the right of the picture, its tail to the left), --pitch
(head up) and --roll (its back to the right of the picture); the default, yaw 20, pitch -15, roll 65, lays it along
the fan with its open mouth towards the eyes, which makes it the largest. Its point nearest to the viewer is --near
mm in front of the disc (behind it with --side behind), and it is as large as it can be with
  * all of it that is in front of the disc seen by both eyes (+-32.5 mm) and the central one, on the window, where
    |u| is above --u-full: in front of the disc nothing may be cut by the hub or by the window's edge, which are
    farther away than it is;
  * no more than --clip of what is behind the disc hidden from any of the three eyes by the hub or the window's
    edge, as by the frame of a window;
  * nothing deeper than --max-depth behind the disc (0 with --all-in-front: all of the shark in front of it).
"""
import argparse
import dataclasses
import json
import math
import os
import struct
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from realholo import calibrations, window                            # noqa: E402
from realholo.config import Design                                   # noqa: E402
from build_window_scene import EYES, add_side_option, camera_and_lights, depth_text, render_preview   # noqa: E402

ANIMATION = "WS_Attack_Bite"
INSTANT = 1.333                    # s: the jaws at their widest in WS_Attack_Bite
COMPONENT = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


class Glb:
    """A glTF binary: its JSON (self.g) and its binary chunk (self.bin)."""

    def __init__(self, path):
        with open(path, "rb") as fh:
            b = fh.read()
        magic, version, _ = struct.unpack("<4sII", b[:12])
        if magic != b"glTF" or version != 2:
            raise SystemExit(f"{path}: not a glTF 2 binary (.glb)")
        n, = struct.unpack("<I", b[12:16])
        self.g = json.loads(b[20:20 + n])
        m, = struct.unpack("<I", b[20 + n:24 + n])
        self.bin = b[28 + n:28 + n + m]
        self.path = path

    def view(self, i):
        v = self.g["bufferViews"][i]
        o = v.get("byteOffset", 0)
        return self.bin[o:o + v["byteLength"]]

    def accessor(self, i):
        """(count, width) array of an accessor (no sparse accessors)."""
        a = self.g["accessors"][i]
        dt, w = np.dtype(COMPONENT[a["componentType"]]), WIDTH[a["type"]]
        v = self.g["bufferViews"][a["bufferView"]]
        stride = v.get("byteStride", dt.itemsize * w)
        raw = np.frombuffer(self.bin, np.uint8, count=stride * (a["count"] - 1) + dt.itemsize * w,
                            offset=v.get("byteOffset", 0) + a.get("byteOffset", 0))
        rows = np.lib.stride_tricks.as_strided(raw, (a["count"], dt.itemsize * w), (stride, 1))
        out = rows.copy().view(dt).reshape(a["count"], w).astype(np.float64)
        if a.get("normalized"):
            out /= float(np.iinfo(dt).max)
        return out

    def pose(self, animation, t):
        """{node: {path: value}} of an animation at time t (s): LINEAR (slerp for rotations) and STEP samplers."""
        names = [x.get("name") for x in self.g.get("animations", [])]
        if animation not in names:
            raise SystemExit(f"{self.path}: no animation {animation!r}; there are {', '.join(map(str, names))}")
        anim = self.g["animations"][names.index(animation)]
        out = {}
        for ch in anim["channels"]:
            s = anim["samplers"][ch["sampler"]]
            if s.get("interpolation", "LINEAR") == "CUBICSPLINE":
                raise SystemExit(f"{self.path}: cubic spline animations are not handled")
            T, V = self.accessor(s["input"])[:, 0], self.accessor(s["output"])
            k = int(np.clip(np.searchsorted(T, t, side="right") - 1, 0, len(T) - 1))
            if s.get("interpolation", "LINEAR") == "STEP" or k == len(T) - 1 or t <= T[0]:
                v = V[k]
            else:
                f = float((t - T[k]) / (T[k + 1] - T[k]))
                v = slerp(V[k], V[k + 1], f) if ch["target"]["path"] == "rotation" else V[k] + f * (V[k + 1] - V[k])
            out.setdefault(ch["target"]["node"], {})[ch["target"]["path"]] = v
        return out

    def world(self, pose):
        """4x4 world matrix of every node, the animated ones in that pose."""
        nodes = self.g["nodes"]
        parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
        M = {}

        def local(i):
            n, p = nodes[i], pose.get(i, {})
            if "matrix" in n and not p:
                return np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
            t = p.get("translation", np.array(n.get("translation", [0.0, 0.0, 0.0])))
            r = p.get("rotation", np.array(n.get("rotation", [0.0, 0.0, 0.0, 1.0])))
            s = p.get("scale", np.array(n.get("scale", [1.0, 1.0, 1.0])))
            L = np.eye(4)
            L[:3, :3] = quaternion_matrix(r) * np.asarray(s)[None, :]
            L[:3, 3] = t
            return L

        def get(i):
            if i not in M:
                M[i] = (get(parent[i]) if i in parent else np.eye(4)) @ local(i)
            return M[i]

        for i in range(len(nodes)):
            get(i)
        return M

    def posed_mesh(self, animation=None, t=0.0):
        """The first mesh of the file in a pose: positions, normals, texture coordinates (n, ...), triangles, and the
        bytes and MIME type of its base colour texture (None if it has none)."""
        nodes = self.g["nodes"]
        node = next((i for i, n in enumerate(nodes) if "mesh" in n), None)
        if node is None:
            raise SystemExit(f"{self.path}: no mesh")
        M = self.world(self.pose(animation, t) if animation else {})
        skin = self.g["skins"][nodes[node]["skin"]] if "skin" in nodes[node] else None
        if skin:
            ibm = self.accessor(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
            inv = np.linalg.inv(M[node])
            joint = np.stack([inv @ M[j] @ ibm[k] for k, j in enumerate(skin["joints"])])
        P, N, UV, F, n0 = [], [], [], [], 0
        prims = self.g["meshes"][nodes[node]["mesh"]]["primitives"]
        for pr in prims:
            if pr.get("mode", 4) != 4:
                continue
            at = pr["attributes"]
            p = self.accessor(at["POSITION"])
            nn = self.accessor(at["NORMAL"]) if "NORMAL" in at else None
            if skin:
                A = np.zeros((len(p), 4, 4))
                s = 0
                while f"JOINTS_{s}" in at:
                    J = self.accessor(at[f"JOINTS_{s}"]).astype(np.int64)
                    W = self.accessor(at[f"WEIGHTS_{s}"])
                    A += np.einsum("vk,vkab->vab", W, joint[J])
                    s += 1
            else:
                A = np.broadcast_to(M[node], (len(p), 4, 4))
            P.append(np.einsum("vab,vb->va", A[:, :3, :3], p) + A[:, :3, 3])
            if nn is not None:
                nn = np.einsum("vab,vb->va", np.linalg.inv(A[:, :3, :3]).transpose(0, 2, 1), nn)
                N.append(nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12))
            UV.append(self.accessor(at["TEXCOORD_0"]) if "TEXCOORD_0" in at else np.zeros((len(p), 2)))
            idx = self.accessor(pr["indices"])[:, 0].astype(np.int64) if "indices" in pr else np.arange(len(p))
            F.append(idx.reshape(-1, 3) + n0)
            n0 += len(p)
        tex = None
        mat = prims[0].get("material")
        if mat is not None:
            ref = self.g["materials"][mat].get("pbrMetallicRoughness", {}).get("baseColorTexture")
            if ref is not None:
                img = self.g["images"][self.g["textures"][ref["index"]]["source"]]
                if "bufferView" in img:
                    tex = (bytes(self.view(img["bufferView"])), img.get("mimeType", ""))
                elif "uri" in img and not img["uri"].startswith("data:"):
                    with open(os.path.join(os.path.dirname(self.path), img["uri"]), "rb") as fh:
                        tex = (fh.read(), "")
        return (np.concatenate(P), np.concatenate(N) if len(N) == len(P) else None, np.concatenate(UV),
                np.concatenate(F), tex)


def quaternion_matrix(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(a, b, f):
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        q = a + f * (b - a)
    else:
        th = math.acos(d)
        q = (math.sin((1 - f) * th) * a + math.sin(f * th) * b) / math.sin(th)
    return q / np.linalg.norm(q)


def find_glb(path):
    if os.path.isfile(path):
        return path
    found = sorted(os.path.join(r, f) for r, _, fs in os.walk(path) for f in fs if f.lower().endswith(".glb"))
    if not found:
        raise SystemExit(f"--glb: no .glb in {path}")
    return found[0]


def write_ply(path, P, N, UV, F):
    """Binary .ply with positions, normals and texture coordinates (u, v as in glTF: v from the top of the image)."""
    names = ["x", "y", "z"] + (["nx", "ny", "nz"] if N is not None else []) + ["u", "v"]
    cols = [P] + ([N] if N is not None else []) + [UV]
    a = np.concatenate(cols, axis=1).astype("<f4")
    f = np.zeros(len(F), np.dtype([("n", "u1"), ("i", "<i4", 3)]))
    f["n"], f["i"] = 3, F
    with open(path, "wb") as fh:
        fh.write((f"ply\nformat binary_little_endian 1.0\ncomment posed by scripts/build_shark_scene.py\n"
                  f"element vertex {len(a)}\n" + "".join(f"property float {k}\n" for k in names)
                  + f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n").encode("ascii"))
        fh.write(a.tobytes())
        fh.write(f.tobytes())


def write_grey(data, path, size=2048):
    """The texture's luminance (linear, sRGB primaries) as an sRGB grey .png, at most size x size."""
    import io
    from PIL import Image
    im = Image.open(io.BytesIO(data)).convert("RGB")
    if max(im.size) > size:
        im = im.resize((size, size * im.height // im.width) if im.width >= im.height
                       else (size * im.width // im.height, size), Image.LANCZOS)
    c = np.asarray(im, dtype=np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    y = lin @ np.array([0.2126, 0.7152, 0.0722])
    s = np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(y, 1 / 2.4) - 0.055)
    Image.fromarray(np.round(np.clip(s, 0, 1) * 255).astype(np.uint8), "L").save(path)


def orientation(yaw, pitch, roll):
    """Model (glTF: +y up, head along +z, +x its left) to world (+x the picture's left, +y up, +z away from the eye):
    the shark faces the eye, its head turned by yaw towards the right of the picture, by pitch upwards, then rolled
    about its own axis by roll (positive: its back towards the right of the picture)."""
    a, b, c = (math.radians(v) for v in (yaw, pitch, roll))
    f = np.array([-math.sin(a) * math.cos(b), math.sin(b), -math.cos(a) * math.cos(b)])
    u = np.array([0.0, 1.0, 0.0]) - math.sin(b) * f
    u /= np.linalg.norm(u)
    u = u * math.cos(c) - np.cross(f, u) * math.sin(c)
    return np.stack([np.cross(u, f), u, f], axis=1)


def surface_samples(P, F, n, seed=0):
    """n points spread evenly over the surface, and the mesh's extreme vertices along 26 directions."""
    rng = np.random.default_rng(seed)
    A, B, C = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
    k = rng.choice(len(F), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    pts = (1 - s)[:, None] * A[k] + (s * (1 - r2))[:, None] * B[k] + (s * r2)[:, None] * C[k]
    dirs = np.array([[i, j, l] for i in (-1, 0, 1) for j in (-1, 0, 1) for l in (-1, 0, 1) if (i, j, l) != (0, 0, 0)])
    return np.concatenate([pts, P[np.unique(np.argmax(P @ dirs.T, axis=0))]])


class Placement:
    """The shark's points w (model units, turned to world axes) placed at size s (mm per unit), the centre of their
    bounding box at design x = xc, its bottom at y = yb, their point nearest to the viewer `near` mm in front of the
    disc (behind it with front False). w spreads evenly over the surface (shares are counted on it) and holds the
    mesh's extremes; extra: vertices checked one by one, found out of the window by an earlier fit."""

    def __init__(self, w, near, front):
        self.w, self.near, self.front, self.extra = w, near, front, None
        self.lo, self.hi = w.min(0), w.max(0)

    def design(self, s, xc, yb, w=None):
        w = self.w if w is None else w
        x = -(w[:, 0] - 0.5 * (self.lo[0] + self.hi[0])) * s + xc
        y = (w[:, 1] - self.lo[1]) * s + yb
        d = (w[:, 2] - self.lo[2]) * s + (-self.near if self.front else self.near)
        return x, y, d

    def world(self, s, xc, yb, E):
        """World position (m) of the model's origin."""
        return ((-xc - 0.5 * (self.lo[0] + self.hi[0]) * s) * 1e-3, (yb - self.lo[1] * s) * 1e-3,
                (E + (-self.near if self.front else self.near) - self.lo[2] * s) * 1e-3)


def project(design, x, y, d, ex):
    """Where the eye at (ex, 0) sees the points on the disc."""
    k = d / (design.eye_distance_mm + d)
    return x + (ex - x) * k, y * (1 - k)


def out_of_window(design, preset, band, x, y, d, max_depth):
    """bool per point: deeper than max_depth, or in front of the disc and off the window for one of the three eyes."""
    bad = d > max_depth
    out = d < 0
    for ex in EYES:
        X, Y = project(design, x[out], y[out], d[out], ex)
        off = ~window.sees(design, preset, band, X, Y, ex) | (np.hypot(X, Y) > preset.outer_mm - band.ring_margin_mm)
        bad[np.flatnonzero(out)[off]] = True
    return bad


def fits(pl, design, preset, band, s, xc, yb, clip, max_depth):
    """In front of the disc everything seen by the three eyes; behind it no more than clip hidden from any eye;
    nothing deeper than max_depth."""
    x, y, d = pl.design(s, xc, yb)
    if out_of_window(design, preset, band, x, y, d, max_depth).any():
        return False
    if pl.extra is not None and out_of_window(design, preset, band, *pl.design(s, xc, yb, pl.extra), max_depth).any():
        return False
    behind = d >= 0
    if behind.any():
        for ex in EYES:
            X, Y = project(design, x[behind], y[behind], d[behind], ex)
            if float(np.mean(~window.sees(design, preset, band, X, Y, ex))) > clip:
                return False
    return True


def largest(pl, design, preset, band, clip, max_depth, sizes=(2.0, 60.0), bottoms=None, centres=None):
    """(s, xc, yb): the largest size at which the shark fits the top fan, and where; bottoms, centres: the heights
    of the bottom of its bounding box and the x of its centre tried (default: the top fan's)."""
    best = (0.0, 0.0, 0.0)
    for yb in np.arange(-10.0, 50.0, 1.0) if bottoms is None else bottoms:
        for xc in np.arange(-40.0, 40.5, 1.0) if centres is None else centres:
            lo, hi = max(best[0], sizes[0]), sizes[1]
            if not fits(pl, design, preset, band, lo, xc, yb, clip, max_depth):
                continue
            while hi - lo > 0.003 * lo:
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if fits(pl, design, preset, band, mid, xc, yb, clip, max_depth) else (lo, mid)
            if lo > best[0]:
                best = (lo, float(xc), float(yb))
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glb", required=True, help="the shark's .glb, or a folder holding it")
    ap.add_argument("--out", required=True, help="the scene .xml to write; the posed .ply and the grey texture go next to it")
    ap.add_argument("--preset", default="verbatim-dvd-r-azo-43533")
    ap.add_argument("--eye-distance", type=float, default=400.0)
    ap.add_argument("--eyebox", type=float, default=100.0)
    ap.add_argument("--lamp-distance", type=float, default=800.0)
    ap.add_argument("--u-full", type=float, default=0.25,
                    help="the shark stays where the three eyes have |u| above this (0.25: at least 63 %% of full brightness)")
    add_side_option(ap, "front", "front: the head in front of the disc, coming out of it; behind: the whole shark behind it")
    ap.add_argument("--animation", default=ANIMATION, help="the animation that gives the pose ('' : the rest pose)")
    ap.add_argument("--time", type=float, default=INSTANT, help="s into the animation")
    ap.add_argument("--yaw", type=float, default=20.0, help="degrees: the head turned towards the right of the picture")
    ap.add_argument("--pitch", type=float, default=-15.0, help="degrees: the head turned up")
    ap.add_argument("--roll", type=float, default=65.0, help="degrees: the back turned towards the right of the picture")
    ap.add_argument("--near", type=float, default=None,
                    help="mm from the disc of the shark's point nearest to the viewer: in front of the disc (default 45) or, "
                         "with --side behind, behind it (default 8)")
    ap.add_argument("--max-depth", type=float, default=60.0, help="mm: no point of the shark deeper behind the disc")
    ap.add_argument("--all-in-front", action="store_true", help="the whole shark in front of the disc (--max-depth 0)")
    ap.add_argument("--tutto-fuori", dest="all_in_front", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--clip", type=float, default=0.15,
                    help="share of the shark behind the disc that may hide behind the hub or the window's edge")
    ap.add_argument("--samples", type=int, default=4000, help="surface points the fit is made with")
    ap.add_argument("--preview", default=None, help="also render the central eye's view to this .png")
    a = ap.parse_args()
    front = a.side == "front"
    near = a.near if a.near is not None else (45.0 if front else 8.0)
    max_depth = 0.0 if a.all_in_front else a.max_depth
    if a.all_in_front and not front:
        raise SystemExit("--all-in-front: only with --side front")

    preset = calibrations.resolve(a.preset)
    d = Design(center_mm=(0.0, 0.0), eye_distance_mm=a.eye_distance, eyebox_mm=a.eyebox,
               lamp_distance_mm=a.lamp_distance, carrier_u=0.5)
    band = window.Band.of(d, preset)
    d = window.fit_carrier(d, preset, band)
    strict = dataclasses.replace(band, u_lo=a.u_full, ring_margin_mm=1.0)
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.out))[0]
    E = a.eye_distance

    glb = Glb(find_glb(a.glb))
    P, N, UV, F, tex = glb.posed_mesh(a.animation or None, a.time)
    pose = f"{a.animation} at {a.time:g} s" if a.animation else "rest pose"
    print(f"{os.path.basename(glb.path)}: {len(P)} vertices, {len(F)} triangles, {pose}")
    R = orientation(a.yaw, a.pitch, a.roll)
    pl = Placement(surface_samples(P, F, a.samples) @ R.T, near, front)
    everything = P @ R.T
    for _ in range(10):
        s, xc, yb = largest(pl, d, preset, strict, a.clip, max_depth)
        if s <= 0:
            raise SystemExit("the shark does not fit the top fan: try a smaller --near, another --yaw or --roll, or a "
                             "larger --clip")
        bad = out_of_window(d, preset, strict, *pl.design(s, xc, yb, everything), max_depth)
        if not bad.any():
            break
        pl.extra = everything[bad] if pl.extra is None else np.concatenate([pl.extra, everything[bad]])
    else:
        raise SystemExit("the fit does not settle: try more --samples")
    x, y, dd = pl.design(s, xc, yb, everything)
    length = float(np.ptp(P[:, 2])) * s
    print(f"shark: {length:.0f} mm long, {np.ptp(x):.1f} x {np.ptp(y):.1f} mm on the disc, {depth_text(dd)}, "
          f"x {x.min():+.1f}..{x.max():+.1f} mm, y {y.min():+.1f}..{y.max():+.1f} mm ({s:.2f} mm per unit)")
    xs, ys, ds = pl.design(s, xc, yb)
    for ex in EYES:
        seen = window.sees(d, preset, strict, *project(d, xs, ys, ds, ex), ex)
        print(f"  eye {ex:+5.1f} mm: of the surface in front of the disc "
              f"{np.mean(seen[ds < 0]) * 100 if (ds < 0).any() else 100:5.1f} % on the window, of that behind it "
              f"{np.mean(seen[ds >= 0]) * 100 if (ds >= 0).any() else 100:5.1f} %")

    ply = os.path.join(out_dir, stem + "_shark.ply")
    write_ply(ply, P, N, UV, F)
    if tex:
        png = os.path.join(out_dir, stem + "_shark_grey.png")
        write_grey(tex[0], png)
        bsdf = f"""<bsdf type="diffuse">
                <texture type="bitmap" name="reflectance">
                    <string name="filename" value="{os.path.basename(png)}"/>
                </texture>
            </bsdf>"""
    else:
        bsdf = '<bsdf type="diffuse">\n                <rgb name="reflectance" value="0.6, 0.6, 0.6"/>\n            </bsdf>'
    M = np.eye(4)
    M[:3, :3] = R * s * 1e-3
    M[:3, 3] = pl.world(s, xc, yb, E)
    where = ("its head in front of the disc, between it and the eye, coming out of it" if front and dd.max() > 0
             else "in front of the disc, between it and the eye" if front else "behind the disc, in the dark")
    xml = f"""<scene version="3.0.0">
    <!-- Whole-disc window hologram (scripts/build_shark_scene.py; made for scripts/make_window_hologram.py).
         Units: metres, true scale. The eye (this camera) is at the origin and looks along +z; the disc is the window
         at z = {E * 1e-3:.3f}, centred on the axis (recordable ring {preset.inner_mm:.1f}..{preset.outer_mm:.1f} mm).
         World +x is the LEFT of the picture, +y is up.
         A great white shark ({os.path.basename(glb.path)}, {pose}) in the top fan of the window, jaws open
         towards the eye: {where}.
         Only the camera's position and direction are used by the hologram; fov and film are for previews. -->
{camera_and_lights(E)}
    <!-- shark: {length:.0f} mm long, {np.ptp(x):.1f} x {np.ptp(y):.1f} mm on the disc, {depth_text(dd)};
         yaw {a.yaw:g}, pitch {a.pitch:g}, roll {a.roll:g} deg -->
    <shape type="ply">
        <string name="filename" value="{os.path.basename(ply)}"/>
        <bsdf type="twosided">
            {bsdf}
        </bsdf>
        <transform name="to_world">
            <matrix value="{' '.join(f'{v:.9g}' for v in M.ravel())}"/>
        </transform>
    </shape>
</scene>
"""
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(xml)
    print(f"lamp {d.lamp_angle_deg:.1f} deg; window fans for the central eye at r = 40 mm: {window.fan_angles(d, band)}")
    print(f"scene -> {a.out}")
    if a.preview:
        render_preview(a.out, a.preview, d, preset, band, E)


if __name__ == "__main__":
    main()
