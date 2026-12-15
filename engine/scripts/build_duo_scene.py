"""Build the Mitsuba scene for a whole-disc window hologram of two rigged .fbx models: a great white shark with its jaws
wide open alone in the top fan, upright, its mouth towards the viewer in three-quarter view, and a whole chicken
standing alone in the bottom fan, each as large as it fits there.

    python scripts/build_duo_scene.py --shark "...\\jaws-stylized-3d-model" --chicken "...\\chicken-stylized-3d-model" --out out\\duo_front\\duo_front.xml

The .fbx files are posed and read by Blender in the background (scripts/blender_pose.py; --blender, else the
BLENDER variable, else blender on the PATH, else the latest one under Program Files\\Blender Foundation). The shark
takes frame 41 of SharkALL_BiteLeft, where its jaws are widest (84 degrees, 24 at rest), on its head and jaw bones
only (_02, _03): the body stays straight. The chicken stands in its bind pose, head up.

Brighter, as the original: each material is written as a .ply next to the scene, its texture as grey (its luminance,
as scripts/build_shark_scene.py: the hologram shows one colour) raised to the power --gamma in linear light. Black
and white stay where they are, everything in between goes up, and the order of the tones is kept: the shark's grey
back stays darker than its white belly, its eye and throat stay black, the chicken's tail stays darker than its body.
The ambient light goes up from 0.12 to --ambient, the key light down from 2.5 to --key: the faces turned away from it
are less dark. The hologram's dim parts are the first to be lost. The chicken's opacity map (its feathers' outlines)
goes in as a mask, and the fit only counts what it leaves visible.

Placement as in scripts/build_shark_scene.py (the frame of scripts/build_window_scene.py): --side front (the default),
each model's point nearest to the viewer --near-shark / --near-chicken mm in front of the disc and the rest crossing
it, at most --max-depth behind it; --side behind, all of it behind the disc from --near-shark / --near-chicken mm.
Each is as large as it can be with all of it that is in front of the disc on the window for both eyes (+-32.5 mm) and
the central one, where |u| is above --u-full, and no more than --clip-shark / --clip-chicken of what is behind the
disc hidden by the hub or the window's edge (the chicken: nothing, it is whole).
"""
import argparse
import dataclasses
import glob
import os
import re
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from realholo import calibrations, window                            # noqa: E402
from realholo.config import Design                                   # noqa: E402
from build_shark_scene import Placement, largest, orientation, out_of_window, project, write_ply   # noqa: E402
from build_window_scene import EYES, add_side_option, camera_and_lights, depth_text, render_preview  # noqa: E402

SHARK_ACTION, SHARK_FRAME, SHARK_BONES = "SharkALL_BiteLeft", 41.0, ("_02", "_03")
TOP = np.arange(-10.0, 50.0, 1.0)              # mm: heights tried for the bottom of the shark's bounding box
BOTTOM = np.arange(-62.0, -10.0, 1.0)          # and for the chicken's (its feet), below the hub
CENTRES = np.arange(-40.0, 40.5, 1.0)


def find_fbx(path, flag):
    if os.path.isfile(path):
        return path
    found = sorted(os.path.join(r, f) for r, _, fs in os.walk(path) for f in fs if f.lower().endswith(".fbx"))
    if not found:
        raise SystemExit(f"{flag}: no .fbx in {path}")
    return found[0]


def find_blender(given):
    for path in (given, os.environ.get("BLENDER"), shutil.which("blender")):
        if path and os.path.isfile(path):
            return path
    pattern = os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "Blender Foundation", "Blender*",
                           "blender.exe")
    found = sorted(glob.glob(pattern),
                   key=lambda p: [int(v) for v in re.findall(r"\d+", os.path.basename(os.path.dirname(p)))])
    if not found:
        raise SystemExit("Blender not found: give --blender, or set BLENDER, to blender.exe")
    return found[-1]


def pose(blender, fbx, npz, action=None, frame=None, bones=None):
    """The posed mesh of an .fbx (scripts/blender_pose.py, in Blender)."""
    if os.path.exists(npz):
        os.remove(npz)
    cmd = [blender, "-b", "--factory-startup", "--python", os.path.join(ROOT, "scripts", "blender_pose.py"), "--",
           "--fbx", fbx, "--out", npz]
    if action:
        cmd += ["--action", action, "--frame", f"{frame:g}"]
    if bones:
        cmd += ["--bones", *bones]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode or not os.path.isfile(npz):
        raise SystemExit(f"Blender could not pose {fbx}:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    lines = r.stdout.splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith(os.path.basename(fbx) + ":"))
    print("\n".join(lines[first:]))
    return dict(np.load(npz))


def to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(y):
    return np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(y, 1 / 2.4) - 0.055)


def load_image(path, size):
    from PIL import Image
    im = Image.open(path)
    if max(im.size) > size:
        im = im.resize((size, size * im.height // im.width) if im.width >= im.height
                       else (size * im.width // im.height, size), Image.LANCZOS)
    return im


def write_bright(src, dst, gamma, size=2048):
    """The texture's luminance (linear, sRGB primaries) raised to gamma, as an sRGB grey .png, at most size x size."""
    from PIL import Image
    c = np.asarray(load_image(src, size).convert("RGB"), dtype=np.float64) / 255.0
    y = np.clip(to_linear(c) @ np.array([0.2126, 0.7152, 0.0722]), 0.0, 1.0) ** gamma
    Image.fromarray(np.round(np.clip(to_srgb(y), 0, 1) * 255).astype(np.uint8), "L").save(dst)
    return y


def write_mask(src, dst, size=2048):
    """An opacity map as a grey .png (read raw: white opaque)."""
    load_image(src, size).convert("L").save(dst)


class Model:
    """A posed model (scripts/blender_pose.py): its triangles' corners in its own frame (+y up, head along +z, +x its
    left), scaled to a largest extent of 1 about the centre of its bounding box; each triangle's material, and each
    material's (name, diffuse image, opacity image)."""

    def __init__(self, name, data):
        P = data["positions"]
        self.name, self.pose = name, str(data["pose"])
        self.centre, self.unit = 0.5 * (P.min(0) + P.max(0)), float(np.ptp(P, axis=0).max())
        self.P = (P - self.centre) / self.unit
        self.N, self.UV, self.M = data["normals"], data["uv"], data["material"]
        self.materials = [tuple(str(v) for v in m) for m in data["materials"]]
        self.masks = {}
        from PIL import Image
        for k, (_, _, opacity) in enumerate(self.materials):
            if opacity:
                self.masks[k] = np.asarray(Image.open(opacity).convert("L"), dtype=np.float64) / 255.0

    def opaque(self, uv, material):
        """bool: the material's opacity at texture coordinates (v from the top) is at least a half."""
        out = np.ones(len(uv), bool)
        for k, m in self.masks.items():
            sel = material == k
            h, w = m.shape
            i = np.clip((np.mod(uv[sel, 1], 1.0) * h).astype(int), 0, h - 1)
            j = np.clip((np.mod(uv[sel, 0], 1.0) * w).astype(int), 0, w - 1)
            out[sel] = m[i, j] >= 0.5
        return out

    def visible(self):
        """Corners of the triangles with a corner or the centre opaque."""
        T = self.M
        uv = self.UV.reshape(-1, 3, 2)
        keep = self.opaque(uv.mean(1), T)
        for c in range(3):
            keep |= self.opaque(uv[:, c], T)
        return self.P.reshape(-1, 3, 3)[keep].reshape(-1, 3)

    def samples(self, n, seed=0):
        """n points spread evenly over the visible surface, and its extreme corners along 26 directions."""
        rng = np.random.default_rng(seed)
        A, B, C = (self.P[c::3] for c in range(3))
        area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
        pts = []
        while sum(len(p) for p in pts) < n:
            k = rng.choice(len(A), n, p=area / area.sum())
            r1, r2 = rng.random(n), rng.random(n)
            s = np.sqrt(r1)
            a, b, c = 1 - s, s * (1 - r2), s * r2
            uv = (a[:, None] * self.UV[3 * k] + b[:, None] * self.UV[3 * k + 1] + c[:, None] * self.UV[3 * k + 2])
            p = a[:, None] * A[k] + b[:, None] * B[k] + c[:, None] * C[k]
            pts.append(p[self.opaque(uv, self.M[k])])
        V = self.visible()
        dirs = np.array([[i, j, l] for i in (-1, 0, 1) for j in (-1, 0, 1) for l in (-1, 0, 1) if (i, j, l) != (0, 0, 0)])
        return np.concatenate([np.concatenate(pts)[:n], V[np.unique(np.argmax(V @ dirs.T, axis=0))]])


def fit(model, R, near, front, d, preset, band, clip, max_depth, bottoms, samples):
    """(placement, size in mm per unit, xc, yb, its visible corners in world axes): the largest the model fits its fan."""
    pl = Placement(model.samples(samples) @ R.T, near, front)
    everything = model.visible() @ R.T
    for _ in range(10):
        s, xc, yb = largest(pl, d, preset, band, clip, max_depth, sizes=(5.0, 200.0), bottoms=bottoms, centres=CENTRES)
        if s <= 0:
            raise SystemExit(f"{model.name}: it does not fit its fan: try a smaller --near, another --yaw, or a larger "
                             f"--clip")
        bad = out_of_window(d, preset, band, *pl.design(s, xc, yb, everything), max_depth)
        if not bad.any():
            return pl, s, xc, yb, everything
        pl.extra = everything[bad] if pl.extra is None else np.concatenate([pl.extra, everything[bad]])
    raise SystemExit(f"{model.name}: the fit does not settle: try more --samples")


def report(model, pl, s, xc, yb, everything, d, preset, band):
    x, y, dd = pl.design(s, xc, yb, everything)
    print(f"{model.name}: {np.ptp(x):.1f} x {np.ptp(y):.1f} mm on the disc, {depth_text(dd)}, x {x.min():+.1f}.."
          f"{x.max():+.1f} mm, y {y.min():+.1f}..{y.max():+.1f} mm, largest extent {s:.1f} mm")
    xs, ys, ds = pl.design(s, xc, yb)
    for ex in EYES:
        seen = window.sees(d, preset, band, *project(d, xs, ys, ds, ex), ex)
        print(f"  eye {ex:+5.1f} mm: of the surface in front of the disc "
              f"{np.mean(seen[ds < 0]) * 100 if (ds < 0).any() else 100:5.1f} % on the window, of that behind it "
              f"{np.mean(seen[ds >= 0]) * 100 if (ds >= 0).any() else 100:5.1f} %")
    return x, y, dd


def shapes(model, R, s, origin, out_dir, stem, tag, gamma):
    """The model's materials as Mitsuba shapes: a .ply each, its texture brightened, its opacity as a mask."""
    M = np.eye(4)
    M[:3, :3] = R * s * 1e-3
    M[:3, 3] = origin
    matrix = " ".join(f"{v:.9g}" for v in M.ravel())
    out = []
    for k, (name, diffuse, opacity) in enumerate(model.materials):
        sel = np.flatnonzero(model.M == k)
        if not sel.size:
            continue
        idx = (sel[:, None] * 3 + np.arange(3)).ravel()
        base = f"{stem}_{tag}_{re.sub(r'[^A-Za-z0-9]+', '_', name)}"
        write_ply(os.path.join(out_dir, base + ".ply"), model.P[idx], model.N[idx], model.UV[idx],
                  np.arange(idx.size).reshape(-1, 3))
        if diffuse:
            y = write_bright(diffuse, os.path.join(out_dir, base + ".png"), gamma)
            print(f"  {name}: {os.path.basename(diffuse)} -> {base}.png, reflectance (linear) median "
                  f"{np.median(y ** (1 / gamma)):.2f} -> {np.median(y):.2f}")
            refl = (f'<texture type="bitmap" name="reflectance">\n'
                    f'                    <string name="filename" value="{base}.png"/>\n                </texture>')
        else:
            refl = '<rgb name="reflectance" value="0.8, 0.8, 0.8"/>'
        bsdf = (f'<bsdf type="twosided">\n            <bsdf type="diffuse">\n                {refl}\n'
                f'            </bsdf>\n        </bsdf>')
        if opacity:
            write_mask(opacity, os.path.join(out_dir, base + "_opacity.png"))
            bsdf = (f'<bsdf type="mask">\n        <texture type="bitmap" name="opacity">\n'
                    f'            <string name="filename" value="{base}_opacity.png"/>\n'
                    f'            <boolean name="raw" value="true"/>\n        </texture>\n        {bsdf}\n'
                    f'        </bsdf>')
        out.append(f"""    <shape type="ply">
        <string name="filename" value="{base}.ply"/>
        {bsdf}
        <transform name="to_world">
            <matrix value="{matrix}"/>
        </transform>
    </shape>
""")
    return "".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shark", default=None, help="the shark's .fbx (Jaws_1_0.fbx), or a folder holding it (required)")
    ap.add_argument("--chicken", default=None,
                    help="the chicken's .fbx (Chicken_1_0.fbx), or a folder holding it (required)")
    ap.add_argument("--out", required=True, help="the scene .xml to write; meshes and textures go next to it")
    ap.add_argument("--blender", default=None, help="blender.exe")
    ap.add_argument("--preset", default="verbatim-dvd-r-azo-43533")
    ap.add_argument("--eye-distance", type=float, default=400.0)
    ap.add_argument("--eyebox", type=float, default=100.0)
    ap.add_argument("--lamp-distance", type=float, default=800.0)
    ap.add_argument("--u-full", type=float, default=0.25,
                    help="the models stay where the three eyes have |u| above this (0.25: at least 63 %% of full brightness)")
    add_side_option(ap, "front", "front: the models come out of the disc towards the viewer; behind: all behind it")
    ap.add_argument("--yaw-shark", type=float, default=45.0,
                    help="degrees: the shark's head turned from the viewer towards the right of the picture (45: three-quarter)")
    ap.add_argument("--pitch-shark", type=float, default=0.0, help="degrees: the shark's head up")
    ap.add_argument("--yaw-chicken", type=float, default=-60.0,
                    help="degrees: the chicken's head turned from the viewer towards the right of the picture (-60: "
                         "three-quarter, looking left)")
    ap.add_argument("--near-shark", type=float, default=None,
                    help="mm from the disc of the shark's point nearest to the viewer: in front of it (default 45) or, "
                         "with --side behind, behind it (8)")
    ap.add_argument("--near-chicken", type=float, default=None,
                    help="the same for the chicken (default 6 in front, crossing the disc; with --side behind 8 behind)")
    ap.add_argument("--max-depth", type=float, default=60.0, help="mm: no point deeper behind the disc")
    ap.add_argument("--clip-shark", type=float, default=0.15,
                    help="share of the shark behind the disc that may hide behind the hub or the window's edge")
    ap.add_argument("--clip-chicken", type=float, default=0.0, help="the same for the chicken (0: all of it seen)")
    for old, new, kind in (("--squalo", "shark", str), ("--gallina", "chicken", str), ("--yaw-squalo", "yaw_shark", float),
                           ("--pitch-squalo", "pitch_shark", float), ("--yaw-gallina", "yaw_chicken", float),
                           ("--near-squalo", "near_shark", float), ("--near-gallina", "near_chicken", float),
                           ("--clip-squalo", "clip_shark", float), ("--clip-gallina", "clip_chicken", float)):
        ap.add_argument(old, dest=new, type=kind, default=argparse.SUPPRESS, help=argparse.SUPPRESS)   # earlier names
    ap.add_argument("--gamma", type=float, default=0.5,
                    help="the textures' luminance (linear) is raised to this: below 1 brighter, 1 as they are")
    ap.add_argument("--ambient", type=float, default=0.3, help="ambient radiance (0.12 in the other scenes)")
    ap.add_argument("--key", type=float, default=2.2, help="the key light's irradiance (2.5 in the other scenes)")
    ap.add_argument("--samples", type=int, default=4000, help="surface points each fit is made with")
    ap.add_argument("--preview", default=None, help="also render the central eye's view to this .png")
    a = ap.parse_args()
    missing = [flag for flag, value in (("--shark", a.shark), ("--chicken", a.chicken)) if value is None]
    if missing:
        ap.error("the following arguments are required: " + ", ".join(missing))
    front = a.side == "front"
    near_s = a.near_shark if a.near_shark is not None else (45.0 if front else 8.0)
    near_g = a.near_chicken if a.near_chicken is not None else (6.0 if front else 8.0)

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

    blender = find_blender(a.blender)
    shark_fbx, chicken_fbx = find_fbx(a.shark, "--shark"), find_fbx(a.chicken, "--chicken")
    shark = Model("shark", pose(blender, shark_fbx, os.path.join(out_dir, stem + "_shark.npz"),
                                SHARK_ACTION, SHARK_FRAME, SHARK_BONES))
    chicken = Model("chicken", pose(blender, chicken_fbx, os.path.join(out_dir, stem + "_chicken.npz")))

    xml, boxes = [], []
    for model, R, near, clip, bottoms, tag in (
            (shark, orientation(a.yaw_shark, a.pitch_shark, 0.0), near_s, a.clip_shark, TOP, "shark"),
            (chicken, orientation(a.yaw_chicken, 0.0, 0.0), near_g, a.clip_chicken, BOTTOM, "chicken")):
        pl, s, xc, yb, everything = fit(model, R, near, front, d, preset, strict, clip, a.max_depth, bottoms, a.samples)
        x, y, dd = report(model, pl, s, xc, yb, everything, d, preset, strict)
        boxes.append(np.array([[x.min(), y.min(), dd.min()], [x.max(), y.max(), dd.max()]]))
        xml.append(f"    <!-- {model.name} ({model.pose}): {np.ptp(x):.1f} x {np.ptp(y):.1f} mm on the disc, "
                   f"{depth_text(dd)} -->\n")
        xml.append(shapes(model, R, s, pl.world(s, xc, yb, E), out_dir, stem, tag, a.gamma))
    if np.all(boxes[0][0] < boxes[1][1]) and np.all(boxes[1][0] < boxes[0][1]):
        print("warning: the shark's and the chicken's bounding boxes overlap: check the preview")

    where = ("coming out of the disc towards the eye, crossing it" if front else "behind the disc, in the dark")
    head = f"""<scene version="3.0.0">
    <!-- Whole-disc window hologram (scripts/build_duo_scene.py; made for scripts/make_window_hologram.py).
         Units: metres, true scale. The eye (this camera) is at the origin and looks along +z; the disc is the window
         at z = {E * 1e-3:.3f}, centred on the axis (recordable ring {preset.inner_mm:.1f}..{preset.outer_mm:.1f} mm).
         World +x is the LEFT of the picture, +y is up.
         Top fan: a shark ({os.path.basename(shark_fbx)}), upright, jaws wide open, its mouth towards the eye in
         three-quarter view (yaw {a.yaw_shark:g}, pitch {a.pitch_shark:g}). Bottom fan: a whole chicken
         ({os.path.basename(chicken_fbx)}) standing (yaw {a.yaw_chicken:g}). Both {where}.
         Textures: grey luminance raised to {a.gamma:g} in linear light (brighter); ambient {a.ambient:g}, key {a.key:g}.
         Only the camera's position and direction are used by the hologram; fov and film are for previews. -->
{camera_and_lights(E, a.ambient, a.key)}
"""
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(head + "".join(xml) + "</scene>\n")
    print(f"lamp {d.lamp_angle_deg:.1f} deg; window fans for the central eye at r = 40 mm: {window.fan_angles(d, band)}")
    print(f"scene -> {a.out}")
    if a.preview:
        render_preview(a.out, a.preview, d, preset, band, E)


if __name__ == "__main__":
    main()
