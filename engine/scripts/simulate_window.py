"""What the eyes will see through a whole-disc window hologram: the written image pushed through the DVD chain (ID,
EDC, scrambler, PI/PO, EFMPlus, a random sign per sync frame), then an eye with a two-dimensional pupil
(realholo.eye2d: right also where the tracks are tilted).

    python scripts/simulate_window.py --iso out/window/<name>.iso                       # the whole disc, three eyes
    python scripts/simulate_window.py --iso ... --box -14 -6 40 46 --eyes 0 --px 0.03   # x0 x1 y0 y1 on the disc, mm

The picture is made tile by tile (--tile, 4 mm): for a tile, the sync frames in it and within 0.5 mm of it take part
(scene, dark filler and parity alike), the eye is focused at the depth of the scene seen there, and the cost grows
with the square of the tile's area. The whole disc takes about 20 minutes per eye. Tiles outside the recordable
ring are left black. Writes next to the image sim_<name>.png (for every eye: simulated | target), sim_<name>.json
and, for the whole disc, sim_views.png (the simulated views side by side, as target_views.png) and the section
"Simulation" of VIEWING_KEY.md.
"""
import argparse
import json
import os
import sys
import time
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dvdgrating.geometry import Spiral, preset_from_meta               # noqa: E402
from dvdgrating.holo.channel import FRAME_BITS                         # noqa: E402
from realholo import radial, window                                    # noqa: E402
from realholo.chain import IsoReader, levels_of_frames                 # noqa: E402
from realholo.config import Design                                     # noqa: E402
from realholo.eye2d import Eye2D, pupil_grid                           # noqa: E402
from realholo.media import medium_of                                   # noqa: E402
from realholo.simulate import _blur, ideal, montage, to_png            # noqa: E402

MARGIN_MM = 0.5                   # frames this far outside a tile still send light into it (blur, defocus)
TABLE = 32                        # eye2d's samples per frame across the pupil (48: 0.7 % off the plain sum; 32: 1.6 %)


class ViewedSpiral(Spiral):
    """Physical frame addresses unchanged, viewed with one sector brought to twelve."""

    def __init__(self, preset, degrees):
        super().__init__(preset)
        self.angle = np.radians(degrees)

    def locate(self, arc_mm):
        r, theta = super().locate(arc_mm)
        return r, theta - self.angle


class FrameIndex:
    """The disc's sync frames sorted by the cell (of side `cell`, mm) their middle lies in, for many small boxes."""

    def __init__(self, spiral, preset, box, cell, chunk=4_000_000):
        self.spiral, self.t_mm, self.cell = spiral, preset.channel_bit_nm * 1e-6, cell
        self.x0, self.y0 = box[0] - 2 * cell, box[2] - 2 * cell
        self.nx = int(np.ceil((box[1] - self.x0) / cell)) + 2
        self.ny = int(np.ceil((box[3] - self.y0) / cell)) + 2
        n = preset.total_sectors * 26
        key = np.empty(n, dtype=np.int32)
        for a in range(0, n, chunk):
            X, Y = self.middle(np.arange(a, min(n, a + chunk), dtype=np.int64))
            ix, iy = np.floor((X - self.x0) / cell).astype(np.int64), np.floor((Y - self.y0) / cell).astype(np.int64)
            ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
            key[a:a + X.size] = np.where(ok, iy * self.nx + ix, self.nx * self.ny)
        self.order = np.argsort(key, kind="stable").astype(np.int32)
        self.start = np.searchsorted(key[self.order], np.arange(self.nx * self.ny + 1))

    def middle(self, f):
        r, th = self.spiral.locate((np.asarray(f, dtype=np.float64) + 0.5) * FRAME_BITS * self.t_mm)
        return r * np.sin(th), r * np.cos(th)

    def query(self, box, margin=MARGIN_MM):
        """Frames (increasing) whose middle lies in the box grown by margin."""
        x0, x1, y0, y1 = box[0] - margin, box[1] + margin, box[2] - margin, box[3] + margin
        i0, i1 = (int(np.clip(np.floor((v - self.x0) / self.cell), 0, self.nx - 1)) for v in (x0, x1))
        j0, j1 = (int(np.clip(np.floor((v - self.y0) / self.cell), 0, self.ny - 1)) for v in (y0, y1))
        parts = [self.order[self.start[j * self.nx + i0]:self.start[j * self.nx + i1 + 1]] for j in range(j0, j1 + 1)]
        f = np.sort(np.concatenate(parts)).astype(np.int64)
        X, Y = self.middle(f)
        return f[(X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)]


def frames_in_box(spiral, preset, box, margin=MARGIN_MM, chunk=4_000_000):
    """Sync frames whose middle lies in the canvas box (x0, x1, y0, y1) grown by margin."""
    x0, x1, y0, y1 = box[0] - margin, box[1] + margin, box[2] - margin, box[3] + margin
    t_mm = preset.channel_bit_nm * 1e-6
    r_lo = float(np.hypot(max(x0, -x1, 0.0), max(y0, -y1, 0.0)))
    r_hi = float(np.hypot(max(abs(x0), abs(x1)), max(abs(y0), abs(y1))))
    if r_lo > preset.outer_mm or r_hi < preset.inner_mm:
        return np.zeros(0, dtype=np.int64)
    lim = spiral.arc_at_radius(np.clip([r_lo - 0.3, r_hi + 0.3], preset.inner_mm, preset.outer_mm)) / (FRAME_BITS * t_mm)
    last = min(int(lim[1]) + 1, preset.total_sectors * 26)
    out = [np.zeros(0, dtype=np.int64)]
    for a in range(int(lim[0]), last, chunk):
        f = np.arange(a, min(last, a + chunk), dtype=np.int64)
        r, th = spiral.locate((f + 0.5) * FRAME_BITS * t_mm)
        X, Y = r * np.sin(th), r * np.cos(th)
        out.append(f[(X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)])
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iso", required=True)
    ap.add_argument("--target", help="for a radial disc: bring this target to twelve before observing it (Dragon, "
                                     "Icosahedron, Shark, Tesseract or Bunny; the earlier Italian names work too)")
    ap.add_argument("--box", type=float, nargs=4, default=None, metavar=("X0", "X1", "Y0", "Y1"),
                    help="the piece of the disc to look at, mm from the hub (x right, y up); default: the whole disc")
    ap.add_argument("--eyes", default="-32.5,0,32.5", help="eye positions, mm sideways")
    ap.add_argument("--px", type=float, default=0.0, help="image pixel on the disc, mm (0: 0.06 for the whole disc, else 0.03)")
    ap.add_argument("--tile", type=float, default=4.0, help="side of the tiles, mm")
    ap.add_argument("--name", default=None, help="output name (default: whole, or from the box)")
    a = ap.parse_args()
    t0 = time.time()
    base = os.path.dirname(os.path.abspath(a.iso))
    with open(a.iso + ".json", encoding="utf-8") as fh:
        meta = json.load(fh)
    d = Design.from_json(meta["design"])
    preset = preset_from_meta(meta)
    band = window.Band(**meta["window"]["band"])
    medium = medium_of(meta)
    cloud = dict(np.load(os.path.join(base, meta.get("cloud", "cloud.npz"))))
    spiral = Spiral(preset)
    if meta.get("target_kind") == "radial":
        sectors = meta["sectors_clockwise"]
        names = [radial.canonical(s["target"]) for s in sectors]
        if not a.target or radial.canonical(a.target) not in names:
            ap.error("radial disc: choose --target among " + ", ".join(names))
        idx = names.index(radial.canonical(a.target))
        cloud = radial.local_cloud(cloud, idx)
        spiral = ViewedSpiral(preset, sectors[idx]["degrees"])
    elif a.target:
        ap.error("--target needs a radial disc")
    eta = window.support(d, preset, band, cloud["x"], cloud["d"], cloud["ycr"], cloud["eyes"])
    view = types.SimpleNamespace(design=d, cloud={**cloud, "L": np.asarray(cloud["L"]) * eta})
    t_mm = preset.channel_bit_nm * 1e-6
    whole = a.box is None
    R = 60.0
    x0, x1, y0, y1 = (-R, R, -R, R) if whole else a.box
    px = a.px or (0.06 if whole else 0.03)
    nx, ny = int(round((x1 - x0) / px)), int(round((y1 - y0) / px))
    xa = x0 + (np.arange(nx) + 0.5) * px
    ya = y1 - (np.arange(ny) + 0.5) * px                                # row 0 at the top
    tx = np.linspace(x0, x1, max(1, int(np.ceil((x1 - x0) / a.tile))) + 1)
    ty = np.linspace(y0, y1, max(1, int(np.ceil((y1 - y0) / a.tile))) + 1)
    reader = IsoReader(a.iso, preset.psn_offset, sector_info=medium.sector_information)
    name = a.name or ("whole" if whole else f"x{x0:+.0f}{x1:+.0f}_y{y0:+.0f}{y1:+.0f}")
    if a.target:
        name = f"{a.target.lower()}_{name}"
    D = d.eye_distance_mm
    eyes = [float(v) for v in a.eyes.split(",")]
    out = {"iso": os.path.basename(a.iso), "box_mm": [x0, x1, y0, y1], "pixel_mm": px, "tile_mm": a.tile, "eyes": {}}
    print(f"image {nx} x {ny}, {(tx.size - 1) * (ty.size - 1)} tiles, eyes {eyes}")
    index = FrameIndex(spiral, preset, (x0, x1, y0, y1), a.tile) if (tx.size - 1) * (ty.size - 1) > 8 else None
    t1 = time.time()
    projected = [ex + (cloud["x"] - ex) * D / (D + cloud["d"]) for ex in eyes]
    default_focus = float(np.median(cloud["d"]))
    simulated = [np.zeros((ny, nx)) for ex in eyes]
    frames = tiles = 0
    nxt = 0.1
    for j in range(ty.size - 1):
        rows = np.flatnonzero((ya >= ty[j]) & (ya < ty[j + 1]))
        in_row = (cloud["ycr"] >= ty[j]) & (cloud["ycr"] <= ty[j + 1])
        for i in range(tx.size - 1):
            box = (tx[i], tx[i + 1], ty[j], ty[j + 1])
            cols = np.flatnonzero((xa >= box[0]) & (xa < box[1]))
            f = index.query(box) if index else frames_in_box(spiral, preset, box)
            if f.size == 0 or cols.size == 0 or rows.size == 0:
                continue
            r, th = spiral.locate(f.astype(np.float64) * FRAME_BITS * t_mm)
            eye = Eye2D(d, r, th, t_mm, table=TABLE)
            w, h = box[1] - box[0], box[3] - box[2]
            gx, gy, _ = pupil_grid(d, (w + 2 * MARGIN_MM, h + 2 * MARGIN_MM), (w, h))
            fields = eye.pupil_fields(lambda p, q: levels_of_frames(reader, f[p:q]), eyes, gx, gy)
            for ex, X, U, img in zip(eyes, projected, fields, simulated):
                here = in_row & (X >= box[0]) & (X <= box[1])
                focus = float(np.median(cloud["d"][here])) if here.any() else default_focus
                img[np.ix_(rows, cols)] = eye.retina(U, gx, gy, ex, focus, xa[cols], ya[rows])
            frames += int(f.size)
            tiles += 1
        done = (j + 1) / (ty.size - 1)
        if done >= nxt:
            el = time.time() - t1
            print(f"  all eyes: {100 * done:.0f} %, {el:.0f} s (about {el / done - el:.0f} s to go)")
            nxt = np.floor(done * 10 + 1) / 10
    render_seconds = round(time.time() - t1, 1)
    images = {}
    for ex, img in zip(eyes, simulated):
        ref = ideal(view, ex, ((xa[0], xa[-1]), (ya[-1], ya[0])), nx, ny, blur_px=max(1.0, 0.09 / px))
        m = {}
        if ref.max() > 0:
            # at about the eye's resolution (0.1 mm): the speckle's grain is finer than that
            s = 0.1 / px
            sm, rf = _blur(img, s, s), _blur(ref, s, s)
            on, off = rf > 0.25 * rf.max(), rf < 0.02 * rf.max()
            m = {"correlation": round(float(np.corrcoef(sm.ravel(), rf.ravel())[0, 1]), 3),
                 "scene_to_dark": round(float(sm[on].mean() / max(sm[off & (sm > 0)].mean(), 1e-30)), 1) if (off & (sm > 0)).any() else None,
                 "grain_on_the_scene": round(float(sm[on].std() / sm[on].mean()), 3)}
        out["eyes"][f"{ex:+.1f}"] = {"tiles": tiles, "frames": frames, "seconds": render_seconds, **m}
        print(f"  eye {ex:+.1f} mm: {tiles} tiles, {frames} sync frames, correlation with the target "
              f"{m.get('correlation', float('nan'))}, {time.time() - t1:.0f} s")
        images[ex] = (img, ref)
    scale = max(float(np.percentile(v[0][v[0] > 0], 99.5)) if (v[0] > 0).any() else 1.0 for v in images.values())
    panels, sims = [], []
    for ex, (img, ref) in images.items():
        ps, pr = os.path.join(base, f"_s{ex:+.0f}.png"), os.path.join(base, f"_r{ex:+.0f}.png")
        to_png(img, ps, gamma=0.55, scale=scale, label=f"simulated from the image, eye {ex:+.1f} mm")
        to_png(ref, pr, gamma=0.6, label="target")
        panels += [ps, pr]
        sims.append(ps)
    montage(panels, os.path.join(base, f"sim_{name}.png"), 2)
    if whole:
        montage(sims, os.path.join(base, f"sim_{a.target.lower()}_views.png" if a.target else "sim_views.png"), len(sims))
    for p in panels:
        os.remove(p)
    out["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(base, f"sim_{name}.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    key = os.path.join(base, "VIEWING_KEY.md")
    if whole and not a.target and os.path.exists(key):
        from realholo.report import add_window_simulation
        add_window_simulation(key, out)
    print(f"-> {os.path.join(base, f'sim_{name}.png')} ({out['seconds']} s)")


if __name__ == "__main__":
    main()
