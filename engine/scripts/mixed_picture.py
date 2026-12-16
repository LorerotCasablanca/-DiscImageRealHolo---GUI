"""Classic photo background on the hologram spiral, before patch frames, PO steering and hashing."""
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from dvdgrating import BITS_PER_SECTOR, dvd_chain
from dvdgrating.holo.channel import FRAME_BITS

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
from discholo.mixed_geometry import overlaps
from classic.dis_classic.compose import GENERATION_CANVAS_PX, collage_layers, compose_collage
from classic.dis_classic.layout import PAYLOAD_CHANNEL_CENTRES
from classic.dis_classic.raster import RasterImage, SampleWorkspace
from classic.dis_classic.tone import BLACK_SCRAMBLED_BYTE, WHITE_SCRAMBLED_BYTE, PHOTO, ToneMapper, ToneProfile
from classic.dis_classic.writer import ensure_free_space


def reserved_box(eng):
    # Pieces expands each turn by 0.16 mm and snaps each end to a complete sync frame.
    # Include the actual frame envelope too, rather than relying on a nominal target size.
    box = list(map(float, eng.box))
    for i in range(0, len(eng.r), 65536):
        r, th = eng.r[i:i+65536], eng.th[i:i+65536]
        for dt in (0, FRAME_BITS / 2, FRAME_BITS):
            phi = th + dt * eng.t_mm / r
            x, y = r * np.sin(phi), r * np.cos(phi)
            box = [min(box[0], float(x.min())), max(box[1], float(x.max())),
                   min(box[2], float(y.min())), max(box[3], float(y.max()))]
    # Outward rounding also covers sub-frame curvature and the tiny radial advance within a frame.
    return [(math.floor(v * 100) - 1) / 100 if i % 2 == 0 else (math.ceil(v * 100) + 1) / 100
            for i, v in enumerate(box)]


class MixedPicture:
    def __init__(self, spec, eng, usable, *, canvas_px=GENERATION_CANVAS_PX, reserve_patch=True):
        self.layers = spec["photos"]
        paths = [p["file"] for p in self.layers]
        collage_layers({"layers": self.layers}, len(paths))
        self.box = reserved_box(eng) if reserve_patch else None
        self.bounds = []
        for path, p in zip(paths, self.layers):
            with Image.open(path) as im:
                h = p["width_mm"] * im.height / im.width
            if not math.isclose(h, p["height_mm"], abs_tol=0.002) or h > 120.002:
                raise ValueError(f"{path}: image dimensions changed; import it again.")
            if self.box is not None and overlaps(p, self.box) and spec["priority"] is not True:
                raise ValueError(f"{Path(path).name} overlaps the measured hologram area. Move the photo or enable "
                                 "'Give hologram priority'.")
            t = math.radians(p["rotation_deg"])
            w, h = p["width_mm"] / 2, h / 2
            a, b = abs(w * math.cos(t)) + abs(h * math.sin(t)), abs(w * math.sin(t)) + abs(h * math.cos(t))
            self.bounds.append((p["x_mm"] - a, p["x_mm"] + a, p["y_mm"] - b, p["y_mm"] + b))
        self.raster = RasterImage(compose_collage(paths, self.layers, eng.preset.outer_mm, canvas_px))
        profile = ToneProfile(**spec["tone"]) if "tone" in spec else PHOTO
        profile.validate()
        self.tone = ToneMapper(profile)
        self.usable = usable
        self.painted = 0
        self.workspace = SampleWorkspace(32 * 2048)

    def output_sectors(self, eng, patch_total):
        total = (self.usable or eng.preset.total_sectors) // 16 * 16
        if not patch_total <= total <= eng.preset.total_sectors:
            raise ValueError("The hologram does not fit the usable sectors of the selected DVD.")
        return total

    def paint(self, buf, s0, eng):
        spiral = eng.spiral
        sectors = np.arange(s0, s0 + len(buf), dtype=np.int64)
        mid_r, mid_th = spiral.locate((sectors + 0.5) * spiral.sector_mm)
        sx, sy = mid_r * np.sin(mid_th), mid_r * np.cos(mid_th)
        margin = spiral.sector_mm / 2 + 2 * eng.preset.outer_mm / self.raster.width
        candidate = np.zeros(len(buf), dtype=bool)
        for x0, x1, y0, y1 in self.bounds:
            candidate |= (sx >= x0-margin) & (sx <= x1+margin) & (sy >= y0-margin) & (sy <= y1+margin)
        active = sectors[candidate]
        offsets = PAYLOAD_CHANNEL_CENTRES[:2048]
        for start in range(0, len(active), 32):
            lba = active[start:start+32]
            bits = lba[:, None] * BITS_PER_SECTOR + offsets
            r, phi = spiral.locate(bits.ravel() * eng.t_mm)
            x, y = r * np.sin(phi), r * np.cos(phi)
            lum, alpha = self.raster.sample_disc(x, y, eng.preset.outer_mm, workspace=self.workspace)
            mask = alpha > 0
            if self.box is not None:
                x0, x1, y0, y1 = self.box
                mask &= ~((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
            row, col = np.nonzero(mask.reshape(-1, 2048))
            selected = lba[row]
            white = self.tone.white_for_writer(lum[mask], selected * 2048 + col)
            q = np.where(white, WHITE_SCRAMBLED_BYTE, BLACK_SCRAMBLED_BYTE).astype(np.uint8)
            buf[selected - s0, col] = q ^ dvd_chain.SCRAMBLER_MASKS[((selected + eng.preset.psn_offset) >> 4) & 15, col]
            self.painted += len(q)
