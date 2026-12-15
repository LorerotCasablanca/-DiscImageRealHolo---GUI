"""Combine the exported hologram diagram with its Classic photo layers (no optical simulation)."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def render(layout, output, raster, inner, outer, box):
    from classic.dis_classic.raster import SampleWorkspace
    from realholo.report import LAYOUT_WIDTH_MM

    x0, x1, y0, y1 = box
    if not (all(math.isfinite(v) for v in box) and x0 < x1 and y0 < y1 and 0 < inner < outer <= 60):
        raise ValueError("Invalid disc geometry or reserved hologram area.")
    with Image.open(layout) as source:
        size = source.height
        if source.width != 2 * size:
            raise ValueError("The original hologram layout must contain the front and top views.")
        disc = source.crop((0, 0, size, size)).convert("RGBA")

    centre, scale = size // 2, size / LAYOUT_WIDTH_MM
    coords = (np.arange(size) - centre) / scale
    x, y = coords[None, :], -coords[:, None]
    r2 = x * x + y * y
    patch = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    rows, cols = np.nonzero((r2 >= inner * inner) & (r2 <= outer * outer) & ~patch)
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    step = 65536
    workspace = SampleWorkspace(step)
    for start in range(0, len(rows), step):
        row, col = rows[start:start+step], cols[start:start+step]
        lum, alpha = raster.sample_disc(coords[col], -coords[row], outer, workspace=workspace)
        rgba[row, col, :3] = lum[:, None]
        rgba[row, col, 3] = alpha
    disc.alpha_composite(Image.fromarray(rgba))
    ImageDraw.Draw(disc).rectangle((centre + x0 * scale, centre - y1 * scale,
                                   centre + x1 * scale, centre - y0 * scale),
                                  outline=(94, 225, 172), width=2)
    disc.convert("RGB").save(output, format="PNG")


def rebuild(sidecar, output):
    from classic.dis_classic.compose import collage_layers, compose_collage
    from classic.dis_classic.raster import RasterImage

    meta = json.loads(sidecar.read_text(encoding="utf-8-sig"))
    photos = meta["parameters"]["classic_mix"]["photos"]
    layers = collage_layers({"layers": photos}, len(photos))
    sources = [sidecar.parent / p["file"] for p in layers]
    for source in sources:
        if not source.is_file():
            raise FileNotFoundError(f"Original photo not found: {source.name}")
    inner, outer = (meta["geometry"][k] for k in ("inner_mm", "outer_mm"))
    layout = sidecar.parent / meta["previews"]["layout"]
    if not layout.is_file():
        raise FileNotFoundError("The original hologram Layout image is missing.")
    raster = RasterImage(compose_collage(sources, layers, outer, 900))
    render(layout, output, raster, inner, outer, meta["reserved_box_mm"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sidecar", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        rebuild(args.sidecar, args.output)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
