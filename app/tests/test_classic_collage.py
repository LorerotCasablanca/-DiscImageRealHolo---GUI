import json
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine" / "classic"))
import cd_worker
from dis_classic import preview
from dis_classic.compose import collage_layers, compose_collage
from dis_classic.raster import RasterImage
from dis_classic.tone import PHOTO
from dis_classic.writer import DvdStreamingOptions


def test_collage_overlap_rotation_and_order(tmp_path):
    base, overlay = (tmp_path / name for name in ("base.png", "overlay.png"))
    Image.new("RGBA", (16, 16), (255, 0, 0, 255)).save(base)
    Image.new("RGBA", (16, 8), (0, 0, 255, 128)).save(overlay)
    bottom = {"width_mm": 20, "x_mm": 0, "y_mm": 36, "rotation_deg": 0}
    top = {**bottom, "width_mm": 12, "rotation_deg": 90}
    rgba = compose_collage([base, overlay], [bottom, top], 50, 100)
    assert tuple(rgba[10, 50]) == (127, 0, 128, 255)
    assert tuple(rgba[14, 54]) == (255, 0, 0, 255)
    assert rgba[50, 50, 3] == 0
    reversed_rgba = compose_collage([overlay, base], [top, bottom], 50, 100)
    np.testing.assert_array_equal(reversed_rgba[10, 50], [255, 0, 0, 255])


def test_missing_layer_is_not_silently_discarded():
    with pytest.raises(ValueError, match="match the input pictures"):
        collage_layers({"layers": [{"width_mm": 20}]}, 2)


def test_oversized_layer_is_cropped_without_rescaling(tmp_path):
    src = tmp_path / "wide.png"
    image = Image.new("RGBA", (160, 80), (255, 0, 0, 255))
    image.paste((0, 0, 255, 255), (80, 0, 160, 80))
    image.save(src)
    requested = {"width_mm": 160, "x_mm": 45, "y_mm": 0, "rotation_deg": 0}
    layers = collage_layers({"layers": [requested]}, 1)
    rgba = compose_collage([src], layers, 50, 100)

    assert rgba.shape == (100, 100, 4)
    assert rgba[50, 5, 3] == 0
    assert tuple(rgba[50, 20]) == (255, 0, 0, 255)
    assert tuple(rgba[50, 99]) == (0, 0, 255, 255)


def test_flipped_layers_are_mirrored_in_the_render(tmp_path):
    src = tmp_path / "two_tone.png"
    image = Image.new("RGBA", (20, 10), (255, 0, 0, 255))
    image.paste((0, 0, 255, 255), (10, 0, 20, 5))          # top-right quarter is blue
    image.save(src)
    layer = {"width_mm": 20, "x_mm": 0, "y_mm": 0, "rotation_deg": 0}

    def render(**flips):
        return compose_collage([src], [{**layer, **flips}], 20, 40)      # 40 px across 40 mm: 1 px per mm; image spans x 10-30, y 15-25

    blue, red = (0, 0, 255, 255), (255, 0, 0, 255)
    top_right, top_left, bottom_right = (17, 25), (17, 15), (22, 25)       # (row, column)
    plain = render()
    assert tuple(plain[top_right]) == blue and tuple(plain[top_left]) == red and tuple(plain[bottom_right]) == red
    horizontal = render(flip_h=True)
    assert tuple(horizontal[top_left]) == blue and tuple(horizontal[top_right]) == red
    vertical = render(flip_v=True)
    assert tuple(vertical[bottom_right]) == blue and tuple(vertical[top_right]) == red
    with pytest.raises(ValueError):
        collage_layers({"layers": [{"width_mm": 20, "flip_h": "yes"}]}, 1)


def test_cd_worker_frees_the_canvas_before_the_cd_generator_runs(tmp_path, monkeypatch):
    Image.new("RGB", (64, 48), "white").save(tmp_path / "pic.png")
    request = tmp_path / "job.json"
    request.write_text(json.dumps({"media": "cd-r", "mode": "classic", "effect": "picture",
                                   "inputs": [str(tmp_path / "pic.png")], "placement": {"fit": "contain"},
                                   "geometry": {"outer_mm": 56.8, "total_sectors": 359849,
                                                "linear_velocity_mm_s": 1200},
                                   "output_dir": str(tmp_path / "out"), "name": "disc"}), encoding="utf-8")
    held = []

    def generator(args, **kwargs):
        held.append(tracemalloc.get_traced_memory()[0])
        with Image.open(Path(args[-1]) / "canvas.png") as canvas:
            assert canvas.size == (1024, 1024)
        Image.new("RGB", (8, 8)).save(Path(args[-1]) / "simulated.png")
    monkeypatch.setattr(cd_worker.subprocess, "run", generator)
    tracemalloc.start()
    try:
        result = cd_worker.run(request, preview=True)
    finally:
        tracemalloc.stop()
    assert Path(result["previews"]["simulated"]).is_file()
    assert held[0] < 1024 * 1024 * 4  # one RGBA preview canvas


def test_classic_preview_strips_preserve_pixels_and_bound_sampling(monkeypatch):
    pixels = np.random.default_rng(2).integers(0, 256, (95, 147, 4), dtype=np.uint8)
    image = RasterImage(pixels)
    options = DvdStreamingOptions(8192, 24, 58, usable_sectors=7008, tone=PHOTO, alpha_threshold=90,
                                  pitch_linear=0.001)

    def render():
        return (preview.render_target(image, options, 113), preview.render_layout(image, options, 113),
                preview.render_simulated(image, options, 113, 9, 51, 6953))

    expected = render()
    sizes = []
    sample = image.sample_disc_rgba

    def record(x, y, radius):
        sizes.append(x.size)
        return sample(x, y, radius)

    monkeypatch.setattr(image, "sample_disc_rgba", record)
    monkeypatch.setattr(preview, "_CHUNK", 2048)
    for actual, reference in zip(render(), expected):
        np.testing.assert_array_equal(actual, reference)
    assert max(sizes) <= 2048
