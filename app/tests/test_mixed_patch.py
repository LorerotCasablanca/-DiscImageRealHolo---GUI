import json
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

ENGINE = Path(__file__).resolve().parents[2] / "engine"
sys.path[:0] = [str(ENGINE), str(ENGINE / "scripts")]
from dvdgrating import dvd_chain
from dvdgrating.geometry import DiscPreset, Spiral
from classic.dis_classic.layout import PAYLOAD_CHANNEL_CENTRES
from mixed_picture import MixedPicture
from mixed_disc import MixedDisc, check_boxes
from mixed_preview import rebuild
from discholo.mixed_geometry import overlaps


def test_rotated_photo_does_not_reserve_its_whole_bounding_box():
    p = dict(x_mm=0, y_mm=0, width_mm=12, height_mm=2, rotation_deg=45)
    assert not overlaps(p, (2, 4, 2, 4))
    assert overlaps(p, (2, 4, -4, -2))


def test_mixed_writer_preserves_reserved_bytes_and_uses_hologram_orientation(tmp_path):
    p = DiscPreset("tiny", 24, 58, 512)
    sp = Spiral(p)
    eng = SimpleNamespace(spiral=sp, preset=p, t_mm=p.channel_bit_nm*1e-6,
                          box=(-1, 1, 24, 26), r=np.array([24.5]), th=np.array([0.]))
    path = tmp_path / "photo.png"
    Image.new("RGB", (20, 20), "white").save(path)
    spec = {"photos": [dict(file=str(path), width_mm=18, height_mm=18, rotation_deg=0, x_mm=0, y_mm=25)],
            "priority": False}
    with pytest.raises(ValueError, match="overlaps the measured hologram area"):
        MixedPicture(spec, eng, None, canvas_px=512)
    spec["priority"] = True
    picture = MixedPicture(spec, eng, None, canvas_px=512)
    sentinel = np.full((2, 2048), 0x37, dtype=np.uint8)
    picture.paint(sentinel, 0, eng)
    bit = np.arange(2)[:, None]*38688 + PAYLOAD_CHANNEL_CENTRES[:2048]
    r, a = sp.locate(bit.ravel()*eng.t_mm)
    x, y = r*np.sin(a), r*np.cos(a)
    x0, x1, y0, y1 = picture.box
    inside = (x > x0) & (x < x1) & (y > y0) & (y < y1)
    outside = (x > x1+.1) & (x < 8) & (y > 17)
    assert inside.any() and outside.any()
    assert np.all(sentinel.ravel()[inside] == 0x37)
    q = sentinel ^ dvd_chain.SCRAMBLER_MASKS[(p.psn_offset >> 4) & 15]
    assert np.all(q.ravel()[outside] == 0x92)


def test_mixed_accepts_and_clips_an_oversized_photo(tmp_path):
    preset = DiscPreset("tiny", 24, 58, 512)
    photo = tmp_path / "red.png"
    Image.new("RGB", (140, 140), "red").save(photo)
    item = {"mode": "classic", "effect": "picture", "inputs": [str(photo)], "parameters": {"dither_strength": 0.0},
            "placement": dict(width_mm=140, height_mm=140, rotation_deg=0, x_mm=0, y_mm=0)}
    request = dict(calibration={"media": "dvd-r", "preset": {}}, pictures=[item],
                   out=str(tmp_path), name="mix", preview=True)
    layout = tmp_path / "layout.png"
    Image.new("RGB", (260, 260), (18, 18, 22)).save(layout)
    with ExitStack() as stack:
        disc = MixedDisc(request, preset, stack, lambda *_: None)
        assert disc.layer.protected.all()
        disc.draw(layout, {})
    with Image.open(layout) as image:
        assert image.getpixel((130, 130)) == (18, 18, 22)
        assert image.getpixel((200, 130)) == (255, 0, 0)
        assert image.getpixel((250, 130)) == (18, 18, 22)
    with pytest.raises(ValueError, match="does not intersect"):
        check_boxes([(60, 70, -10, 10)], preset)


def test_rebuild_uses_the_exported_front_view_and_clips_photos(tmp_path):
    layout = Image.new("RGB", (520, 260), (18, 18, 22))
    layout.putpixel((130, 50), (255, 110, 110))  # hologram at (0, 40 mm)
    layout.save(tmp_path / "setup.png")
    photo = tmp_path / "color.png"
    Image.new("RGB", (64, 64), "red").save(photo)
    sidecar = tmp_path / "disc.iso.json"
    sidecar.write_text(json.dumps({
        "geometry": {"inner_mm": 24, "outer_mm": 58},
        "reserved_box_mm": [-4, 4, 35, 44],
        "previews": {"layout": "setup.png"},
        "parameters": {"classic_mix": {"priority": True, "photos": [
            {"file": photo.name, "x_mm": 0, "y_mm": 40, "width_mm": 40, "height_mm": 40, "rotation_deg": 0},
        ]}},
    }), encoding="utf-8")
    out = tmp_path / "preview.png"
    rebuild(sidecar, out)
    with Image.open(out) as rendered:
        assert rendered.size == (260, 260)
        assert rendered.getpixel((130, 50)) == (255, 110, 110)
        assert rendered.getpixel((130, 54)) == (18, 18, 22)  # reserved but no hologram point
        assert rendered.getpixel((110, 50)) == (54, 54, 54)
        assert rendered.getpixel((130, 86)) == (18, 18, 22)  # inside hub
        assert rendered.getpixel((130, 12)) == (18, 18, 22)  # past writable edge
        assert rendered.getpixel((130, 186)) == (18, 18, 22)  # opposite side, no mirroring
    photo.rename(photo.with_name("moved.png"))
    with pytest.raises(FileNotFoundError, match="Original photo not found"):
        rebuild(sidecar, out)
