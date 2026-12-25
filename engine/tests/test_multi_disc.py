"""Several holograms on one disc: a patch designed at 12 o'clock and written elsewhere (Design.angle_deg), and the
check that no two patches share a sync frame (realholo.multi).

    python -m pytest tests/test_multi_disc.py
"""
import hashlib
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from realholo import multi                                         # noqa: E402
from realholo.config import Design, clock                          # noqa: E402


def test_clock_names_the_position_on_the_disc():
    assert [clock(a) for a in (0, 45, 90, 180, 270, 315, 360, 100)] == \
        ["12:00", "1:30", "3:00", "6:00", "9:00", "10:30", "12:00", "3:20"]


def test_design_turns_the_patch_clockwise():
    assert np.allclose(Design(angle_deg=90.0).to_disc(0.0, 40.0), (40.0, 0.0))
    assert np.allclose(Design(angle_deg=180.0).to_disc(5.0, 40.0), (-5.0, -40.0))
    assert Design.from_json(Design(angle_deg=135.0).to_json()).angle_deg == 135.0


def part(label, frames, angle=0.0):
    return multi.Part(folder=".", label=label, meta={"design": Design(angle_deg=angle).to_json()},
                      f=np.asarray(frames, dtype=np.int64), data=np.zeros((len(frames), 91), np.uint8))


def test_check_names_the_holograms_that_share_frames():
    parts = [part("a", [1, 2, 3]), part("b", [10, 11]), part("c", [3, 4, 11], 90.0)]
    assert multi.clashes(parts, 100) == [(0, 2, 1), (1, 2, 1)]
    preset = SimpleNamespace(total_sectors=10)
    with pytest.raises(ValueError, match=r"“a” \(12:00\) and “c” \(3:00\) share 1 sync frames"):
        multi.check(parts, preset)
    multi.check(parts[:2], preset)


def test_priority_reserves_triple_overlap_for_first_owner():
    owner = np.zeros(26, dtype=np.uint8)
    parts = []
    for i, (frames, shared) in enumerate([([2, 3, 4], {}), ([3, 4, 5], {1: 2}),
                                         ([3, 5, 6], {1: 1, 2: 1})], 1):
        frames = np.array(frames)
        keep, losses = multi.claim_frames(owner, frames, i)
        assert losses == shared
        parts.append(part(str(i), frames[keep]))
    assert [p.f.tolist() for p in parts] == [[2, 3, 4], [5], [6]]
    multi.check(parts, SimpleNamespace(total_sectors=1))
    keep, shared = multi.claim_frames(owner, np.array([3, 5, 6]), 4)
    assert not keep.any() and shared == {1: 1, 2: 1, 3: 1}


def test_mixed_picture_keeps_payload_bytes_and_steering_out_of_its_frames(tmp_path):
    from dvdgrating import dvd_chain
    from dvdgrating.geometry import DiscPreset, Spiral
    from dvdgrating.holo import rows

    preset = DiscPreset("tiny", 24, 58, 512)
    pictures = multi.Pictures(preset, [(-5, 5, 30, 50)])
    frames = pictures.protected.reshape(-1, 26)
    sector = np.flatnonzero(frames[:, 0])[0]
    with pytest.raises(ValueError, match="overlaps"):
        pictures.check(np.array([sector * 26]), "Conflicting patch")
    plan = multi.po_plan([], preset, Spiral(preset), preset.total_sectors, pictures.boxes)
    solved, _ = rows.row_frames(plan)
    assert not pictures.protected[solved].any()

    base = tmp_path / "base.iso"
    iso = tmp_path / "mixed.iso"
    masks = dvd_chain.SCRAMBLER_MASKS[((np.arange(512) + preset.psn_offset) >> 4) & 15]
    raw = masks ^ 0xA5
    raw[sector, 0] = masks[sector, 0] ^ 0x92
    raw.tofile(base)
    patch = part("patch", [0])
    patch.data.fill(0x77)
    with base.open("rb") as pictures.dds:
        multi.write_iso(iso, [patch], preset, 512, pictures=pictures)
    assert multi.picture_digest(iso, pictures.protected) == multi.picture_digest(base, pictures.protected)
    result = np.fromfile(iso, np.uint8).reshape(512, -1) ^ masks
    assert result[0, 0] == 0x77 and result[sector, 0] == 0x92
    raw[0, 0] ^= 1
    raw.tofile(base)
    with base.open("rb") as pictures.dds, pytest.raises(ValueError, match="outside"):
        multi.write_iso(iso, [patch], preset, 512, pictures=pictures)


def test_mixed_hashes_the_steered_image_and_rejects_changed_picture_bytes(tmp_path, monkeypatch):
    from dvdgrating.geometry import DiscPreset

    preset = DiscPreset("tiny", 24, 58, 512)
    boxes = [(-5, 5, 30, 50)]
    patch = part("patch", [0, 24])
    patch.meta.update(frames=2, patch_lba=[0, 1], box_canvas_mm=[-1, 1, 23, 25])
    monkeypatch.setattr(multi.iso, "SECTORS_PER_WRITE", 111)
    path = tmp_path / "mixed.iso"
    before = []

    def stage(name, text, fraction):
        if name == "steer" and fraction == 0 and not before:
            before.append(hashlib.sha256(path.read_bytes()).hexdigest())

    pictures = multi.Pictures(preset, boxes)
    meta = multi.compose(str(path), [patch], preset, pictures=pictures, stage=stage)
    assert before[0] != meta["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    mask = multi.payload_mask(pictures.protected, 0, preset.total_sectors)
    payload = np.fromfile(path, np.uint8).reshape(-1, 2048)
    assert meta["picture_sha256"] == hashlib.sha256(payload[mask]).hexdigest()

    def corrupt(name, text, fraction):
        if name == "steer" and fraction == 1:
            with path.open("r+b") as fh:
                offset = int(np.flatnonzero(mask)[0])
                fh.seek(offset)
                fh.write(bytes([int(payload.flat[offset]) ^ 1]))

    with pytest.raises(ValueError, match="changed protected picture bytes"):
        multi.compose(str(path), [patch], preset, pictures=multi.Pictures(preset, boxes), stage=corrupt)


def test_clipping_keeps_frame_geometry_aligned_and_rejects_full_coverage():
    from realholo.engine import Patch
    patch = Patch.__new__(Patch)
    patch.F, patch.clipped_frames = 5, 0
    fields = ("f", "piece", "turn", "r", "th", "kind")
    for offset, field in enumerate(fields):
        setattr(patch, field, np.arange(5) + offset)
    patch.retain_frames(np.array([False, True, True, False, True]))
    patch.retain_frames(np.array([True, False, True]))
    assert (patch.F, patch.clipped_frames) == (2, 3)
    for offset, field in enumerate(fields):
        np.testing.assert_array_equal(getattr(patch, field), [1 + offset, 4 + offset])
    with pytest.raises(ValueError, match="No recording frames"):
        patch.retain_frames(np.array([False, False]))


def test_patch_at_3_oclock_is_the_patch_at_12_turned():
    pytest.importorskip("cupy")
    from dvdgrating.geometry import resolve_preset
    from realholo.engine import Patch
    preset = resolve_preset("verbatim-dvd-r-azo-43533")
    D = Design().eye_distance_mm
    p = np.array([(-1.5, 1.0, 5.0), (1.5, 0.0, -2.0), (0.0, -1.0, 0.8)])
    s = D / (D + p[:, 2])
    cloud = {"x": p[:, 0], "y": p[:, 1], "d": p[:, 2], "xcr": p[:, 0] * s, "ycr": p[:, 1] * s,
             "line": np.arange(len(p))}
    quiet = lambda *_: None                                             # noqa: E731
    a = Patch(Design(), preset, cloud, say=quiet)
    b = Patch(Design(angle_deg=90.0), preset, cloud, say=quiet)
    assert a.box == b.box and abs(a.F - b.F) < 0.02 * a.F
    assert not np.intersect1d(a.f, b.f).size
    cy = Design().center_mm[1]
    for eng, want in ((a, (0.0, cy)), (b, (cy, 0.0))):
        th = eng.th + eng.theta_ref
        x, y = eng.r * np.sin(th), eng.r * np.cos(th)
        assert abs(np.median(x) - want[0]) < 1.0 and abs(np.median(y) - want[1]) < 1.0
    # in its own frame the patch at 3 o'clock lies where the one at 12 o'clock does
    ea, eb = a.frame_extent(), b.frame_extent()
    assert np.allclose([v.min() for v in ea], [v.min() for v in eb], atol=0.1)
    assert np.allclose([v.max() for v in ea], [v.max() for v in eb], atol=0.1)
