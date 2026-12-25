"""Multi-view pictures: frames from a GIF (views_worker) and the Lenticular panel's Make views button."""
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox

from discholo import paths
from discholo.ui.main_window import MainWindow
from discholo.ui.multiview_dialog import MultiViewDialog

DDS = Path(__file__).resolve().parents[2] / "engine" / "dds"
OWN = ("dvdgrating", "views_worker", "dds_worker")


@pytest.fixture
def views_worker(monkeypatch):
    """The worker with the DDS engine's dvdgrating, which shares its name with engine/dvdgrating: both are put
    back as they were afterwards."""
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] in OWN}
    monkeypatch.syspath_prepend(str(DDS))
    import views_worker
    yield views_worker
    for k in [k for k in sys.modules if k.split(".")[0] in OWN]:
        del sys.modules[k]
    sys.modules.update(saved)


@pytest.fixture
def gif(tmp_path):
    """Four frames, grey 0, 60, 120, 180, starting at 0, 0.1, 0.4 and 0.5 s."""
    path = tmp_path / "clip.gif"
    frames = [Image.new("L", (8, 4), g) for g in (0, 60, 120, 180)]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[100, 300, 100, 100], loop=0)
    return path


def test_gif_frames_follow_time_and_stop_at_the_distinct_frames(views_worker, gif):
    images, note = views_worker.animated_frames(gif, 3)
    assert [im.getpixel((0, 0))[0] for im in images] == [0, 60, 180] and note is None
    images, note = views_worker.animated_frames(gif, 10)
    assert len(images) == 4 and "only 4 different frames" in note
    images, note = views_worker.animated_frames(gif, 4)
    assert [im.getpixel((0, 0))[0] for im in images] == [0, 60, 120, 180] and note is None
    with pytest.raises(ValueError, match="single frame"):
        views_worker.animated_frames(gif, 5, start_s=0.2, end_s=0.3)


def test_video_seeks_stay_inside_the_chosen_frames(views_worker):
    times = views_worker.video_samples(255, 4000, 25, 0, None)
    assert len(times) == 100
    assert all(i * 40 < t < (i + 1) * 40 for i, t in enumerate(times))
    assert views_worker.video_samples(3, 4000, 25, 1, 3) == [1020, 2020, 3020]
    with pytest.raises(ValueError, match="single frame"):
        views_worker.video_samples(3, 4000, 25, 0.5, 0.51)


def test_run_writes_numbered_views_once(views_worker, gif, tmp_path):
    out = tmp_path / "views"
    result = views_worker.run({"source": str(gif), "views": 3, "output_dir": str(out)})
    meta = json.loads((out / "views.json").read_text(encoding="utf-8"))
    assert meta["kind"] == "animated" and meta["frames"] == ["view-000.png", "view-001.png", "view-002.png"]
    assert result["frames"] == [str((out / name).resolve()) for name in meta["frames"]]
    with pytest.raises(ValueError, match="already holds views"):
        views_worker.run({"source": str(gif), "views": 3, "output_dir": str(out)})
    with pytest.raises(ValueError, match="2 to 255"):
        views_worker.check({"source": str(gif), "views": 256, "output_dir": str(tmp_path / "other")})


@pytest.mark.parametrize("n", [16, 255])
def test_eye_positions_run_left_to_right_around_the_design_viewer(views_worker, n):
    x, apart = views_worker.eye_offsets_mm(n)
    assert len(x) == n and x[0] < 0 and x[-1] == pytest.approx(-x[0])
    assert np.diff(x) == pytest.approx(np.full(n - 1, 65 / apart))
    assert apart == pytest.approx(4 * (n - 1) / 7)


@pytest.mark.parametrize("placement, near, far", [("front", 3.0, 0.0), ("through", 1.5, -1.5),
                                                  ("behind", 0.0, -3.0)])
def test_the_side_nearest_the_scene_camera_comes_towards_the_viewer(views_worker, placement, near, far):
    # camera frame: +x to the camera's left, +z forward; two points 1 left, 1 right, 10 and 14 away
    cam = np.array([[1.0, 0.0, 10.0], [-1.0, 0.0, 14.0]])
    m, _ = views_worker.fit(cam, np.eye(4), 20.0, 3.0, placement, [[0.0, 0.0]])
    design = np.array([0.0, 0.0, m.z0]) + m.lin * (cam - m.centre)
    assert design[:, 2] == pytest.approx([near, far])
    assert design[0, 0] < 0 < design[1, 0]


@pytest.fixture
def lenticular():
    QApplication.instance() or QApplication([])
    window = MainWindow(probe_on_start=False)
    window.setAttribute(Qt.WA_DontShowOnScreen)
    window.show()
    tab = window.compute
    next(b for b in tab.mode_group.buttons() if b.property("mode") == "lenticular").click()
    yield tab.panel()
    window.close()


@pytest.mark.parametrize(("mode", "effect", "count"), [("lenticular", "flip", 2), ("color", "color", 1)])
def test_dds_preview_clips_oversized_pictures(lenticular, tmp_path, mode, effect, count):
    tab = lenticular.ctx.tab
    next(b for b in tab.mode_group.buttons() if b.property("mode") == mode).click()
    panel = tab.panel()
    panel.effect.setCurrentIndex(panel.effect.findData(effect))
    panel.cell.setValue(0.25)
    files = []
    for i in range(count):
        path = tmp_path / f"frame{i}.png"
        Image.new("RGB", (140, 20), "white").save(path)
        files.append(str(path))
    panel.add_files(files)
    panel.ctx.canvas.set_placement(replace(panel.position, x_mm=0, y_mm=0, width_mm=140, height_mm=20), emit=True)
    assert panel.problems() == []
    assert panel.position.width_mm == 140
    tab.placement.x.setValue(1)
    assert panel.position.width_mm == 140
    tab.placement.x.setValue(0)
    job = panel.picture_spec()
    job.update(name="oversized", output_dir=str(tmp_path), media="dvd-r",
               geometry={"id": "tiny", "inner_mm": 24, "outer_mm": 58, "total_sectors": 512})
    request = tmp_path / "request.json"
    request.write_text(json.dumps(job), encoding="utf-8")
    result = subprocess.run([sys.executable, str(DDS / "dds_worker.py"), "--preview", "--job", str(request)],
                            capture_output=True, text=True, timeout=60,
                            env={**os.environ, "DISCHOLO_USER_DIR": str(tmp_path)})
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "random_data_psd.npz").is_file()  # later workers read the channel spectrum from it
    with Image.open(tmp_path / "oversized.previews" / "simulated.png") as image:
        eyes = np.asarray(image)
    for eye in np.split(eyes, 2, axis=1):
        row = eye[len(eye) // 2]
        assert not row[0].any() and not row[-1].any()  # beyond the edge
        assert not row[len(row) // 2].any()            # inside the hub
        assert row[len(row) // 4].any()                # at about 35 mm


def test_dds_exports_build_once_from_disk_and_share_only_the_response(views_worker, tmp_path, monkeypatch):
    import dds_worker
    from dvdgrating import export, frames, gpu, project, viewing

    monkeypatch.setattr(gpu, "card", lambda: None)
    monkeypatch.setattr(export, "resolve_jobs", lambda jobs: 1)
    job = dict(media="dvd-r", output_dir=str(tmp_path), calibration="test", media_ids=[],
               geometry=dict(id="tiny", inner_mm=24, outer_mm=58, total_sectors=512))

    def stereo(y, grey):
        path = tmp_path / f"{grey}.png"
        Image.new("RGB", (24, 12), (grey,) * 3).save(path)
        return dict(mode="lenticular", effect="stereo", inputs=[str(path)] * 2, parameters={"cell_mm": 0.25},
                    placement=dict(x_mm=0, y_mm=y, width_mm=12, height_mm=6, rotation_deg=0))

    bright, dim = stereo(42, 240), stereo(-42, 80)
    builds, whites = [], []
    build, preview = project.presets.build_object, project.preview

    def record_build(*args, **kwargs):
        builds.append((frames.fresh(), kwargs["export"]))
        return build(*args, **kwargs)

    def record_preview(*args, **kwargs):
        result = preview(*args, **kwargs)
        whites.append(result["own_white"])
        return result

    monkeypatch.setattr(project.presets, "build_object", record_build)
    monkeypatch.setattr(project, "preview", record_preview)
    monkeypatch.setattr(project, "validate", Mock(wraps=project.validate))
    monkeypatch.setattr(viewing, "Response", Mock(wraps=viewing.Response))
    solo = dds_worker.run(dict(job, name="solo", **bright))
    metadata = json.loads(Path(solo["sidecar"]).read_text())
    assert metadata["sha256"].lower() == hashlib.sha256(Path(solo["iso"]).read_bytes()).hexdigest()
    assert all(Path(p).is_file() for p in solo["previews"].values())
    assert (tmp_path / "solo_layout.json").is_file() and (tmp_path / "solo_cells.npz").is_file()

    def unused(*args, **kwargs):
        pytest.fail("A private mixed-disc input needs no independent layout, archive or hash")

    monkeypatch.setattr(export, "write_previews", unused)
    monkeypatch.setattr(export.DiscLayout, "save_cells", unused)
    monkeypatch.setattr(export, "file_sha256", unused)
    monkeypatch.setattr(project, "file_sha256", unused)
    mixed = dds_worker.run(dict(job, name="mixed", pictures=[bright, dim]))
    assert Path(mixed["iso"]).stat().st_size == 512 * 2048
    assert Path(mixed["previews"]["simulated"]).is_file()
    assert project.validate.call_count == 2
    assert builds == [(True, True)] * 3
    assert viewing.Response.call_count == 2
    assert whites[0] == whites[1] and whites[1] != whites[2]


def test_dds_linear_cells_and_variant_lookups_are_exact(views_worker, monkeypatch):
    from dvdgrating import frames, multiview, strings, viewing

    values = np.arange(256, dtype=np.uint8).reshape(16, 16)
    rgb = np.stack([values, values.T, 255 - values], axis=2)
    monkeypatch.setattr(frames, "_srgb8", lambda *args: rgb)
    np.testing.assert_array_equal(frames.linear_rgb_cells("test", 16, 16), multiview.srgb_to_linear(rgb / 255.0))

    variants = [strings.StringCarrier(p, np.zeros(91, dtype=np.uint8), [(p, 0.5)], ()) for p in (10., 10.4, 11.)]
    groups = [strings.CarrierGroup(variants, (values + v) % 3, 1) for v in range(4)]
    picture = multiview.Picture("A", (0, 42), (4, 4), [None] * 4, groups, cell_mm=0.25,
                                levels=np.ones((4, 16, 16), dtype=np.float32))
    multiview.DiscLayout([picture])
    j, i = np.array([2, 5, 3, 8]), np.array([0, 3, 5, 1])
    u = np.array([0.21, 0.35, 0.39, 0.4])
    np.testing.assert_array_equal(viewing.stretched(groups[1], u, j, i), u * groups[1].stretch()[j, i])
    for turns in (np.full(4, 2), np.arange(4)):
        expected = [multiview.STRING_CODE + strings.VARIANTS * int(v) + int(groups[v].variant[y, x])
                    for v, y, x in zip(turns, j, i)]
        np.testing.assert_array_equal(picture.codes_for(j, i, turns), expected)


def test_make_views_replaces_the_list_in_one_undo_step(lenticular, tmp_path, monkeypatch):
    panel = lenticular
    pair = []
    for name in ("left.png", "right.png"):
        Image.new("L", (30, 30), 200).save(tmp_path / name)
        pair.append(str(tmp_path / name))
    panel.add_files(pair)
    previous = replace(panel.position, x_mm=0.0, y_mm=-43.0)
    panel.ctx.canvas.set_placement(previous, emit=True)
    source = tmp_path / "ball.ply"
    source.write_text("ply\n", encoding="utf-8")
    monkeypatch.setattr(paths, "default_jobs_dir", lambda: tmp_path / "jobs")
    (tmp_path / "jobs" / "views" / "ball-3").mkdir(parents=True)

    def fill(dialog):
        dialog.source.setText(str(source))
        dialog.views.setValue(3)
        dialog.depth.setValue(4.0)
        dialog.place.setCurrentIndex(dialog.place.findData("through"))
        return QDialog.Accepted
    monkeypatch.setattr(MultiViewDialog, "exec", fill)
    jobs = []

    def run_worker(command, cwd=None, env=None, on_result=None, title=""):
        job = json.loads(Path(command[command.index("--job") + 1]).read_text(encoding="utf-8"))
        jobs.append((job, title, Path(command[-3]).name))
        frames = []
        for k in range(3):
            frame = Path(job["output_dir"]) / f"view-{k:03d}.png"
            Image.new("L", (40, 20), 80 * k).save(frame)
            frames.append(str(frame))
        on_result({"frames": frames, "aspect": 0.5, "width_mm": 24.0, "note": None})
        return object()
    monkeypatch.setattr(panel.ctx, "run_worker", run_worker)
    panel.views_btn.click()

    (job, title, script), = jobs
    assert (script, title) == ("views_worker.py", "Making views")
    assert job["output_dir"] == str(tmp_path / "jobs" / "views" / "ball-3-2")
    assert (job["views"], job["depth_mm"], job["placement"], job["picture_center_mm"]) == (3, 4.0, "through",
                                                                                          [0.0, -43.0])
    frames = [str(Path(job["output_dir"]) / f"view-{k:03d}.png") for k in range(3)]
    assert panel.effect.currentData() == "animation" and panel._files() == frames
    p = panel.position
    assert (p.x_mm, p.y_mm, p.width_mm, p.height_mm) == (0.0, -43.0, 24.0, 12.0)
    assert panel._history(True) and panel._files() == pair
    assert panel.effect.currentData() == "stereo" and panel.position == previous
    assert panel._history(False) and panel._files() == frames
    assert panel.effect.currentData() == "animation" and panel.position == p


def test_one_lenticular_resize_gesture_is_one_proportional_edit(lenticular, tmp_path):
    panel = lenticular
    frame = tmp_path / "wide.png"
    Image.new("L", (24, 12), 200).save(frame)
    panel.add_files([str(frame)])
    start = panel.position
    canvas = panel.ctx.canvas
    canvas.gesture_started.emit()
    for width in (22, 24, 26):
        canvas.set_placement(replace(start, width_mm=width), emit=True)
    canvas.gesture_finished.emit()
    assert panel.position.height_mm == 13
    assert panel.history(True) and panel.position == start and panel._files() == [str(frame)]
    assert panel.history(False) and panel.position.width_mm == 26


def test_the_dialog_asks_what_the_source_needs(gif):
    dialog = MultiViewDialog(None, 20.0, (0.0, 43.0))
    ok = dialog.buttons.button(QDialogButtonBox.Ok)
    assert not ok.isEnabled() and not dialog.editor_btn.isEnabled()
    dialog.source.setText(str(gif))
    assert ok.isEnabled() and dialog.clip_box.isEnabled() and not dialog.scene_box.isEnabled()
    dialog.start.setValue(0.25)
    assert dialog.job() == {"source": str(gif.resolve()), "views": 32, "start_s": 0.25, "end_s": None}
    dialog.end.setValue(0.1)
    assert not ok.isEnabled()
    dialog.deleteLater()
    scene = gif.with_name("editor-scene.xml")
    scene.write_text("<scene/>", encoding="utf-8")
    dialog = MultiViewDialog(None, 20.0, (0.0, 43.0), from_editor=lambda: scene)
    dialog.editor_btn.click()
    assert dialog.source.text() == str(scene) and dialog.scene_box.isEnabled() and not dialog.clip_box.isEnabled()
    dialog.deleteLater()
