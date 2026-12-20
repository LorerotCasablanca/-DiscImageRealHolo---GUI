import json
from copy import deepcopy

import pytest
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from discholo import paths
from discholo.ui.main_window import MainWindow
from discholo.ui.modes import hologram as h


def test_positions_turn_clockwise_and_footprints_overlap():
    x, y = h.to_disc(3.0, 40.0, 45.0)
    assert (round(x, 4), round(y, 4)) == (30.4056, 26.163)
    assert [round(v, 9) for v in h.to_local(x, y, 45.0)] == [3.0, 40.0]
    assert [h.clock(a) for a in (0, 90, 135, 270)] == ["12:00", "3:00", "4:30", "9:00"]
    box = [-14.0, 14.0, 30.0, 50.0]
    assert h.overlap(h.footprint(box, 0.0), h.footprint(box, 45.0))
    assert not h.overlap(h.footprint(box, 0.0), h.footprint(box, 90.0))
    assert not h.overlap(h.footprint([-8.0, 8.0, 32.0, 48.0], 0.0), h.footprint([-8.0, 8.0, 32.0, 48.0], 45.0))


def hologram_panel(window):
    tab = window.compute
    {b.property("mode"): b for b in tab.mode_group.buttons()}["hologram"].click()
    tab.picker.manual.setChecked(True)
    tab.picker.cal_box.setCurrentIndex(tab.picker.cal_box.findData("verbatim-dvd-r-azo-43533"))
    return tab.panel()


@pytest.fixture
def disc(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = MainWindow(probe_on_start=False)
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: messages.append(a[-1]))
    try:
        p = hologram_panel(window)
        window.compute.out_dir.setText(str(tmp_path))
        window.compute.name.setText("test")
        p.auto_size.setChecked(False)
        p.size.setValue(20)
        p.auto_radius.setChecked(False)
        p.radius.setValue(41)
        for angle in (0, 45):
            p._set_angle(angle)
            p.add_btn.click()
        assert not messages
        yield window, p, messages
    finally:
        window.close()
        app.processEvents()


def preview_result(entries, shared):
    patches = [{"id": e["id"], "label": e["label"], "clock": h.clock(e["angle_deg"]),
                "box_canvas_mm": e["box"], "design": {"center_mm": [0, e["radius_mm"]]},
                "frame_count": 100, "shared": {"1": shared} if i == 1 and shared else {}, "in_band": True}
               for i, e in enumerate(entries)]
    return {"patches": patches, "overlaps": ["Shared frames"] if shared else []}


def test_mixed_snapshots_keep_different_effects_and_link_only_saved_patches(disc, tmp_path):
    window, hpanel, messages = disc
    tab = window.compute
    m = tab.panels["mixed"]
    files = []
    for i in range(3):
        path = tmp_path / f"frame{i}.png"
        Image.new("L", (20, 20), i * 100).save(path)
        files.append(str(path))
    m.switch("lenticular")
    panel = tab.panel()
    panel.views_made({"frames": files, "width_mm": 12, "aspect": 1}, (0, -41))
    panel.mix_btn.click()
    assert tab.panel() is m and m.pictures[0]["inputs"] == files
    m.switch("lenticular")
    panel.images.setCurrentRow(2)
    panel._remove()
    panel.effect.setCurrentIndex(panel.effect.findData("flip"))
    panel.mix_btn.click()
    assert not messages and not m.problems()
    assert [p["effect"] for p in m.pictures] == ["animation", "flip"]
    m.move_clock(m.position.findData(180.0))
    assert "overlap" in m.problems()[0]
    assert tab.history(True) and not m.problems()
    m.move_clock(m.position.findData(270.0))
    assert m.pictures[1]["placement"]["x_mm"] == -43
    assert m.pictures[0]["inputs"] == files
    assert json.loads(m.saved.read_text(encoding="utf-8"))["pictures"] == m.pictures
    m.command(tmp_path, "combo")
    request = json.loads((tmp_path / "combo.request.json").read_text(encoding="utf-8"))
    assert request["pictures"] == m.pictures
    assert [p["id"] for p in request["patches"]] == [e["id"] for e in hpanel.holograms]
    m.include.setChecked(False)
    m.command(tmp_path, "pictures")
    assert json.loads((tmp_path / "pictures.request.json").read_text(encoding="utf-8"))["patches"] == []
    assert tab.history(True) and m.entries() == hpanel.holograms
    assert tab.history(False) and not m.entries()


def test_drag_saved_corner_preserves_other_rows_and_draft(disc):
    window, p, messages = disc
    window.show()
    canvas = window.compute.canvas
    p.size.setValue(18)
    QApplication.processEvents()
    before = deepcopy(p.holograms[0])
    handles = [item for item in canvas.scene().items() if isinstance(item, h._PatchCorner) and item.size == 20
               and item.parentItem().transformOriginPoint().x() > 0]
    assert len(handles) == 4
    handle = handles[0]
    start = canvas.mapFromScene(handle.scenePos())
    end = canvas.mapFromScene(handle.scenePos() - handle.axis * .35)
    QTest.mousePress(canvas.viewport(), Qt.LeftButton, Qt.NoModifier, start)
    QTest.mouseMove(canvas.viewport(), end)
    QTest.mouseRelease(canvas.viewport(), Qt.LeftButton, Qt.NoModifier, end)
    assert not messages and p.holograms[0] == before and p.size.value() == 18
    saved = json.loads(p._list_path().read_text(encoding="utf-8"))["holograms"][1]
    size = saved["target_mm"]
    assert size == pytest.approx(13, abs=.3)
    assert (saved["angle_deg"], saved["radius_mm"]) == (45, 41)
    assert saved["placement"]["center_mm"] == [0, 41]
    assert saved["placement"]["size_mm"] == saved["widgets"]["size"] == size
    assert float(saved["args"][saved["args"].index("--outer") + 1]) == size
    assert saved["widgets"]["marker"] < before["widgets"]["marker"]


def test_legacy_dimensions_and_target_preview_do_not_replace_list_geometry(disc, monkeypatch):
    window, p, messages = disc
    for entry in p.holograms:
        del entry["target_mm"], entry["radius_mm"]
    p._save_list()
    p._load_list()
    assert [(e["target_mm"], e["radius_mm"]) for e in p.holograms] == [(20, 41), (20, 41)]
    saved = deepcopy(p.holograms)
    info = {"box_canvas_mm": [-13, 13, 32, 50], "design": {"center_mm": [0, 41]}, "in_band": True}
    monkeypatch.setattr(window.compute, "run_side_task", lambda cmd, cwd, env, done, title: done(info))
    p.preview()
    assert not messages and window.compute.canvas.placement.width_mm == 26
    assert p.holograms == saved and p.disc_preview is None


def test_compute_checks_frames_before_replacing_job_and_rechecks_calibration(disc, monkeypatch):
    window, p, messages = disc
    tab = window.compute
    callbacks = []
    monkeypatch.setattr(tab, "run_side_task", lambda cmd, cwd, env, done, title: callbacks.append(done))
    questions = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a: questions.append(a[-1]) or QMessageBox.No)
    tab.job_dir().mkdir()
    existing = tab.job_dir() / "test.iso"
    existing.write_bytes(b"previous job")
    tab.compute_btn.click()
    assert len(callbacks) == 1 and not questions and tab.task is None
    callbacks.pop()(preview_result(p.holograms, 5))
    assert "overlap" in messages[-1] and not tab.compute_btn.isEnabled()
    assert existing.read_bytes() == b"previous job" and not questions
    p._geometry_edited()
    assert tab.compute_btn.isEnabled()
    tab.compute_btn.click()
    result = preview_result(p.holograms, 0)
    result["patches"][0]["in_band"] = False
    callbacks.pop()(result)
    assert "band" in messages[-1] and not tab.compute_btn.isEnabled()
    assert tab.task is None and not questions
    p._geometry_edited()
    tab.compute_btn.click()
    callbacks.pop()(preview_result(p.holograms, 0))
    assert len(questions) == 1 and "Replace" in questions[0] and not callbacks
    assert existing.read_bytes() == b"previous job"


def test_priority_order_is_saved_and_fully_covered_row_blocks_compute(disc, tmp_path):
    window, p, messages = disc
    p.priority.click()
    p.up_btn.click()
    p._load_list()
    req = json.loads(p.request(tmp_path, "priority", preview=False).read_text(encoding="utf-8"))
    assert req["parameters"]["hologram_priority"]
    assert [q["angle_deg"] for q in req["patches"]] == [45, 0]
    assert p._show_disc_preview(preview_result(p.holograms, 17))
    assert not messages and window.compute.compute_btn.isEnabled()
    assert any("17 of 100 frames clipped (17.0%)" in note for note in p.warnings())
    result = preview_result(p.holograms, 100)
    result["patches"][1]["covered"] = True
    assert not p._show_disc_preview(result)
    assert "completely covered" in messages[-1] and not window.compute.compute_btn.isEnabled()
    p.down_btn.click()
    assert p.disc_preview is None and [e["angle_deg"] for e in p.holograms] == [0, 45]


def test_auto_fit_commits_only_verified_sizes_and_preserves_centres(disc, monkeypatch):
    window, p, messages = disc
    p._set_angle(225)
    p.add_btn.click()
    p._show_disc_preview(preview_result(p.holograms, 20))
    before = deepcopy(p.holograms)
    candidates = []
    monkeypatch.setattr(p, "_preview_entries", lambda entries, **kw: candidates.append(entries))
    p.fit_btn.click()
    smaller = candidates.pop()
    assert p.holograms == before
    assert all(2 <= e["target_mm"] < 20 for e in smaller[:2]) and smaller[2] == before[2]
    assert [(e["angle_deg"], e["radius_mm"]) for e in smaller] == [(0, 41), (45, 41), (225, 41)]
    failed = preview_result(smaller, 0)
    failed["patches"][0]["in_band"] = False
    p._fit_step(smaller, failed, 1)
    assert "not changed" in messages[-1] and p.holograms == before
    p._fit_step(smaller, preview_result(smaller, 0), 1)
    assert [e["target_mm"] for e in p.holograms] == [e["target_mm"] for e in smaller]
    assert not p._overlapping() and window.compute.compute_btn.isEnabled()
    p.fit_btn.click()
    assert not candidates


def test_depth_placement_sets_relief_depths_and_checks_their_order():
    app = QApplication.instance() or QApplication([])
    window = MainWindow(probe_on_start=False)
    try:
        p = hologram_panel(window)
        p.depth_place.setCurrentIndex(p.depth_place.findData("front"))
        assert (p.near.value(), p.max_depth.value()) == (-20.0, -1.0)
        args = [str(a) for a in p.engine_args()]
        assert args[args.index("--near") + 1] == "-20.0"
        assert "20 mm in front of the disc" in p.depth_hint.text()
        assert "widens by about 0.3 mm with a red LED" in p.depth_hint.text()
        assert "rainbow up to 3.5 mm long in white light" in p.depth_hint.text()
        p.near.setValue(3.0)
        assert p.depth_place.currentData() == "custom" and "3 mm behind the disc" in p.depth_hint.text()
        p.effect.setCurrentIndex(p.effect.findData("scene"))
        p.depth_place.setCurrentIndex(p.depth_place.findData("through"))
        assert "A point 12 mm from the disc" in p.depth_hint.text()
        args = [str(a) for a in p.engine_args()]
        assert (args[args.index("--near") + 1], args[args.index("--max-depth") + 1]) == ("-12.0", "12.0")
        assert "--center-depth" in args
        p.preview_info = {"fitted": {"depth_mm": [-2.0, 1.9]}}
        p.preview_key = p.settings_key()
        p._show_depth()
        assert "Preview: nearest point 2 mm in front of the disc, farthest 1.9 mm behind" in p.depth_hint.text()
        p.max_depth.setValue(-15.0)
        assert "Preview:" not in p.depth_hint.text() and "--center-depth" not in p.engine_args()
        assert any("Deepest point must be farther" in m for m in p.problems())
    finally:
        window.close()
        app.processEvents()


def test_undo_redo_restore_settings_rows_and_their_files_from_the_edit_menu(disc):
    window, p, messages = disc
    window.show()
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window)
    QApplication.processEvents()
    root = paths.user_dir() / "disc_holograms"
    first, removed = deepcopy(p.holograms)
    had_folder = (root / removed["id"]).is_dir()
    p.disc_list.setCurrentRow(1)
    p.disc_list.setFocus()
    QTest.keyClick(p.disc_list, Qt.Key_Delete)
    QApplication.processEvents()
    assert p.holograms == [first] and p.disc_list.count() == 1
    QTest.keyClick(p.disc_list, Qt.Key_Z, Qt.ControlModifier)
    assert [e["id"] for e in p.holograms] == [first["id"], removed["id"]] and p.disc_list.count() == 2
    assert (root / removed["id"]).is_dir() == had_folder
    QTest.keyClick(p.disc_list, Qt.Key_Y, Qt.ControlModifier)
    assert p.holograms == [first]
    window.undo_action.trigger()
    assert len(p.holograms) == 2

    size = p.size.value()
    p.size.setFocus()
    for value in (size - 3, size - 4):                 # one widget, quickly: one step
        p.size.setValue(value)
        QApplication.processEvents()
    QTest.keyClick(p.size, Qt.Key_Z, Qt.ControlModifier)   # the spin box gives Ctrl+Z to Edit > Undo
    assert p.size.value() == size and len(p.holograms) == 2
    window.redo_action.trigger()
    assert p.size.value() == size - 4
    window.redo_action.trigger()
    assert window.statusBar().currentMessage() == "Nothing to redo."


def test_auto_patch_tracks_scene_until_measured_without_changing_engine_size(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = MainWindow(probe_on_start=False)
    try:
        p = hologram_panel(window)
        p.effect.setCurrentIndex(p.effect.findData("scene"))
        obj = tmp_path / "panel.obj"
        obj.write_text("v 0 0 0\nv 2 0 0\nv 0 1 0\nf 1 2 3\n")
        assert p.editor.add_files([obj], interactive=False) == []
        layers = p.editor.layers
        initial = layers.box
        p.editor.size.setValue(60)
        x0, x1, y0, y1 = layers.box
        assert x1 - x0 == 2 * (initial[1] - initial[0])
        assert y1 - y0 == 2 * (initial[3] - initial[2])
        args = p.engine_args()
        assert p.auto_size.isChecked() and float(args[args.index("--outer") + 1]) == 0
        measured = (-12, 12, 31, 49)
        p.preview_info = {"reserved_box_mm": measured, "fitted": {"size_mm": 18, "radius_mm": 40}}
        p.preview_key = p.settings_key()
        p._draw()
        assert layers.measured and layers.box == measured
        p.editor.size.setValue(30)
        assert not layers.measured and layers.box == initial
        p.auto_size.setChecked(False)
        fixed = layers.box
        p.editor.size.setValue(42)
        assert layers.box == fixed
    finally:
        window.close()
        app.processEvents()


def test_undo_brings_back_a_removed_3d_model_as_it_was():
    app = QApplication.instance() or QApplication([])
    window = MainWindow(probe_on_start=False)
    try:
        p = hologram_panel(window)
        p.effect.setCurrentIndex(p.effect.findData("scene"))
        obj = paths.user_dir() / "panel.obj"
        obj.write_text("v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nf 1 2 3\nf 1 3 4\n")
        assert p.editor.add_files([obj], interactive=False) == []
        app.processEvents()
        model = p.editor.current()
        model.size = 33.0
        p.editor.model_moved(model)
        p.editor.model_moved(None)
        app.processEvents()
        placed, revision = model.to_json(), p.editor.revision
        p.editor.remove_current()
        app.processEvents()
        assert p.editor.models == []
        assert p.history(True)
        assert p.editor.models == [model] and model.to_json() == placed and p.editor.revision == revision
        assert p.history(True) and model.to_json()["size_mm"] != 33.0
        assert p.history(False) and p.history(False) and p.editor.models == []
    finally:
        window.close()
        app.processEvents()


def test_holograms_on_the_disc_list_make_one_job(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: messages.append(a[-1]))
    window = MainWindow(probe_on_start=False)
    try:
        p = hologram_panel(window)
        p.auto_size.setChecked(False)
        p.size.setValue(12.0)
        p.auto_radius.setChecked(False)
        p.radius.setValue(42.0)
        for angle in (90.0, 270.0):
            p.position.setCurrentIndex(p.position.findData(angle))
            app.processEvents()
            assert window.compute.canvas.placement.rotation_deg == angle
            p.add_btn.click()
        assert not messages and p.disc_list.count() == 2

        req = json.loads(p.request(tmp_path, "job", preview=False).read_text(encoding="utf-8"))
        assert req["engine"] == "patch" and req["app_job"]["target"] == "multi"
        assert [(q["angle_deg"], q["args"][q["args"].index("--angle") + 1]) for q in req["patches"]] == \
            [(90.0, "90.0"), (270.0, "270.0")]
        single = json.loads(p.request(tmp_path, "one", preview=True, disc=False).read_text(encoding="utf-8"))
        assert "patches" not in single

        p.size.setValue(20.0)
        assert any("NOT on it" in w for w in p.warnings())
        p.disc_list.setCurrentRow(0)
        p.load_btn.click()
        assert (p.angle_deg(), p.size.value()) == (90.0, 12.0)
        assert not any("NOT on it" in w for w in p.warnings())

        a, b = (e["id"] for e in p.holograms)
        p._learn_disc([{"id": a, "box_canvas_mm": [-14, 14, 30, 52]}, {"id": b, "box_canvas_mm": [-14, 14, 30, 52]}])
        assert p.problems() == []
        p.holograms[1]["angle_deg"] = 135.0
        assert p._overlapping() == {0, 1} and not p.problems()  # only an estimate until the frame check
        p.holograms[1]["angle_deg"] = 270.0
        p._save_list()
    finally:
        window.close()

    window = MainWindow(probe_on_start=False)
    try:
        p = hologram_panel(window)
        assert [e["angle_deg"] for e in p.holograms] == [90.0, 270.0] and p.disc_list.count() == 2
        p.disc_list.setCurrentRow(0)
        p.remove_btn.click()
        assert [e["angle_deg"] for e in p.holograms] == [270.0]
    finally:
        window.close()
