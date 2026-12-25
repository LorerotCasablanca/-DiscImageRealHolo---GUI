import math
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QSizePolicy

from discholo.ui import photo_tools
from discholo.ui.disc_canvas import DiscCanvas, Placement
from discholo.ui.main_window import MainWindow
from discholo.ui.mixed_layers import MixedLayers
from discholo.ui.modes.pictures import LAYER_PLACEMENT
from engine.dds.dds_worker import edited_inputs


def at(canvas, x_mm, y_mm):
    return canvas.mapFromScene(QPointF(x_mm, -y_mm))


def mouse(canvas, kind, pos, mods=Qt.NoModifier):
    view = canvas.viewport()
    pressed = Qt.NoButton if kind == QEvent.MouseButtonRelease else Qt.LeftButton
    event = QMouseEvent(kind, QPointF(pos), QPointF(view.mapToGlobal(pos)), Qt.LeftButton, pressed, mods)
    QApplication.sendEvent(view, event)


def offset(canvas, dx_mm, dy_mm):
    scale = canvas.transform().m11()
    return QPoint(round(dx_mm * scale), round(dy_mm * scale))


def drag(canvas, start, end, mods=Qt.NoModifier):
    mouse(canvas, QEvent.MouseButtonPress, start, mods)
    mouse(canvas, QEvent.MouseMove, QPoint((start.x() + end.x()) // 2, (start.y() + end.y()) // 2), mods)
    mouse(canvas, QEvent.MouseMove, end, mods)
    mouse(canvas, QEvent.MouseButtonRelease, end, mods)


@pytest.fixture
def editor(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = MainWindow(probe_on_start=False)
    window.setAttribute(Qt.WA_DontShowOnScreen)
    window.resize(1500, 1000)
    window.show()
    tab = window.compute
    for button in tab.mode_group.buttons():
        if button.property("mode") == "classic":
            button.click()
    files = []
    for i, colour in enumerate(("red", "green", "blue")):
        path = tmp_path / f"{i}.png"
        Image.new("RGBA", (60, 40), colour).save(path)
        files.append(str(path))
    panel = tab.panels["classic"]
    panel._add_files(files)
    app.processEvents()
    yield SimpleNamespace(window=window, tab=tab, panel=panel, canvas=tab.canvas, app=app)
    window.close()


def layers(panel):
    return [panel.images.item(i).data(LAYER_PLACEMENT) for i in range(panel.images.count())]


@pytest.mark.parametrize("collage", [False, True])
def test_oversized_portrait_can_be_rendered(editor, tmp_path, collage):
    panel = editor.panel
    other = panel._files()[0]
    portrait = tmp_path / "portrait.png"
    Image.new("RGB", (40, 60), "red").save(portrait)
    panel._clear_inputs()
    panel._add_files([str(portrait), other] if collage else [str(portrait)])
    panel._select_rows([0], 0)
    panel._edit_selection(lambda p: replace(p, width_mm=120, height_mm=180))

    assert panel.problems() == []
    assert panel._classic_placement(58)["layers"][0]["width_mm"] == 120


def test_mixed_accepts_picture_crossing_the_ring_edges(editor, monkeypatch):
    panel = editor.tab.panels["mixed"]
    geometry = SimpleNamespace(inner_mm=24, outer_mm=58, twist_deg_per_mm=0, usable_sectors=None)
    monkeypatch.setattr(panel.ctx.picker, "geometry", lambda: geometry)
    spec = editor.panel.picture_spec()
    placement = Placement(0, 0, 140, 140 * 2 / 3).to_dict()
    panel.pictures = [dict(spec, inputs=spec["inputs"][:1], placement=placement)]
    panel.include.setChecked(False)
    assert panel.problems() == []
    placement["x_mm"] = 140
    assert "no part lies inside" in panel.problems()[0]


def test_undo_redo_follow_every_edit(editor):
    panel = editor.panel
    assert panel.images.count() == 3
    panel._history(True)
    assert panel.images.count() == 0
    panel._history(False)
    assert panel.images.count() == 3
    before = layers(panel)
    panel._edit_selection(lambda p: replace(p, x_mm=p.x_mm + 5))
    assert layers(panel)[0].x_mm == pytest.approx(before[0].x_mm + 5)
    panel._history(True)
    assert layers(panel) == before
    panel._history(False)
    assert layers(panel)[0].x_mm == pytest.approx(before[0].x_mm + 5)


def test_wheel_zooms_under_the_mouse_middle_drag_pans_and_the_zoom_survives_resizing(editor):
    canvas, panel = editor.canvas, editor.panel
    whole = canvas.transform().m11()
    pos = at(canvas, 50, -30)                   # empty part of the disc
    view = canvas.viewport()
    wheel = QWheelEvent(QPointF(pos), QPointF(view.mapToGlobal(pos)), QPoint(), QPoint(0, 240), Qt.NoButton,
                        Qt.NoModifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(view, wheel)
    assert canvas.zoom == pytest.approx(1.15 ** 2)
    assert canvas.transform().m11() == pytest.approx(whole * 1.15 ** 2)
    assert (at(canvas, 50, -30) - pos).manhattanLength() <= 2      # the point stays under the mouse
    centre = canvas.mapToScene(view.rect().center())
    for kind, p in ((QEvent.MouseButtonPress, pos), (QEvent.MouseMove, pos + QPoint(40, 0)),
                    (QEvent.MouseButtonRelease, pos + QPoint(40, 0))):
        buttons = Qt.NoButton if kind == QEvent.MouseButtonRelease else Qt.MiddleButton
        QApplication.sendEvent(view, QMouseEvent(kind, QPointF(p), QPointF(view.mapToGlobal(p)), Qt.MiddleButton,
                                                 buttons, Qt.NoModifier))
    assert canvas.mapToScene(view.rect().center()).x() < centre.x() - 5
    editor.window.resize(1300, 900)
    editor.app.processEvents()
    assert canvas.zoom == pytest.approx(1.15 ** 2)
    zoomed = canvas.transform().m11()
    canvas.fit_disc()
    assert canvas.zoom == 1 and canvas.transform().m11() == pytest.approx(zoomed / 1.15 ** 2)
    first = layers(panel)
    panel._edit_selection(lambda p: replace(p, x_mm=p.x_mm + 5))
    editor.window.undo_action.trigger()         # Edit > Undo reaches the Classic pictures
    assert layers(panel) == first


def test_ctrl_click_selects_and_shift_drag_keeps_a_rail(editor):
    canvas, panel = editor.canvas, editor.panel
    first = layers(panel)
    view = canvas.viewport()
    QTest.mouseClick(view, Qt.LeftButton, Qt.NoModifier, at(canvas, first[0].x_mm, first[0].y_mm))
    QTest.mouseClick(view, Qt.LeftButton, Qt.ControlModifier, at(canvas, first[1].x_mm, first[1].y_mm))
    assert panel._selected_rows() == [0, 1]
    assert canvas.multi

    start = at(canvas, first[0].x_mm, first[0].y_mm)
    drag(canvas, start, start + offset(canvas, 40, 12), Qt.ShiftModifier)
    moved = layers(panel)
    assert moved[0].x_mm != pytest.approx(first[0].x_mm, abs=1)
    for before, after in zip(first[:2], moved[:2]):
        assert after.y_mm == pytest.approx(before.y_mm)
        assert after.x_mm - before.x_mm == pytest.approx(moved[0].x_mm - first[0].x_mm)
    assert moved[2] == first[2]

    panel._history(True)           # the whole drag is one step
    assert layers(panel) == first

    QTest.mouseClick(view, Qt.LeftButton, Qt.NoModifier, at(canvas, first[1].x_mm, first[1].y_mm))
    assert panel._selected_rows() == [1]       # a plain click on a group member narrows the selection to it
    assert layers(panel) == first


def test_arrow_keys_nudge_finely_and_undo_as_one_step(editor):
    canvas, panel = editor.canvas, editor.panel
    first = layers(panel)
    QTest.mouseClick(canvas.viewport(), Qt.LeftButton, Qt.NoModifier, at(canvas, first[2].x_mm, first[2].y_mm))
    QTest.keyClick(canvas, Qt.Key_Right)
    QTest.keyClick(canvas, Qt.Key_Up, Qt.ShiftModifier)
    QTest.keyClick(canvas, Qt.Key_Left, Qt.ControlModifier)
    moved = layers(panel)[2]
    assert moved.x_mm - first[2].x_mm == pytest.approx(0.2 - 0.05)
    assert moved.y_mm - first[2].y_mm == pytest.approx(2.0)
    assert layers(panel)[:2] == first[:2]
    panel._history(True)
    assert layers(panel) == first


def test_drag_invalidates_now_but_checks_only_the_latest_edit(editor, monkeypatch):
    canvas, panel, tab = editor.canvas, editor.panel, editor.tab
    before = layers(panel)
    panel._previewed = panel.state_key()
    tab.sim_view.set_pixmap(canvas._source)
    checks = []

    def problems():
        checks.append(panel.position.x_mm)
        return ["Not ready"]

    monkeypatch.setattr(panel, "problems", problems)
    canvas.gesture_started.emit()
    for x in range(1, 11):
        canvas.set_placement(replace(canvas.placement, x_mm=x), emit=True)
    assert not panel.checked() and tab.sim_view._pix is None
    assert not checks and layers(panel)[0].x_mm == 10
    canvas.gesture_finished.emit()
    assert checks == [10] and not tab.compute_btn.isEnabled()
    assert panel.history(True) and layers(panel) == before

    checks.clear()
    canvas.gesture_started.emit()
    canvas.set_placement(replace(canvas.placement, x_mm=17), emit=True)
    tab.compute()
    assert checks == [17] and not tab.busy()
    canvas.gesture_finished.emit()


def test_mixed_moves_save_once_per_drag_and_flush_nudges_on_mode_change(editor, monkeypatch):
    mixed, canvas = editor.tab.panels["mixed"], editor.canvas
    mixed.add_from(editor.panel)
    mixed.preview_key = mixed.state_key()
    writes = []
    save = mixed.save

    def record():
        writes.append(mixed.pictures[0]["placement"]["x_mm"])
        save()

    monkeypatch.setattr(mixed, "save", record)
    canvas.gesture_started.emit()
    for x in range(1, 6):
        canvas.set_placement(replace(canvas.placement, x_mm=x), emit=True)
    assert mixed.preview_key is None and not writes
    canvas.gesture_finished.emit()
    canvas.gesture_started.emit()
    canvas.gesture_finished.emit()
    assert writes == [5]
    for x in range(6, 10):
        canvas.set_placement(replace(canvas.placement, x_mm=x), emit=True)
    assert writes == [5]
    mixed.switch("classic")
    assert writes == [5, 9]
    assert json.loads(mixed.saved.read_text(encoding="utf-8"))["pictures"] == mixed.pictures


def test_hologram_drag_flushes_the_final_overlay_and_one_undo_step(editor, monkeypatch):
    editor.tab.panels["mixed"].switch("hologram")
    panel, canvas = editor.tab.panel(), editor.canvas
    panel.auto_size.setChecked(False)
    panel.auto_radius.setChecked(False)
    editor.app.processEvents()
    before = panel.radius.value()
    draws = []
    monkeypatch.setattr(panel, "_draw_mix", lambda info, size, radius: draws.append(radius))
    canvas.gesture_started.emit()
    for _ in range(5):
        canvas.set_placement(replace(canvas.placement, y_mm=canvas.placement.y_mm + 1), emit=True)
    assert panel.radius.value() == before + 5 and not draws
    canvas.gesture_finished.emit()
    assert draws == pytest.approx([before + 5])
    assert panel.history(True) and panel.radius.value() == before


def test_distribute_radially_puts_the_bottom_toward_the_centre(editor):
    panel = editor.panel
    panel._canvas_action("select_all")
    panel._arrange(radial=True)
    for p in layers(panel):
        bottom = (-math.sin(math.radians(p.rotation_deg)), -math.cos(math.radians(p.rotation_deg)))
        radius = math.hypot(p.x_mm, p.y_mm)
        assert radius > 10
        assert (p.x_mm * bottom[0] + p.y_mm * bottom[1]) / radius == pytest.approx(-1)
    assert sorted(round(p.rotation_deg) for p in layers(panel)) == [0, 120, 240]


def test_flips_reorder_duplicate_and_delete(editor):
    panel = editor.panel
    files = panel._files()
    panel._select_rows([0], 0)
    panel._refresh()
    panel._edit_selection(lambda p: replace(p, rotation_deg=30))
    panel._edit_selection(panel._flipped(True))
    flipped = layers(panel)[0]
    assert flipped.flip_h and not flipped.flip_v and flipped.rotation_deg == pytest.approx(330)
    assert flipped.to_dict()["flip_h"] is True and "flip_v" not in flipped.to_dict()
    assert "flip_h" not in replace(flipped, flip_h=False).to_dict()

    panel._reorder("front")
    assert panel._files() == files[1:] + files[:1]
    assert panel._selected_rows() == [2]
    panel._reorder("backward")
    assert panel._files() == [files[1], files[0], files[2]]

    panel._duplicate()
    assert panel.images.count() == 4 and panel._selected_rows() == [3]
    assert panel._files()[3] == files[0] and layers(panel)[3].flip_h
    panel._remove()
    assert panel.images.count() == 3
    panel._history(True)
    assert panel.images.count() == 4


def test_only_the_layer_list_can_describe_a_mirrored_picture(editor):
    panel = editor.panel
    entries = panel._entries()[:1]
    panel._load(entries, [0], 0)
    assert "layers" not in panel._classic_placement(58.0)
    panel._edit_selection(panel._flipped(False))
    assert panel._classic_placement(58.0)["layers"][0]["flip_v"] is True
    assert len(panel._classic_placement(58.0)["layers"]) == 1


def test_mixed_photo_edits_reach_preview_and_worker_spec(editor, tmp_path, monkeypatch):
    photo = tmp_path / "asymmetric.png"
    image = Image.new("RGBA", (20, 20), "white")
    image.paste("black", (0, 0, 10, 20))
    image.save(photo)
    mixed = MixedLayers()
    assert mixed.add_files([str(photo)]) == []
    assert mixed.ink.pixelColor(295, 533).red() == 0
    mixed._edit_photo(editor.panel._flipped(True))
    mixed.move(0, -40)
    assert mixed.spec()["photos"][0]["flip_h"] is True
    assert mixed.ink.pixelColor(295, 533).red() == 255
    reopened = MixedLayers()
    assert reopened.add_files([str(photo)], placements=mixed.spec()["photos"]) == []
    assert reopened.spec() == mixed.spec()
    mixed.duplicate()
    mixed._reorder("back")
    assert mixed.spec()["photos"][0]["x_mm"] == 3
    mixed.history(True)
    assert mixed.spec()["photos"][1]["x_mm"] == 3
    mixed.history(False)
    assert mixed.spec()["photos"][0]["x_mm"] == 3

    def edit_layout(dialog):
        canvas = dialog.findChild(DiscCanvas)
        canvas.selection_changed.emit([0, 1], 0)
        canvas.set_placement(replace(canvas.placement, x_mm=18), emit=True)
        canvas.others_moved.emit({1: replace(mixed.photos[1][2], x_mm=15)})
        return QDialog.Accepted

    monkeypatch.setattr(QDialog, "exec", edit_layout)
    mixed.edit_layout()
    assert [p["x_mm"] for p in mixed.spec()["photos"]] == [18, 15]
    mixed.history(True)
    assert [p["x_mm"] for p in mixed.spec()["photos"]] == [3, 0]


def test_mixed_photo_import_and_drag_render_once_without_losing_selection(editor, monkeypatch):
    mixed = MixedLayers()
    files = editor.panel._files()
    mixed.add_files(files[2:])
    render = mixed.render
    frames = []

    def draw():
        render()
        frames.append(mixed.spec())

    monkeypatch.setattr(mixed, "render", draw)
    assert not mixed.add_files(files[:2], bottom=True)
    assert [p["file"] for p in mixed.spec()["photos"]] == files
    assert len(frames) == 1 and mixed.list.currentRow() == 1
    mixed.tool.setCurrentIndex(0)
    mixed.list.setCurrentRow(0)
    assert mixed.current() == mixed.photos[0][2] and len(frames) == 1
    before = mixed.spec()
    mixed.begin_drag()
    for x in range(10):
        mixed.move(x, -40)
    assert mixed.spec()["photos"][0]["x_mm"] == 9 and len(frames) == 1
    mixed.end_drag()
    assert len(frames) == 2 and frames[-1] == mixed.spec()
    assert mixed.history(True) and mixed.spec() == before
    assert mixed.history(True) and len(mixed.photos) == 1


def test_sequence_and_mixed_share_scaled_source_but_not_stale_pixels(editor, tmp_path, monkeypatch):
    mixed = editor.tab.panels["mixed"]
    mixed.switch("color")
    panel = editor.tab.panel()
    file = tmp_path / "wide.png"
    Image.new("RGB", (2400, 600), "red").save(file)
    read = photo_tools.read_thumbnail
    decodes = []

    def count(reader):
        decodes.append(reader.fileName())
        return read(reader)

    monkeypatch.setattr(photo_tools, "read_thumbnail", count)
    assert panel.add_files([str(file)])
    panel._edit_selection(lambda p: replace(p, rotation_deg=90))
    pix = editor.canvas._source
    assert (pix.width(), pix.height()) == (300, 1200)
    assert editor.tab.target_view._pix.cacheKey() == pix.cacheKey()
    spec = panel.picture_spec()
    assert mixed.pixmap(spec).size() == pix.size() and len(decodes) == 1
    assert spec["inputs"] == [str(file)] and panel.position.height_mm == panel.position.width_mm / 4
    Image.new("RGB", (12, 3), "blue").save(file)
    assert mixed.pixmap(spec).toImage().pixelColor(0, 0).blue() == 255 and len(decodes) == 2


@pytest.mark.parametrize("mode", ["lenticular", "color"])
def test_frame_orientation_and_order_keep_shared_disc_placement(editor, tmp_path, monkeypatch, mode):
    tab = editor.tab
    next(button for button in tab.mode_group.buttons() if button.property("mode") == mode).click()
    panel = tab.panel()
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    im = Image.new("RGBA", (3, 2), "white")
    im.putpixel((0, 0), (255, 0, 0, 255))
    im.save(a)
    im.save(b)
    panel.add_files([str(a), str(b)])
    shared = panel.position
    panel._edit_selection(panel._flipped(True))
    panel._edit_selection(lambda p: replace(p, rotation_deg=90))
    panel._reorder("forward")
    assert panel._files() == [str(b), str(a)]
    assert panel.position == shared
    panel._history(True)
    assert panel._files() == [str(a), str(b)]
    panel._history(False)
    assert panel._files() == [str(b), str(a)]
    monkeypatch.setattr(tab.picker, "geometry", lambda: SimpleNamespace(to_dict=lambda: {}))
    monkeypatch.setattr(tab.picker, "calibration", lambda: SimpleNamespace(id="test"))
    panel._command(tmp_path, "job", True)
    request = json.loads((tmp_path / "job.request.json").read_text(encoding="utf-8"))
    assert request["placement"] == shared.to_dict()
    untouched, transformed = edited_inputs(request["inputs"], request["input_transforms"], tmp_path)
    assert untouched == str(b)
    with Image.open(transformed) as edited:
        assert edited.size == (2, 3) and edited.getpixel((1, 2)) == (255, 0, 0, 255)
    pixmap = panel._frame_pixmap(panel.images.currentItem()).toImage()
    assert pixmap.pixelColor(1, 2).getRgb() == (255, 0, 0, 255)


def test_rotation_guides_exist_only_while_the_handle_is_held(editor):
    canvas, panel = editor.canvas, editor.panel
    first = layers(panel)[0]
    QTest.mouseClick(canvas.viewport(), Qt.LeftButton, Qt.NoModifier, at(canvas, first.x_mm, first.y_mm))
    assert not canvas._guides
    start = canvas.mapFromScene(canvas.rotation_handle.scenePos())
    mouse(canvas, QEvent.MouseButtonPress, start)
    assert len(canvas._guides) >= 5          # four lines and the angle label
    mouse(canvas, QEvent.MouseMove, start + offset(canvas, 8, 0))
    assert len(canvas._guides) >= 5
    mouse(canvas, QEvent.MouseButtonRelease, start)
    assert not canvas._guides
    assert layers(panel)[0].rotation_deg != 0


def test_resizing_snaps_to_a_neighbours_edge_and_draws_a_guide(editor):
    canvas, panel = editor.canvas, editor.panel
    entries = panel._entries()[:2]
    a = Placement(-30, 0, 30, 20)
    b = Placement(10, 0, 30, 20)
    panel._load([(entries[0][0], entries[0][1], a), (entries[1][0], entries[1][1], b)], [0], 0)
    editor.app.processEvents()
    handle = next(h for h in canvas.handles if h.corner == (1, 1))
    start = canvas.mapFromScene(handle.scenePos())
    mouse(canvas, QEvent.MouseButtonPress, start)
    # the right edge would reach x = -5 (b's left edge) at 1.333 times the size, a drag of 10 mm by 6.67 mm; stop
    # a little short of it
    mouse(canvas, QEvent.MouseMove, start + offset(canvas, 9.6, 6.4))
    placement = canvas.placement
    assert placement.x_mm + placement.width_mm / 2 == pytest.approx(-5, abs=0.02)
    assert any(line.pen().color().name() == "#ff5ccf" for line in canvas._guides)
    mouse(canvas, QEvent.MouseButtonRelease, start)
    assert not canvas._guides


def test_image_list_fills_the_free_height_and_follows_the_window(editor):
    tab, panel = editor.tab, editor.panel
    list_widget = panel.images

    def gap():
        return tab.place_box.geometry().top() - tab.stack.geometry().bottom()

    editor.window.resize(1500, 1000)
    editor.app.processEvents()
    small = list_widget.height()
    assert 0 < gap() <= 12
    editor.window.resize(1500, 1300)
    editor.app.processEvents()
    assert list_widget.height() > small + 100
    assert 0 < gap() <= 12
    editor.window.resize(1500, 760)
    editor.app.processEvents()
    assert list_widget.height() >= 110

    for button in tab.mode_group.buttons():
        if button.property("mode") == "hologram":
            button.click()
    editor.app.processEvents()
    assert tab.stack.sizePolicy().verticalPolicy() == QSizePolicy.Maximum
