import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, Qt
from PySide6.QtGui import QMouseEvent, QVector3D
from PySide6.QtTest import QTest
import pytest
import trimesh

from discholo.model_mesh import load_mesh
from discholo.ui.scene_editor import QApplication, QFileDialog, SceneEditor


@pytest.fixture
def editor():
    app = QApplication.instance() or QApplication([])
    widget = SceneEditor()
    yield widget
    widget.clear()
    widget.close()
    app.processEvents()


def triangle(colour):
    texture = trimesh.visual.TextureVisuals(uv=[[.25, .75], [.25, .25], [.75, .75]],
                                            image=Image.new("RGB", (4, 4), colour))
    return trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]],
                           visual=texture, process=False)


def test_embedded_maps_keep_surface_assignments_and_node_transforms(editor, tmp_path):
    scene = trimesh.Scene()
    for i, colour in enumerate(("red", "blue")):
        scene.add_geometry(triangle(colour), transform=trimesh.transformations.translation_matrix([3*i, 0, 0]))
    path = tmp_path / "pair.glb"
    scene.export(path)
    assert editor.add_files([path], interactive=False) == []
    model = editor.current()
    assert model.texture == "model"
    xml = ET.parse(editor.export(tmp_path, "pair", "patch"))
    assert len(xml.findall("shape")) == 2
    for surface, shape in zip(model.surfaces(), xml.findall("shape")):
        left = model.raw[surface.vertices, 0].min()
        assert left in (0, 3)
        texture = tmp_path / shape.find(".//texture/string").get("value")
        with Image.open(texture) as im:
            assert im.getpixel((1, 1)) == ((255, 0, 0) if left == 0 else (0, 0, 255))


def test_glb_with_uv_but_no_material_keeps_authored_mapping(tmp_path):
    def remove_material(header):
        del header["meshes"][0]["primitives"][0]["material"]
        del header["materials"]

    path = tmp_path / "unpainted.glb"
    path.write_bytes(trimesh.exchange.gltf.export_glb(triangle("white"), tree_postprocessor=remove_material))
    mesh = load_mesh(path)
    assert mesh.surfaces[0].image is None and not mesh.planar_uv
    np.testing.assert_allclose(mesh.uv, [[.25, .25], [.25, .75], [.75, .25]])


def test_external_image_is_per_model_survives_reload_and_exports_oriented(editor, tmp_path, monkeypatch):
    obj = tmp_path / "panel.obj"
    obj.write_text("v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nf 1 2 3\nf 1 3 4\n")
    png = tmp_path / "red over blue.png"
    image = Image.new("RGB", (16, 16), "blue")
    image.paste("red", (0, 0, 16, 8))
    image.save(png)
    assert editor.add_files([obj, obj], interactive=False) == []
    assert editor.current().mesh.planar_uv
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(png), ""))
    editor._texture_changed(2)
    state = editor.state()
    del state["models"][0]["texture"]  # flat-colour arrangement written by an older editor
    assert editor.load_state(state) == []
    assert [m.texture for m in editor.models] == [None, str(png)]
    xml = ET.parse(editor.export(tmp_path, "panels", "window"))
    solid, textured = xml.findall("shape")
    assert solid.find(".//rgb") is not None
    with Image.open(tmp_path / textured.find(".//texture/string").get("value")) as exported:
        assert np.array_equal(exported, image)
    ply = (tmp_path / textured.find("string").get("value")).read_bytes()
    header, data = ply.split(b"end_header\n", 1)
    assert b"property float u\nproperty float v\n" in header
    verts = np.frombuffer(data, dtype="<f4", count=4*5).reshape(-1, 5)
    np.testing.assert_allclose(verts[verts[:, 1].argmax(), 4], 0)  # upper edge samples red, not blue
    np.testing.assert_allclose(verts[verts[:, 1].argmin(), 4], 1)
    png.rename(tmp_path / "moved.png")
    errors = editor.load_state(state)
    assert len(errors) == 1 and str(png) in errors[0]
    assert editor.current().texture is None and editor.current().mesh.planar_uv


def show_editor(editor):
    editor.show()
    editor.activateWindow()
    assert QTest.qWaitForWindowActive(editor)


@pytest.fixture
def panel_obj(tmp_path):
    path = tmp_path / "panel.obj"
    path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    return path


def test_scene_shortcuts_undo_model_and_lighting_edits(editor, panel_obj):
    assert editor.add_files([panel_obj, panel_obj], interactive=False) == []
    show_editor(editor)
    editor.select(0)
    original = editor.state()
    editor.x.setFocus()
    editor.x.selectAll()
    QTest.keyClicks(editor.x, "12")
    QTest.keyClick(editor.x, Qt.Key_Z, Qt.ControlModifier)
    assert editor.state() == original and editor.x.cleanText() != "12"
    editor.x.selectAll()
    QTest.keyClicks(editor.x, "12")
    QTest.keyClick(editor.x, Qt.Key_Return)
    assert editor.current().x == 12
    QTest.keyClick(editor.x, Qt.Key_Z, Qt.ControlModifier)
    assert editor.state() == original and editor.x.value() == 0
    QTest.keyClick(editor.x, Qt.Key_Y, Qt.ControlModifier)
    assert editor.current().x == editor.x.value() == 12

    editor.ambient.setFocus()
    editor.ambient.setValue(0.5)
    QTest.keyClick(editor.ambient, Qt.Key_Z, Qt.ControlModifier)
    assert editor.ambient.value() == 0.12

    editor.remove_btn.click()
    editor.list.setFocus()
    QTest.keyClick(editor.list, Qt.Key_Y, Qt.ControlModifier)
    assert editor.list.count() == 1 and editor.ambient.value() == 0.12
    QTest.keyClick(editor.list, Qt.Key_Z, Qt.ControlModifier)
    assert editor.list.currentRow() == 0 and editor.current().x == 12

    assert editor.load_state(original) == []
    QTest.keyClick(editor.list, Qt.Key_Z, Qt.ControlModifier)
    assert editor.state() == original


def test_photo_and_model_shortcuts_keep_separate_history(editor, panel_obj, tmp_path):
    png = tmp_path / "photo.png"
    Image.new("RGB", (4, 4), "red").save(png)
    assert editor.add_files([panel_obj, png], interactive=False) == []
    show_editor(editor)

    editor.layers.list.setFocus()
    QTest.keyClick(editor.layers.list, Qt.Key_Z, Qt.ControlModifier)
    assert not editor.layers.photos and len(editor.models) == 1
    photo_view = editor.view if editor.view is not None else editor.layers.list
    photo_view.setFocus()
    QTest.keyClick(photo_view, Qt.Key_Y, Qt.ControlModifier)
    assert len(editor.layers.photos) == 1

    editor.list.setFocus()
    QTest.keyClick(editor.list, Qt.Key_Z, Qt.ControlModifier)
    assert not editor.models and len(editor.layers.photos) == 1
    QTest.keyClick(editor.list, Qt.Key_Y, Qt.ControlModifier)
    assert editor.list.currentRow() == 0 and len(editor.models) == 1


def test_photo_batch_updates_texture_once_and_keeps_the_last_import_selected(editor, panel_obj, tmp_path):
    photo = tmp_path / "photo.png"
    Image.new("RGB", (12, 6), "red").save(photo)
    frames = []
    editor.photos_changed.connect(lambda: frames.append(editor.layers.ink.cacheKey()))
    assert not editor.add_files([photo, photo, panel_obj], interactive=False)
    assert len(frames) == 1 and editor.list.selectedItems() and not editor.layers.list.selectedItems()
    assert not editor.add_files([panel_obj, photo, photo], interactive=False)
    assert len(frames) == 2 and editor.layers.list.currentRow() == 3
    assert editor.layers.list.selectedItems() and not editor.list.selectedItems()
    assert editor.layers.history(True) and len(editor.layers.photos) == 2


def test_model_drag_flushes_latest_pose_without_painting_a_gl_frame(editor, panel_obj, monkeypatch):
    view = editor.view
    if view is None:
        pytest.skip("The 3D viewport is unavailable")
    assert not editor.add_files([panel_obj], interactive=False)
    monkeypatch.setattr(editor, "pick", lambda *args, **kwargs: 0)
    sync = editor.model_moved
    updates = []

    def moved(model):
        updates.append(model.yaw)
        sync(model)

    def mouse(kind, x):
        pos = QPointF(x, 20)
        buttons = Qt.NoButton if kind == QEvent.MouseButtonRelease else Qt.LeftButton
        QApplication.sendEvent(view, QMouseEvent(kind, pos, pos, Qt.LeftButton, buttons, Qt.ControlModifier))

    monkeypatch.setattr(editor, "model_moved", moved)
    mouse(QEvent.MouseButtonPress, 20)
    for x in range(21, 41):
        mouse(QEvent.MouseMove, x)
    assert editor.current().yaw == 10 and not updates
    mouse(QEvent.MouseButtonRelease, 40)
    assert updates == [10] and editor.yaw.value() == 10
    editor._history(True)
    assert editor.current().yaw == 0


def test_scene_drag_only_edits_the_selected_layer(editor, panel_obj, tmp_path):
    view = editor.view
    if view is None:
        pytest.skip("The 3D viewport is unavailable")
    photo = tmp_path / "red.png"
    Image.new("RGBA", (32, 16), (255, 0, 0, 128)).save(photo)
    editor.resize(1060, 840)
    assert editor.add_files([panel_obj, panel_obj, photo, photo], interactive=False, centre=(0, 40)) == []
    layers = editor.layers
    editor.select(1)
    editor.x.setValue(0)
    editor.depth.setValue(-10)
    show_editor(editor)
    assert layers.photos[0][1].pixelColor(0, 0).getRgb() == (255, 0, 0, 128)
    assert editor.list.isVisible() and layers.list.isVisible()
    assert editor.list.mapTo(editor, editor.list.rect().topRight()).x() < \
        layers.list.mapTo(editor, layers.list.rect().topLeft()).x()

    def choose(widget, row):
        QTest.mouseClick(widget.viewport(), Qt.LeftButton, pos=widget.visualItemRect(widget.item(row)).center())

    def drag(start, end):
        QTest.mousePress(view, Qt.LeftButton, pos=start)
        QTest.mouseMove(view, end)
        QTest.mouseRelease(view, Qt.LeftButton, pos=end)

    choose(layers.list, 0)
    assert not editor.list.selectedItems() and not editor.box_item.visible()
    models = [m.to_json() for m in editor.models]
    original = layers.spec()
    start = view._project(0, 40).toPoint()
    assert editor.pick(*view.ray(QPointF(start))) == 1
    drag(start, start + QPoint(20, 0))
    assert layers.photos[0][2].x_mm > 0 and layers.photos[1][2].x_mm == 0
    assert [m.to_json() for m in editor.models] == models
    assert layers.history(True) and layers.spec() == original

    choose(editor.list, 0)
    assert not layers.list.selectedItems() and editor.box_item.visible()
    drag(start, start + QPoint(20, 0))
    assert editor.models[0].x > 0 and editor.models[1].x == 0 and layers.spec() == original
    choose(layers.list, 0)  # same row as before: reselect even though the row index didn't change
    assert layers.current() is not None and not editor.list.selectedItems()


def test_3d_photo_handles_keep_opposite_corner_and_rotate(editor, tmp_path):
    view = editor.view
    if view is None:
        pytest.skip("The 3D viewport is unavailable")
    photo = tmp_path / "photo.png"
    Image.new("RGB", (32, 16), "red").save(photo)
    editor.resize(1060, 840)
    assert editor.add_files([photo], interactive=False) == []
    layers = editor.layers
    layers.fields[3].setValue(30)
    show_editor(editor)
    p = layers.current()
    corners, knob = view._photo_handles(p)
    start = corners[2].toPoint()
    end = (corners[2] + (corners[2] - corners[0]) * 0.2).toPoint()
    QTest.mousePress(view, Qt.LeftButton, pos=start)
    QTest.mouseMove(view, (start + end) / 2)
    QTest.mouseMove(view, end)
    QTest.mouseRelease(view, Qt.LeftButton, pos=end)
    resized = layers.current()
    assert resized.width_mm > p.width_mm and resized.height_mm == pytest.approx(resized.width_mm / 2)
    assert resized.corners()[0] == pytest.approx(p.corners()[0])
    assert layers.history(True) and layers.current() == p
    end = view._project(p.x_mm + 12, p.y_mm).toPoint()
    QTest.mousePress(view, Qt.LeftButton, pos=knob.toPoint())
    QTest.mouseMove(view, end)
    QTest.mouseRelease(view, Qt.LeftButton, pos=end)
    assert layers.current().rotation_deg == 90 and layers.current().x_mm == p.x_mm
    assert layers.history(True) and layers.current() == p


def test_model_drag_is_one_undo_step(editor, panel_obj):
    view = editor.view
    if view is None:
        pytest.skip("The 3D viewport is unavailable")
    assert editor.add_files([panel_obj], interactive=False) == []
    show_editor(editor)
    view.setFocus()
    m = editor.current()
    viewport = QRect(0, 0, view.width(), view.height())
    rect = viewport.getRect()
    p = QVector3D(m.x, m.depth, m.y).project(view.viewMatrix(), view.projectionMatrix(rect, rect), viewport)
    start = QPoint(round(p.x()), round(view.height() - p.y()))
    assert editor.pick(*view.ray(QPointF(start))) == 0
    end = start + QPoint(40, 20)
    QTest.mousePress(view, Qt.LeftButton, Qt.ControlModifier, start)
    QTest.mouseMove(view, start + QPoint(20, 10))
    QTest.mouseMove(view, end)
    QTest.mouseRelease(view, Qt.LeftButton, Qt.ControlModifier, end)
    turned = (m.yaw, m.pitch)
    assert turned == (20, -10)

    QTest.keyClick(view, Qt.Key_Z, Qt.ControlModifier)
    assert len(editor.models) == 1 and (editor.yaw.value(), editor.pitch.value()) == (0, 0)
    QTest.keyClick(view, Qt.Key_Y, Qt.ControlModifier)
    assert (editor.current().yaw, editor.current().pitch) == turned
