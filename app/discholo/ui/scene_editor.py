"""The 3D scene editor of path-traced holograms.

Models (OBJ, PLY, STL, GLB) are arranged around the reference disc and written as a Mitsuba scene for the hologram
engine. Surfaces are diffuse, using an imported base-colour image, a user-supplied image or a flat colour.

The editor's frame, in mm: X to the viewer's right, Y away from the viewer (depth behind the disc; the disc is the
plane Y = 0, seen from its recorded side), Z up; the hub is at the origin and the viewer's eye at (0, -E, 0), E the
viewing distance. The engine's design coordinates are (x, y, depth) = (X, Z, Y).

Export: metres, the scene's camera at the eye looking along +z, up +y; world x = -X (Mitsuba's +x is the left of the
picture), world y = Z, world z = E + Y. The geometry is written already placed, one binary PLY per surface, next to the
scene. A whole-disc window keeps this true scale; a patch is re-fitted by the engine (only the arrangement as seen
from the eye matters), so for a patch the arrangement is first centred on the line of sight.
"""
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeyEvent, QKeySequence, QMatrix4x4, QPainter, QPen, QPolygonF, QShortcut, QVector3D
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QColorDialog, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QLabel, QListWidget, QMessageBox, QPushButton,
                               QScrollArea, QSplitter, QVBoxLayout, QWidget)

from .widgets import show_tutorial
from .disc_canvas import DiscCanvas, drag_photo_handle
from .mixed_layers import MixedLayers, PHOTO_TYPES
from ..model_mesh import Surface, load_mesh, read_texture

try:
    import pyqtgraph.opengl as gl
    from pyqtgraph.opengl import shaders as gl_shaders
    GL_ERROR = None
except Exception as e:                                             # noqa: BLE001 - the editor works without its view
    gl = None
    GL_ERROR = str(e) or type(e).__name__

_REVISIONS = itertools.count(1)      # SceneEditor.revision: a new number for every change of a scene


def _headlight_shader(textured=False):
    """Two-sided light from just above-left of the camera (pyqtgraph's 'shaded' lights faces from behind)."""
    vertex = """
        uniform mat4 u_mvp;
        uniform mat3 u_normal;
        attribute vec4 a_position;
        attribute vec3 a_normal;
        attribute vec4 a_color;
        varying vec4 v_color;
        varying vec3 v_normal;
        void main() {
            v_normal = normalize(u_normal * a_normal);
            v_color = a_color;
            gl_Position = u_mvp * a_position;
        }
    """
    fragment = """
        #ifdef GL_ES
        precision mediump float;
        #endif
        varying vec4 v_color;
        varying vec3 v_normal;
        uniform sampler2D u_texture;
        void main() {
            float p = abs(dot(normalize(v_normal), normalize(vec3(-0.35, 0.45, 1.0))));
            vec3 rgb = BASE_COLOUR * (0.25 + 0.8 * p);
            gl_FragColor = vec4(rgb, 1.0);
        }
    """.replace("BASE_COLOUR", "texture2D(u_texture, v_color.xy).rgb" if textured else "v_color.rgb")
    name = "discholo_headlight_texture" if textured else "discholo_headlight"
    return gl_shaders.ShaderProgram.names.get(name) or gl_shaders.ShaderProgram(
        name, [gl_shaders.VertexShader(vertex), gl_shaders.FragmentShader(fragment)])

SUFFIXES = (".obj", ".ply", ".stl", ".glb")
MODEL_FILTER = "3D models (*.obj *.ply *.stl *.glb)"
SCENE_FILTER = "Scene arrangement (*.scene.json)"
FORMAT = "DiscImageRealHolo 3D scene"
DISC_RADIUS_MM = 60.0
HOLE_RADIUS_MM = 7.5
WINDOW_HALF_FIELD_MM = 62.0         # the sensor's field at the disc, as build_window_scene.camera_and_lights
UP_AXES = [("y", "Y up (glTF, most OBJ and PLY files)"), ("z", "Z up (most STL and CAD files)")]
PALETTE = [(0.85, 0.85, 0.85), (0.92, 0.72, 0.55), (0.65, 0.78, 0.92), (0.85, 0.65, 0.85), (0.7, 0.9, 0.7)]


def to_editor_axes(v, up):
    """File coordinates in the editor's axes. Y up: x right, y up, z towards the viewer (glTF's convention).
    Z up: x right, y away from the viewer, z up."""
    if up == "y":
        return np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)
    return np.array(v, dtype=np.float64)


def rotation(yaw, pitch, roll):
    """A model's turn, degrees: roll about the line of sight (positive: counter-clockwise for the viewer), then pitch
    about the horizontal (positive: its front looks up), then yaw about the vertical (positive: its front turns to the
    viewer's right)."""
    def rz(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def rx(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    def ry(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    return rz(math.radians(yaw)) @ rx(math.radians(-pitch)) @ ry(math.radians(-roll))


def write_ply(path, vertices, faces, uv=None):
    """A binary little-endian PLY of triangles."""
    v = np.ascontiguousarray(vertices if uv is None else np.column_stack((vertices, uv)), dtype="<f4")
    f = np.empty(len(faces), dtype=[("n", "u1"), ("i", "<i4", (3,))])
    f["n"] = 3
    f["i"] = faces
    uv_header = "property float u\nproperty float v\n" if uv is not None else ""
    header = ("ply\nformat binary_little_endian 1.0\ncomment DiscImageRealHolo scene editor\n"
              f"element vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\n"
              f"{uv_header}element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n")
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(v.tobytes())
        fh.write(f.tobytes())


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


class Model:
    """One model of the scene: its file's triangles at unit size (the longest side of the bounding box 1, centred)
    and where it stands: centre (x, y) on the disc and depth behind it, mm; turns, degrees; size, mm."""

    def __init__(self, path, mesh, name=None, up=None):
        self.path = str(Path(path).resolve())
        self.name = name or Path(path).stem
        self.mesh = mesh
        self.raw, self.faces = mesh.vertices, mesh.faces
        self.has_texture = any(s.image is not None for s in mesh.surfaces)
        self.texture = "model" if self.has_texture else None
        self.external_image = None
        self.up = up or ("z" if Path(path).suffix.lower() == ".stl" else "y")
        self.x, self.y, self.depth = 0.0, 40.0, 25.0
        self.yaw = self.pitch = self.roll = 0.0
        self.size = 30.0
        self.colour = PALETTE[0]
        self._unit()

    def _unit(self):
        v = to_editor_axes(self.raw, self.up)
        lo, hi = v.min(0), v.max(0)
        self.unit = (v - 0.5 * (lo + hi)) / float((hi - lo).max())
        self.lo, self.hi = self.unit.min(0), self.unit.max(0)
        keep = min(len(self.unit), 4000)
        sel = np.random.default_rng(0).choice(len(self.unit), keep, replace=False)
        self.samples = np.concatenate([self.unit[sel], self.unit[self.unit.argmin(0)], self.unit[self.unit.argmax(0)]])

    def set_up(self, up):
        self.up = up
        self._unit()

    def matrix(self):
        """4 x 4: unit model -> editor frame, mm."""
        m = np.eye(4)
        m[:3, :3] = rotation(self.yaw, self.pitch, self.roll) * self.size
        m[:3, 3] = (self.x, self.depth, self.y)
        return m

    def transform(self, p):
        m = self.matrix()
        return p @ m[:3, :3].T + m[:3, 3]

    def points(self):
        """Sample points of the placed model, editor frame (mm)."""
        return self.transform(self.samples)

    def corners(self):
        lo, hi = self.lo, self.hi
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        return self.transform(c)

    def set_texture(self, source):
        image = None
        if source == "model" and not self.has_texture:
            raise ValueError(f"{self.name}: no model texture was found.")
        if source is not None and source != "model":
            source = str(Path(source).resolve())
            image = read_texture(source)
        self.texture, self.external_image = source, image

    def surfaces(self):
        if self.texture == "model":
            return self.mesh.surfaces
        return [Surface(slice(None), self.faces, self.external_image)]

    def to_json(self):
        return {"file": self.path, "name": self.name, "up": self.up, "centre_mm": [self.x, self.y],
                "depth_mm": self.depth, "yaw_deg": self.yaw, "pitch_deg": self.pitch, "roll_deg": self.roll,
                "size_mm": self.size, "colour": list(self.colour), "texture": self.texture}

    def set_from(self, d):
        self.name = d.get("name", self.name)
        if d.get("up", self.up) != self.up:
            self.set_up(d["up"])
        self.x, self.y = (float(v) for v in d.get("centre_mm", (self.x, self.y)))
        self.depth = float(d.get("depth_mm", self.depth))
        self.yaw, self.pitch, self.roll = (float(d.get(k, 0.0)) for k in ("yaw_deg", "pitch_deg", "roll_deg"))
        self.size = float(d.get("size_mm", self.size))
        self.colour = tuple(float(c) for c in d.get("colour", self.colour))


def _qmatrix(m):
    return QMatrix4x4(*(float(v) for v in np.asarray(m).ravel()))


def _circle(r, y=0.0, n=128):
    t = np.linspace(0.0, 2.0 * math.pi, n + 1)
    return np.stack([r * np.cos(t), np.full_like(t, y), r * np.sin(t)], axis=1)


def _plane_hit(o, d, point, normal):
    den = float(np.dot(d, normal))
    if abs(den) < 1e-9:
        return None
    return o + d * (float(np.dot(point - o, normal)) / den)


if gl is not None:
    class _TextureItem(gl.GLMeshItem):
        def __init__(self, image, uv, **kwargs):
            # GLMeshItem streams four floats per vertex for a_color; our shader reads its first two as UV.
            super().__init__(vertexColors=np.pad(uv, ((0, 0), (0, 2))), shader=_headlight_shader(True), **kwargs)
            self.image = image
            self.texture = None

        def paint(self):
            from PySide6.QtOpenGL import QOpenGLTexture
            if self.texture is None:
                preview = self.image.copy()
                preview.thumbnail((2048, 2048))
                self.texture = QOpenGLTexture(preview.convert("RGBA").toqimage())
                self.texture.setWrapMode(QOpenGLTexture.Repeat)
                self.texture.setMinMagFilters(QOpenGLTexture.LinearMipMapLinear, QOpenGLTexture.Linear)
            self.texture.bind(0)
            try:
                super().paint()
            finally:
                self.texture.release(0)

    class _View(gl.GLViewWidget):
        """The live 3D view: orbit with the left button on empty space, pan with the right button, zoom with the
        wheel; drag a model to move it, Shift+drag to change its depth, Ctrl+drag to turn it, Shift+wheel to scale."""

        def __init__(self, editor):
            super().__init__()
            self.editor = editor
            self.drag = None
            self._drag_timer = QTimer(self)
            self._drag_timer.setSingleShot(True)
            self._drag_timer.setInterval(33)
            self._drag_timer.timeout.connect(self._sync_drag)
            self.press = None
            self.setBackgroundColor(QColor(22, 22, 26))
            self.setMinimumSize(320, 260)

        def _np(self, v):
            return np.array([v.x(), v.y(), v.z()], dtype=np.float64)

        def ray(self, pos):
            w, h = max(self.width(), 1), max(self.height(), 1)
            vp = (0, 0, w, h)
            p = np.array(self.projectionMatrix(vp, vp).copyDataTo()).reshape(4, 4)
            v = np.array(self.viewMatrix().copyDataTo()).reshape(4, 4)
            inv = np.linalg.inv(p @ v)
            nx, ny = 2.0 * pos.x() / w - 1.0, 1.0 - 2.0 * pos.y() / h
            a, b = inv @ np.array([nx, ny, -1.0, 1.0]), inv @ np.array([nx, ny, 1.0, 1.0])
            a, b = a[:3] / a[3], b[:3] / b[3]
            d = b - a
            return a, d / np.linalg.norm(d)

        def forward(self):
            f = self._np(self.opts["center"]) - self._np(self.cameraPosition())
            return f / max(np.linalg.norm(f), 1e-12)

        def _project(self, x, y):
            rect = self.rect()
            vp = rect.getRect()
            v = QVector3D(x, 0, y).project(self.viewMatrix(), self.projectionMatrix(vp, vp), rect)
            return QPointF(v.x(), rect.height() - v.y())

        def _photo_handles(self, p):
            corners = [self._project(x, y) for x, y in p.corners()]
            a = math.radians(p.rotation_deg)
            r = p.height_mm / 2 + 6
            knob = self._project(p.x_mm + r * math.sin(a), p.y_mm + r * math.cos(a))
            return corners, knob

        def paintGL(self):
            super().paintGL()
            layers = self.editor.layers
            p = layers.current()
            if p is None or layers.isHidden():
                return
            # Paint in screen space so the handles stay legible above meshes and at any zoom.
            corners, knob = self._photo_handles(p)
            with QPainter(self) as painter:
                painter.setRenderHint(QPainter.Antialiasing)
                color = "#ff6b5e" if p.outside_ring(*layers.ring) else "#ffcc66"
                painter.setPen(QPen(QColor(color), 1.5, Qt.DashLine))
                painter.drawPolygon(QPolygonF(corners))
                painter.setPen(QPen(QColor("#76b9ff"), 1.5))
                painter.drawLine((corners[2] + corners[3]) / 2, knob)
                if self.drag and self.drag["mode"] == "photo":
                    lines = self.drag["guides"]
                    if self.drag["handle"] is None:
                        lines = DiscCanvas.rotation_lines(p, p.rotation_deg)
                        painter.setPen(QColor("#ffcc66"))
                        painter.drawText(self._project(p.x_mm, p.y_mm) + QPointF(8, 16), f"{p.rotation_deg:.1f}\u00b0")
                    for x0, y0, x1, y1, color, width, dashed in lines:
                        painter.setPen(QPen(QColor(color), width, Qt.DashLine if dashed else Qt.SolidLine))
                        painter.drawLine(self._project(x0, -y0), self._project(x1, -y1))
                painter.setPen(QPen(QColor("#101318"), 1))
                painter.setBrush(QColor("#ffcc66"))
                for point in corners:
                    painter.drawRect(QRectF(point.x() - 5, point.y() - 5, 10, 10))
                painter.setBrush(QColor("#76b9ff"))
                painter.drawEllipse(knob, 5, 5)

        def mousePressEvent(self, ev):
            if self.drag is not None:
                return
            super().mousePressEvent(ev)
            self.press = ev.position()
            self.drag = None
            if ev.button() != Qt.LeftButton:
                return
            o, d = self.ray(ev.position())
            layers = self.editor.layers
            if not layers.isHidden() and layers.tool.currentIndex() != 0:
                hit = _plane_hit(o, d, np.zeros(3), np.array([0., 1., 0.]))
                if hit is None:
                    return
                x, y = hit[0], hit[2]
                if layers.tool.currentIndex() == 1:
                    p = layers.current()
                    if p is None:
                        return
                    corners, knob = self._photo_handles(p)
                    handles = [(-1, 1), (1, 1), (1, -1), (-1, -1), None]
                    distances = [(point - self.press).manhattanLength() for point in [*corners, knob]]
                    closest = min(range(len(distances)), key=distances.__getitem__)
                    handle = handles[closest] if distances[closest] <= 10 else "move"
                    if handle == "move" and not layers.hit(x, y):
                        return
                    layers.begin_drag()
                    self.drag = {"mode": "photo", "handle": handle, "start": p, "press": QPointF(x, -y),
                                 "guides": [], "row": layers.list.currentRow()}
                    self.update()
                elif layers.box:
                    x0, x1, y0, y1 = layers.box
                    if x0 <= x <= x1 and y0 <= y <= y1:
                        self.drag = {"mode": "patch", "last_y": y, "y": y}
                        self.editor.patch_drag_started.emit()
                return
            i = self.editor.pick(o, d, selected_only=True)
            if i is None:
                return
            m = self.editor.models[i]
            mods = ev.modifiers()
            mode = "rotate" if mods & Qt.ControlModifier else "depth" if mods & Qt.ShiftModifier else "move"
            centre = np.array([m.x, m.depth, m.y])
            normal = self.forward()
            self.drag = {"mode": mode, "model": m, "start": (m.x, m.y, m.depth, m.yaw, m.pitch), "normal": normal,
                         "centre": centre, "hit": _plane_hit(o, d, centre, normal),
                         "px": self.pixelSize(QVector3D(*centre)), "moved": False, "before": self.editor._snapshot()}

        def _drag_photo(self, g, pos, modifiers):
            layers = self.editor.layers
            if layers.list.currentRow() != g["row"] or layers.current() is None:
                return
            p = g["start"]
            if g["handle"] == "move":
                delta = pos - g["press"]
                if modifiers & Qt.ShiftModifier:
                    if abs(delta.x()) >= abs(delta.y()):
                        delta.setY(0)
                    else:
                        delta.setX(0)
                layers.move(p.x_mm + delta.x(), p.y_mm - delta.y())
                return
            g["guides"].clear()
            others = [v[2] for i, v in enumerate(layers.photos) if i != g["row"]]
            px = self.pixelSize(QVector3D(p.x_mm, 0, p.y_mm))
            placed = drag_photo_handle(p, g["handle"], g["press"], pos, modifiers, others=others,
                                       px_per_mm=1 / max(px, 1e-6),
                                       guide=lambda *line: g["guides"].append((*line, False)))
            layers.set_placement(placed)

        def mouseMoveEvent(self, ev):
            if self.drag is None:
                if ev.buttons() == Qt.RightButton:
                    pos = ev.position()
                    diff = pos - self.mousePos
                    self.mousePos = pos
                    self.pan(diff.x(), diff.y(), 0, relative="view")
                    return
                return super().mouseMoveEvent(ev)
            g = self.drag
            if g["mode"] in ("photo", "patch"):
                hit = _plane_hit(*self.ray(ev.position()), np.zeros(3), np.array([0., 1., 0.]))
                if hit is not None:
                    if g["mode"] == "photo":
                        self._drag_photo(g, QPointF(hit[0], -hit[2]), ev.modifiers())
                    else:
                        g["y"] = hit[2]
                        if not self._drag_timer.isActive():
                            self._drag_timer.start()
                return
            m = g["model"]
            x0, y0, d0, yaw0, pitch0 = g["start"]
            delta = ev.position() - self.press
            if g["mode"] == "move":
                o, d = self.ray(ev.position())
                hit = _plane_hit(o, d, g["centre"], g["normal"])
                if hit is None or g["hit"] is None:
                    return
                dx, dd, dy = hit - g["hit"]
                m.x, m.y, m.depth = x0 + dx, y0 + dy, d0 + dd
            elif g["mode"] == "depth":
                m.depth = d0 - delta.y() * g["px"]
            else:
                m.yaw = wrap_deg(yaw0 + 0.5 * delta.x())
                m.pitch = float(np.clip(pitch0 - 0.5 * delta.y(), -90.0, 90.0))
            g["moved"] = True
            if not self._drag_timer.isActive():
                self._drag_timer.start()

        def _sync_drag(self):
            self._drag_timer.stop()
            g = self.drag
            if g is None:
                return
            if g["mode"] == "patch":
                if g["y"] != g["last_y"]:
                    self.editor.patch_shift.emit(g["y"] - g["last_y"])
                    g["last_y"] = g["y"]
            elif g.get("model") in self.editor.models:
                self.editor.model_moved(g["model"])

        def flush_drag(self):
            if self._drag_timer.isActive():
                self._sync_drag()

        def mouseReleaseEvent(self, ev):
            if self.drag is not None and ev.button() != Qt.LeftButton:
                return
            self.flush_drag()
            layers = self.editor.layers
            drag, self.drag = self.drag, None
            if drag is not None:
                if drag["mode"] == "photo":
                    layers.end_drag()
                    self.update()
                elif drag["mode"] == "patch":
                    self.editor.patch_drag_finished.emit()
                if drag.get("moved", False):
                    self.editor._commit_edit(drag["before"])
            super().mouseReleaseEvent(ev)
            if (ev.button() == Qt.RightButton and self.press is not None and
                    (ev.position() - self.press).manhattanLength() < QApplication.startDragDistance() and
                    not layers.isHidden() and layers.tool.currentIndex() == 1):
                hit = _plane_hit(*self.ray(ev.position()), np.zeros(3), np.array([0., 1., 0.]))
                if hit is not None and layers.hit(hit[0], hit[2]):
                    layers.photo_menu(ev.globalPosition().toPoint())

        def wheelEvent(self, ev):
            m = self.editor.current()
            layers = self.editor.layers
            if not layers.isHidden() and layers.tool.currentIndex() and ev.modifiers() & Qt.ShiftModifier:
                if layers.current() is not None:
                    width = layers.fields[2]
                    width.setValue(width.value() * 1.1 ** (ev.angleDelta().y() / 120))
                ev.accept()
                return
            if ev.modifiers() & Qt.ShiftModifier and m is not None:
                before = self.editor._snapshot()
                delta = ev.angleDelta().y() or ev.angleDelta().x()
                m.size = float(np.clip(m.size * 1.1 ** (delta / 120.0), 1.0, 500.0))
                self.editor.model_moved(m)
                self.editor._commit_edit(before)
                return
            super().wheelEvent(ev)

        def keyPressEvent(self, ev):
            if self.drag is not None:
                return
            layers = self.editor.layers
            if not layers.isHidden() and layers.tool.currentIndex() == 1:
                if ev.key() == Qt.Key_D and ev.modifiers() == Qt.ControlModifier:
                    layers.duplicate()
                    return
                arrows = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, 1), Qt.Key_Down: (0, -1)}
                if ev.key() in arrows and layers.current() is not None:
                    dx, dy = arrows[ev.key()]
                    mods = ev.modifiers()
                    step = 0.05 if mods & Qt.ControlModifier else 2 if mods & Qt.ShiftModifier else 0.2
                    p = layers.current()
                    layers.move(p.x_mm + step * dx, p.y_mm + step * dy)
                    return
            if ev.key() == Qt.Key_Delete:
                if layers.isHidden() or layers.tool.currentIndex() == 0:
                    self.editor.remove_current()
                elif layers.tool.currentIndex() == 1:
                    layers.remove_photo()
                return
            super().keyPressEvent(ev)


def _spin(lo, hi, value, suffix, step, dec, tip):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(value)
    s.setSuffix(suffix)
    s.setToolTip(tip)
    s.setKeyboardTracking(False)
    return s


class SceneEditor(QWidget):
    """The "3D scene" tab of the hologram mode."""

    changed = Signal()
    photos_changed = Signal()
    patch_drag_started = Signal()
    patch_drag_finished = Signal()
    patch_shift = Signal(float)
    restore_patch = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.models = []
        self.items = []
        self._undo, self._redo = [], []
        self.revision = 0
        self.engine = "patch"
        self.eye_mm = 400.0
        self.ring = (23.0, 58.0)
        self.view = None
        self.mix_texture = None
        self.texture_key = None
        self.patch_settings = {}
        self.setAcceptDrops(True)
        self._build()
        self._show_props()
        self._note()
        for field in self.findChildren(QDoubleSpinBox):
            field.installEventFilter(self)
        for key, undo in (("Ctrl+Z", True), ("Ctrl+Y", False), ("Ctrl+Shift+Z", False)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(lambda undo=undo: self._history(undo))

    # ---- building --------------------------------------------------------------------------------------------
    def _build(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        split = QSplitter(Qt.Horizontal)
        root.addWidget(split)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        for text, slot, tip in (("Viewer", self.view_front, "Look at the disc from the viewer's side."),
                                ("Top", self.view_top, "Look down on the disc: the viewer at the bottom, depth "
                                                       "upwards."),
                                ("Side", self.view_side, "Look from the right: the viewer on the left, depth to the "
                                                         "right."),
                                ("Fit", self.fit_view, "Frame the disc and every model.")):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            bar.addWidget(b)
        bar.addStretch(1)
        ll.addLayout(bar)
        if gl is not None:
            self.view = _View(self)
            ll.addWidget(self.view, 1)
            self._build_static()
            self.view_front()
        else:
            lab = QLabel(f"The 3D view is not available ({GL_ERROR}). Models can still be placed with the numbers "
                         "on the right.")
            lab.setWordWrap(True)
            lab.setAlignment(Qt.AlignCenter)
            ll.addWidget(lab, 1)
        hint = QLabel("Choose a model or photo on the right, then drag it here. Model: Shift+drag for depth, "
                      "Ctrl+drag to turn. Photo: drag a corner to resize or the blue dot to rotate. "
                      "Shift+wheel: size. Drag empty space to orbit. Right-drag: pan. Wheel: zoom. "
                      "Delete: remove. Ctrl+Z / Ctrl+Y: undo / redo.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #bcb3cc")
        ll.addWidget(hint)
        self.note_label = QLabel()
        self.note_label.setWordWrap(True)
        ll.addWidget(self.note_label)
        split.addWidget(left)

        sidebar = QWidget()
        stack = QVBoxLayout(sidebar)
        stack.setContentsMargins(0, 0, 0, 0)
        model_help = QPushButton("Tutorial: 3D models")
        model_help.setToolTip("Import, position, rotate and light a model. Try a two-model example.")
        model_help.clicked.connect(lambda: show_tutorial(self, "3d-models", "3D models tutorial"))
        stack.addWidget(model_help)
        columns = QHBoxLayout()
        models = QVBoxLayout()
        add = QPushButton("Add models...")
        add.setToolTip("OBJ, PLY, STL or GLB files. Base-colour images are used when available.")
        add.clicked.connect(self._add_dialog)
        self.remove_btn = QPushButton("Remove")
        self.remove_btn.clicked.connect(self.remove_current)
        models.addWidget(add)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list.setMaximumHeight(110)
        self.list.currentRowChanged.connect(self._row_changed)
        self.list.itemPressed.connect(lambda _: self.layers.tool.setCurrentIndex(0))
        models.addWidget(self.list)
        models.addWidget(self.remove_btn)
        columns.addLayout(models, 1)
        self.layers = MixedLayers()
        columns.addWidget(self.layers.column, 1)
        stack.addLayout(columns)
        self.layers.tool.currentIndexChanged.connect(self._selection_changed)
        if self.view is not None:
            self.layers.list.currentRowChanged.connect(lambda _: self.view.update())
        self.layers.changed.connect(self.sync_texture)
        self.layers.changed.connect(self.photos_changed)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.addWidget(self.layers)

        self.props = QGroupBox("Selected model")
        f = QFormLayout(self.props)
        self.file_label = QLabel()
        self.file_label.setWordWrap(True)
        self.file_label.setStyleSheet("color: #bcb3cc")
        self.up = QComboBox()
        for key, label in UP_AXES:
            self.up.addItem(label, key)
        self.up.setToolTip("Which axis of the file points up. Change it if the model lies on its side.")
        self.x = _spin(-300, 300, 0, " mm", 1, 1, "Centre of the model's box: to the right of the hub (negative: "
                                                  "left), as the viewer sees the disc.")
        self.y = _spin(-300, 300, 0, " mm", 1, 1, "Centre of the model's box: above the hub (negative: below).")
        self.depth = _spin(-1000, 2000, 0, " mm", 1, 1, "Centre of the model's box behind the disc (negative: in "
                                                         "front of it, towards the viewer).")
        self.yaw = _spin(-180, 180, 0, " \u00b0", 5, 1, "Turn about the vertical axis; positive turns the model's "
                                                        "front to the viewer's right.")
        self.pitch = _spin(-90, 90, 0, " \u00b0", 5, 1, "Turn about the horizontal axis; positive makes the model's "
                                                        "front look up.")
        self.roll = _spin(-180, 180, 0, " \u00b0", 5, 1, "Turn about the line of sight; positive is counter-"
                                                         "clockwise for the viewer.")
        self.size = _spin(1, 500, 30, " mm", 1, 1, "Longest side of the model's box before it is turned.")
        self.colour_btn = QPushButton()
        self.colour_btn.setToolTip("The model's diffuse colour. The hologram has the lamp's colour: the scene's "
                                   "colour channel chosen in the Target settings becomes its brightness.")
        self.colour_btn.clicked.connect(self._pick_colour)
        self.texture_choice = QComboBox()
        self.texture_choice.addItems(["Solid colour", "Model texture", "Choose image..."])
        self.texture_choice.setToolTip("Use the model's diffuse image or choose a PNG/JPEG for this model only. "
                                       "Where UV coordinates are unavailable the image is projected from one side.")
        self.texture_choice.activated.connect(self._texture_changed)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color: #bcb3cc")
        f.addRow(self.file_label)
        f.addRow("Up axis", self.up)
        f.addRow("Centre X", self.x)
        f.addRow("Centre Y", self.y)
        f.addRow("Depth", self.depth)
        f.addRow("Yaw", self.yaw)
        f.addRow("Pitch", self.pitch)
        f.addRow("Roll", self.roll)
        f.addRow("Size", self.size)
        f.addRow("Texture", self.texture_choice)
        f.addRow("Colour", self.colour_btn)
        f.addRow(self.info)
        for w in (self.x, self.y, self.depth, self.yaw, self.pitch, self.roll, self.size):
            w.valueChanged.connect(self._prop_edited)
        self.up.currentIndexChanged.connect(self._up_changed)
        rl.addWidget(self.props)

        light = QGroupBox("Scene lighting")
        lf = QFormLayout(light)
        self.ambient = _spin(0, 2, 0.12, "", 0.02, 2, "Uniform light from every direction (the engine's scenes use "
                                                     "0.12).")
        self.key = _spin(0, 20, 2.5, "", 0.25, 2, "Strength of a directional key light from the upper left, a "
                                                  "little in front of the models (the engine's scenes use 2.5).")
        lf.addRow("Ambient", self.ambient)
        lf.addRow("Key light", self.key)
        self._lighting = self.ambient.value(), self.key.value()
        for w in (self.ambient, self.key):
            w.valueChanged.connect(self._light_edited)
        rl.addWidget(light)

        row = QHBoxLayout()
        b = QPushButton("Open arrangement...")
        b.setToolTip("Load models and their places saved with Save arrangement.")
        b.clicked.connect(self._open_dialog)
        row.addWidget(b)
        b = QPushButton("Save arrangement...")
        b.setToolTip("Save model and texture paths, places, turns, sizes and colours (.scene.json).")
        b.clicked.connect(self._save_dialog)
        row.addWidget(b)
        rl.addLayout(row)
        rl.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(right)
        scroll.setMinimumWidth(290)
        stack.addWidget(scroll, 1)
        split.addWidget(sidebar)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)

    def _build_static(self):
        v = self.view
        n = 128
        t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        r0, r1 = HOLE_RADIUS_MM, DISC_RADIUS_MM
        verts = np.concatenate([np.stack([r * np.cos(t), np.zeros(n), r * np.sin(t)], axis=1) for r in (r0, r1)])
        i = np.arange(n)
        j = (i + 1) % n
        faces = np.concatenate([np.stack([i, j, n + i], axis=1), np.stack([j, n + j, n + i], axis=1)])
        self.disc_item = gl.GLMeshItem(vertexes=verts, faces=faces, color=(0.62, 0.66, 0.76, 0.22), smooth=False,
                                       shader=None, glOptions="translucent")
        self.disc_item.setDepthValue(10)
        v.addItem(self.disc_item)
        self.edge_item = gl.GLLinePlotItem(pos=_circle(DISC_RADIUS_MM), color=(0.75, 0.75, 0.8, 1.0), width=1.5,
                                           mode="line_strip")
        self.hole_item = gl.GLLinePlotItem(pos=_circle(HOLE_RADIUS_MM), color=(0.75, 0.75, 0.8, 1.0), width=1.5,
                                           mode="line_strip")
        self.inner_item = gl.GLLinePlotItem(pos=_circle(self.ring[0]), color=(0.3, 0.85, 0.45, 1.0), width=1.5,
                                            mode="line_strip")
        self.outer_item = gl.GLLinePlotItem(pos=_circle(self.ring[1]), color=(0.3, 0.85, 0.45, 1.0), width=1.5,
                                            mode="line_strip")
        self.cone_item = gl.GLLinePlotItem(pos=np.zeros((2, 3)), color=(1.0, 0.8, 0.3, 0.35), width=1.0,
                                           mode="lines")
        self.eye_item = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=9.0, color=(1.0, 0.8, 0.3, 1.0))
        self.eye_label = gl.GLTextItem(pos=(0.0, 0.0, 0.0), text="viewer's eye", color=QColor(255, 204, 77))
        self.disc_label = gl.GLTextItem(pos=(-12.0, 0.0, DISC_RADIUS_MM + 4.0), text="disc, recorded side",
                                        color=QColor(190, 190, 205))
        self.axes_item = gl.GLLinePlotItem(pos=np.array([[0, 0, 0], [12, 0, 0], [0, 0, 0], [0, 0, 12], [0, 0, 0],
                                                         [0, 12, 0]], dtype=float),
                                           color=np.array([[1, .3, .3, 1]] * 2 + [[.3, 1, .3, 1]] * 2 +
                                                          [[.4, .6, 1, 1]] * 2), width=2.0, mode="lines")
        self.box_item = gl.GLLinePlotItem(pos=np.zeros((2, 3)), color=(1.0, 0.85, 0.2, 1.0), width=2.0, mode="lines")
        self.box_item.setVisible(False)
        for item in (self.edge_item, self.hole_item, self.inner_item, self.outer_item, self.cone_item, self.eye_item,
                     self.eye_label, self.disc_label, self.axes_item, self.box_item):
            v.addItem(item)
        self._update_static()

    def _update_static(self):
        if self.view is None:
            return
        E = self.eye_mm
        self.inner_item.setData(pos=_circle(self.ring[0]))
        self.outer_item.setData(pos=_circle(self.ring[1]))
        eye = np.array([0.0, -E, 0.0])
        self.eye_item.setData(pos=eye[None, :])
        self.eye_label.setData(pos=(4.0, -E, 4.0))
        lines = []
        if self.engine == "window":
            far = 150.0
            for a in np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False):
                rim = np.array([self.ring[1] * math.cos(a), 0.0, self.ring[1] * math.sin(a)])
                lines += [eye, eye + (rim - eye) * (E + far) / E]
        else:
            c = self._centre()
            lines += [eye, np.array([c[0], 0.0, c[1]])]
        self.cone_item.setData(pos=np.array(lines))

    # ---- the panel's interface --------------------------------------------------------------------------------
    def set_layout_mode(self, engine):
        """patch: the engine re-fits the arrangement into a patch; window: the scene is used at true scale."""
        if engine != self.engine:
            self.engine = engine
            self._update_static()
            self._note()
            self._bump()

    def show_mixture(self, enabled):
        was_enabled = not self.layers.isHidden()
        self.layers.setVisible(enabled)
        self.layers.column.setVisible(enabled)
        if self.mix_texture is not None:
            self.mix_texture.setVisible(enabled)
        if was_enabled != enabled:
            self._selection_changed()

    def _selection_changed(self):
        mode = 0 if self.layers.isHidden() else self.layers.tool.currentIndex()
        for i, widget in enumerate((self.list, self.layers.list)):
            if widget.currentItem() is not None:
                widget.currentItem().setSelected(mode == i)
        self._show_props()
        if self.view is not None:
            self.view.update()

    def sync_texture(self):
        if self.view is None or self.layers.isHidden():
            return
        im = self.layers.ink
        if im.cacheKey() == self.texture_key:
            return
        data = np.frombuffer(im.constBits(), dtype=np.uint8).reshape(im.height(), im.width(), 4)
        data = data[::-1].transpose(1, 0, 2).copy()
        if self.mix_texture is None:
            self.mix_texture = gl.GLImageItem(data, smooth=True)
            self.mix_texture.setDepthValue(11)
            self.mix_texture.scale(120/im.width(), 120/im.height(), 1)
            self.mix_texture.rotate(90, 1, 0, 0)
            self.mix_texture.translate(-60, -0.02, -60)
            self.view.addItem(self.mix_texture)
        else:
            self.mix_texture.setData(data)
        self.texture_key = im.cacheKey()

    def set_viewing(self, eye_distance_mm, ring=None):
        """The viewer's distance from the disc and the recordable ring (inner, outer radius, mm)."""
        ring = tuple(float(r) for r in ring) if ring else self.ring
        if (float(eye_distance_mm), ring) != (self.eye_mm, self.ring):
            self.eye_mm, self.ring = float(eye_distance_mm), ring
            self._update_static()
            self._note()

    def describe(self):
        if not self.models:
            return "an empty 3D scene"
        names = ", ".join(f"{m.name} ({m.size:.0f} mm)" for m in self.models)
        return f"a 3D scene of {len(self.models)} model{'s' if len(self.models) > 1 else ''}: {names}"

    def problems(self):
        out = []
        if not self.models:
            return ["Add at least one 3D model in the \"3D scene\" tab (Add models, or drop files onto it)."]
        E = self.eye_mm
        for m in self.models:
            p = m.points()
            if (p[:, 1] <= -E + 5.0).any():
                out.append(f"{m.name} reaches the viewer's eye: move it behind it, towards the disc.")
            elif self.engine == "window" and not self._visible(p).any():
                out.append(f"{m.name} cannot be seen through the disc's recordable ring from the eye.")
        return out

    def warnings(self):
        out = []
        E = self.eye_mm
        for m in self.models:
            p = m.points()
            if (p[:, 1] <= -E + 5.0).any():
                continue
            if self.engine == "window":
                seen = self._visible(p)
                if seen.any() and not seen.all():
                    out.append(f"Parts of {m.name} lie outside the disc's window (beyond the recordable ring or on "
                               "the hub) and will be cut.")
        if self.engine == "patch" and len(self.models) > 1:
            out.append("The engine scales the whole arrangement to fit the patch: the models keep their sizes and "
                       "distances relative to each other only.")
        return out

    def _visible(self, p):
        """Points that the central eye sees through the recordable ring."""
        E = self.eye_mm
        r = np.hypot(p[:, 0], p[:, 2]) * E / np.maximum(E + p[:, 1], 1e-6)
        return (r >= self.ring[0]) & (r <= self.ring[1])

    def state(self):
        return {"format": FORMAT, "version": 1, "models": [m.to_json() for m in self.models],
                **({"classic_mix": self.layers.spec(), "patch_settings": self.patch_settings}
                   if self.engine == "patch" and self.layers.photos else {}),
                "lighting": {"ambient": self.ambient.value(), "key": self.key.value()},
                "coordinates": "mm; centre to the right of and above the hub as the viewer sees the disc, depth "
                               "behind the disc"}

    def undo_state(self):
        """The models (the same objects, so that no file is read again) and the lighting, for undo."""
        return {"models": [(m, m.to_json(), m.texture, m.external_image) for m in self.models],
                "lighting": [self.ambient.value(), self.key.value()], "row": self.list.currentRow(),
                "revision": self.revision}

    @staticmethod
    def undo_key(state):
        return [d for _, d, _, _ in state["models"]], state["lighting"]

    def restore_undo_state(self, state):
        same = [m for m, *_ in state["models"]] == self.models
        self.list.blockSignals(True)
        if not same:
            if self.view is not None:
                for items in self.items:
                    self._remove_items(items)
            self.models, self.items = [], []
            self.list.clear()
        for m, d, texture, image in state["models"]:
            shape = (m.up, m.texture)
            m.set_from(d)
            m.texture, m.external_image = texture, image
            if not same:
                self.models.append(m)
                self.list.addItem(m.name)
                if self.view is not None:
                    self.items.append([])
                    self._rebuild_items(m)
            elif (m.up, m.texture) != shape:
                self._rebuild_items(m)
            self.list.item(self.models.index(m)).setText(m.name)
            self._sync_item(m)
        self.list.setCurrentRow(min(state["row"], len(self.models) - 1))
        self.list.blockSignals(False)
        for w, v in zip((self.ambient, self.key), state["lighting"]):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self._show_props()
        self._update_static()
        self.revision = state["revision"]   # the same scene as then: what was previewed or listed with it still is
        self.changed.emit()

    def export(self, folder, name, engine, eye_distance_mm=400.0):
        """Write the XML scene, placed PLY meshes and their diffuse images together; return the XML path."""
        if not self.models:
            raise ValueError("The 3D scene has no models.")
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        E = float(eye_distance_mm)
        cx, cy = (0.0, 0.0) if engine == "window" else self._centre()

        def world(p):
            return np.stack([-(p[:, 0] - cx), p[:, 2] - cy, E + p[:, 1]], axis=1) * 1e-3

        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", name) or "scene"
        shapes, tans, used = [], [], set()
        for i, m in enumerate(self.models):
            w = world(m.transform(m.unit))
            if (w[:, 2] <= 1e-3).any():
                raise ValueError(f"{m.name} reaches the viewer's eye.")
            tans.append(np.abs(w[:, :2]).max(1) / w[:, 2])
            base = re.sub(r"[^A-Za-z0-9_-]+", "_", m.name) or "model"
            for j, surface in enumerate(m.surfaces()):
                asset = f"{stem}_{i + 1:02d}_{base}" + (f"_part{j + 1}" if j else "")
                file = asset + ".ply"
                used.add(file)
                uv = None
                if surface.image is not None:
                    uv = m.mesh.uv[surface.vertices]
                    png = asset + "_basecolor.png"
                    surface.image.convert("RGB").save(folder / png, compress_level=1)
                    used.add(png)
                    reflectance = (f'<texture type="bitmap" name="reflectance">'
                                   f'<string name="filename" value="{png}"/></texture>')
                else:
                    r, g, b = m.colour
                    reflectance = f'<rgb name="reflectance" value="{r:.4f}, {g:.4f}, {b:.4f}"/>'
                write_ply(folder / file, w[surface.vertices], surface.faces, uv)
                shapes.append(f"""    <!-- {_xml_text(m.name)}: {m.size:g} mm, centre ({m.x:.1f}, {m.y:.1f}) mm, {m.depth:.1f} mm behind
         the disc, yaw {m.yaw:g}, pitch {m.pitch:g}, roll {m.roll:g} degrees -->
    <shape type="ply">
        <string name="filename" value="{file}"/>
        <bsdf type="twosided">
            <bsdf type="diffuse">
                {reflectance}
            </bsdf>
        </bsdf>
    </shape>
""")
        if engine == "window":
            fov = 2.0 * math.degrees(math.atan(WINDOW_HALF_FIELD_MM / E))
            frame = (f"the disc is the window at z = {E * 1e-3:.3f}, centred on the axis; true scale")
        else:
            t = float(np.concatenate(tans).max())
            fov = min(2.0 * math.degrees(math.atan(1.08 * t + 1e-3)), 160.0)
            frame = ("arranged for a patch: the engine scales it to fit and keeps it as seen from this camera; the "
                     f"arrangement's centre ({cx:.1f}, {cy:.1f}) mm is on the camera's axis")
        xml = f"""<scene version="3.0.0">
    <!-- Written by the DiscImageRealHolo scene editor. Units: metres. The eye (this camera) is at the origin and
         looks along +z; world +x is the LEFT of the picture, +y is up; {frame}. -->
    <sensor type="perspective">
        <transform name="to_world">
            <lookat origin="0, 0, 0" target="0, 0, 1" up="0, 1, 0"/>
        </transform>
        <float name="fov" value="{fov:.3f}"/>
        <film type="hdrfilm">
            <integer name="width" value="720"/>
            <integer name="height" value="720"/>
        </film>
    </sensor>

    <emitter type="constant">
        <spectrum name="radiance" value="{self.ambient.value():g}"/>
    </emitter>

    <emitter type="directional">
        <vector name="direction" value="-0.75, -0.7, 0.7"/>
        <spectrum name="irradiance" value="{self.key.value():g}"/>
    </emitter>

{"".join(shapes)}</scene>
"""
        path = folder / f"{stem}.xml"
        path.write_text(xml, encoding="utf-8")
        state = self.state()
        state.update({"engine": engine, "eye_distance_mm": E, "scene": path.name})
        (folder / f"{stem}.scene.json").write_text(json.dumps(state, indent=1), encoding="utf-8")
        for suffix in (".ply", "_basecolor.png"):
            for old in folder.glob(f"{stem}_[0-9][0-9]_*{suffix}"):
                if old.name not in used:
                    old.unlink(missing_ok=True)
        return path

    # ---- edit history ------------------------------------------------------------------------------------------
    def eventFilter(self, obj, event):
        if (isinstance(obj, QDoubleSpinBox) and isinstance(event, QKeyEvent)
                and event.type() == QEvent.ShortcutOverride
                and (event.matches(QKeySequence.Undo) or event.matches(QKeySequence.Redo))):
            # Qt spin boxes claim undo even when there is no pending text edit.
            if obj.text() == obj.prefix() + obj.textFromValue(obj.value()) + obj.suffix():
                event.ignore()
                return True
            event.accept()
            return True
        return super().eventFilter(obj, event)

    def _snapshot(self):
        # Keep the loaded assets so undo does not read the original files again.
        return [(m, m.to_json(), m.external_image) for m in self.models], self.list.currentRow(), self._lighting

    def _record(self, before):
        models, _, lighting = before
        if (lighting == self._lighting and len(models) == len(self.models)
                and all(m is current and state == current.to_json() and image is current.external_image
                        for (m, state, image), current in zip(models, self.models))):
            return
        self._undo.append(before)
        del self._undo[:-100]
        self._redo.clear()

    def _commit_edit(self, before):
        self._record(before)
        self._bump()

    def _history(self, undo):
        if self.view is not None and self.view.drag is not None:
            return
        focus = QApplication.focusWidget()
        if isinstance(focus, QDoubleSpinBox):
            line = focus.lineEdit()
            formatted = focus.prefix() + focus.textFromValue(focus.value()) + focus.suffix()
            if focus.text() != formatted and (line.isUndoAvailable() if undo else line.isRedoAvailable()):
                line.undo() if undo else line.redo()
                return
        if (not self.layers.isHidden() and focus is not None
                and (self.layers.column.isAncestorOf(focus)
                     or (self.layers.isAncestorOf(focus) and self.layers.tool.currentIndex() == 1)
                     or (focus is self.view and self.layers.tool.currentIndex() == 1))):
            self.layers.history(undo)
            return
        source, target = (self._undo, self._redo) if undo else (self._redo, self._undo)
        if not source:
            return
        target.append(self._snapshot())
        models, row, lighting = source.pop()
        old_items = dict(zip(self.models, self.items))
        self.models = [m for m, _, _ in models]
        if self.view is not None:
            self.items = [old_items.pop(m, []) for m in self.models]
            for items in old_items.values():
                self._remove_items(items)
        for i, (m, state, image) in enumerate(models):
            rebuild = m.up != state["up"] or m.texture != state["texture"] or m.external_image is not image
            m.set_from(state)
            m.texture, m.external_image = state["texture"], image
            if self.view is not None:
                if rebuild or not self.items[i]:
                    self._rebuild_items(m)
                else:
                    self._sync_item(m)
        with QSignalBlocker(self.list):
            self.list.clear()
            self.list.addItems([m.name for m in self.models])
            self.list.setCurrentRow(row)
        self._set_lighting(*lighting)
        self._show_props()
        self._update_static()
        self._bump()

    # ---- models -------------------------------------------------------------------------------------------------
    def add_files(self, paths, interactive=True, centre=None):
        """Add model files; returns the messages of those that could not be read."""
        errors = []
        photos = []
        before = self._snapshot()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for p in paths:
                if not self.layers.isHidden() and Path(p).suffix.lower() in PHOTO_TYPES:
                    photos.append(p)
                    continue
                if Path(p).suffix.lower() not in SUFFIXES:
                    errors.append(f"{Path(p).name}: not an OBJ, PLY, STL or GLB file.")
                    continue
                try:
                    mesh = load_mesh(p)
                except ValueError as e:
                    errors.append(str(e))
                    continue
                if photos:
                    errors.extend(self.layers.add_files(photos, centre))
                    photos.clear()
                m = Model(p, mesh, name=self._unique(Path(p).stem))
                k = len(self.models)
                m.size = 30.0 if self.engine == "patch" else 35.0
                m.x = [0.0, -32.0, 32.0, -64.0, 64.0][k % 5]
                m.y = 40.0 if self.engine == "patch" else 30.0
                m.depth = 10.0 + 0.5 * m.size
                m.colour = PALETTE[k % len(PALETTE)]
                self._add(m)
                self.layers.tool.setCurrentIndex(0)
            if photos:
                errors.extend(self.layers.add_files(photos, centre))
        finally:
            QApplication.restoreOverrideCursor()
        self._record(before)
        if errors and interactive:
            QMessageBox.warning(self, "3D models", "\n".join(errors))
        return errors

    def _unique(self, name):
        names = {m.name for m in self.models}
        if name not in names:
            return name
        k = 2
        while f"{name} {k}" in names:
            k += 1
        return f"{name} {k}"

    def _add(self, m):
        self.models.append(m)
        if self.view is not None:
            self.items.append([])
            self._rebuild_items(m)
        self.list.addItem(m.name)
        self.list.setCurrentRow(len(self.models) - 1)
        self._update_static()
        self._bump()

    def _remove_items(self, items):
        for item in items:
            if isinstance(item, _TextureItem) and item.texture is not None:
                self.view.makeCurrent()
                item.texture.destroy()
            self.view.removeItem(item)

    def _rebuild_items(self, m):
        if self.view is None:
            return
        i = self.models.index(m)
        self._remove_items(self.items[i])
        items = []
        for surface in m.surfaces():
            opts = dict(vertexes=m.unit[surface.vertices], faces=surface.faces, smooth=True, glOptions="opaque")
            if surface.image is None:
                item = gl.GLMeshItem(color=(*m.colour, 1.), shader=_headlight_shader(), **opts)
            else:
                item = _TextureItem(surface.image, m.mesh.uv[surface.vertices], **opts)
            item.setTransform(_qmatrix(m.matrix()))
            self.view.addItem(item)
            items.append(item)
        self.items[i] = items

    def remove_current(self):
        i = self.list.currentRow()
        if not 0 <= i < len(self.models):
            return
        before = self._snapshot()
        self._remove(i)
        self._record(before)

    def _remove(self, i):
        self.models.pop(i)
        if self.view is not None:
            self._remove_items(self.items.pop(i))
        self.list.takeItem(i)
        self._show_props()
        self._update_static()
        self._bump()

    def clear(self):
        while self.models:
            self.list.setCurrentRow(0)
            self._remove(0)
        self._undo.clear()
        self._redo.clear()

    def current(self):
        i = self.list.currentRow()
        return self.models[i] if 0 <= i < len(self.models) else None

    def select(self, i):
        self.layers.tool.setCurrentIndex(0)
        if self.list.currentRow() != i:
            self.list.setCurrentRow(i)

    def pick(self, origin, direction, selected_only=False):
        """Index of the nearest model whose box the ray (editor frame, mm) meets, or None."""
        best, best_t = None, math.inf
        for i, m in enumerate(self.models):
            if selected_only and i != self.list.currentRow():
                continue
            inv = np.linalg.inv(m.matrix())
            o = inv[:3, :3] @ origin + inv[:3, 3]
            d = inv[:3, :3] @ direction
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (m.lo - o) / d, (m.hi - o) / d
            t_near = np.nanmax(np.minimum(t1, t2))
            t_far = np.nanmin(np.maximum(t1, t2))
            if t_near <= t_far and t_far >= 0 and t_near < best_t:
                best, best_t = i, max(t_near, 0.0)
        return best

    def model_moved(self, m):
        """Refresh a model whose pose or size changed in the view."""
        if m is None:
            self._bump()
            return
        self._sync_item(m)
        if m is self.current():
            self._show_props()

    def _sync_item(self, m):
        i = self.models.index(m)
        if self.view is not None:
            for item in self.items[i]:
                item.setTransform(_qmatrix(m.matrix()))
                item.setColor((*m.colour, 1.0))
            if m is self.current():
                self._show_box(m)

    def _show_box(self, m):
        if self.view is None:
            return
        if m is None or (not self.layers.isHidden() and self.layers.tool.currentIndex() != 0):
            self.box_item.setVisible(False)
            return
        c = m.corners()
        edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
        self.box_item.setData(pos=np.array([c[k] for e in edges for k in e]))
        self.box_item.setVisible(True)

    # ---- the property form ------------------------------------------------------------------------------------
    def _row_changed(self, row):
        if row >= 0:
            self.layers.tool.setCurrentIndex(0)
        self._show_props()

    def _show_props(self):
        m = self.current()
        active = m is not None and (self.layers.isHidden() or self.layers.tool.currentIndex() == 0)
        self.props.setEnabled(active)
        self.remove_btn.setEnabled(active)
        widgets = (self.x, self.y, self.depth, self.yaw, self.pitch, self.roll, self.size, self.up)
        for w in widgets:
            w.blockSignals(True)
        if m is None:
            self.file_label.setText("No model selected.")
            self.info.setText("")
            self.texture_choice.setCurrentIndex(0)
            self.texture_choice.setItemText(2, "Choose image...")
        else:
            self.file_label.setText(m.path)
            self.up.setCurrentIndex(self.up.findData(m.up))
            for w, v in ((self.x, m.x), (self.y, m.y), (self.depth, m.depth), (self.yaw, m.yaw),
                         (self.pitch, m.pitch), (self.roll, m.roll), (self.size, m.size)):
                w.setValue(v)
            self.colour_btn.setStyleSheet("background: %s" % QColor.fromRgbF(*m.colour).name())
            external = m.external_image is not None
            self.texture_choice.setItemText(2, Path(m.texture).name + "..." if external else "Choose image...")
            self.texture_choice.model().item(1).setEnabled(m.has_texture)
            self.texture_choice.setCurrentIndex(2 if external else 1 if m.texture == "model" else 0)
            self.colour_btn.setEnabled(any(s.image is None for s in m.surfaces()))
            p = m.points()
            box = p.max(0) - p.min(0)
            mapping = " Planar mapping where UVs are missing." if m.texture and m.mesh.planar_uv else ""
            self.info.setText(f"{len(m.faces):,} triangles. Placed: {box[0]:.1f} wide, {box[2]:.1f} high, "
                              f"{box[1]:.1f} deep; from {_depth_text(p[:, 1].min())} to "
                              f"{_depth_text(p[:, 1].max())}.{mapping}")
        for w in widgets:
            w.blockSignals(False)
        self._show_box(m)

    def _prop_edited(self, *_):
        m = self.current()
        if m is None:
            return
        before = self._snapshot()
        m.x, m.y, m.depth = self.x.value(), self.y.value(), self.depth.value()
        m.yaw, m.pitch, m.roll = self.yaw.value(), self.pitch.value(), self.roll.value()
        m.size = self.size.value()
        self._sync_item(m)
        self._show_props()
        self._update_static()
        self._commit_edit(before)

    def _up_changed(self, *_):
        m = self.current()
        if m is None:
            return
        before = self._snapshot()
        m.set_up(self.up.currentData())
        self._rebuild_items(m)
        self._sync_item(m)
        self._show_props()
        self._commit_edit(before)

    def _texture_changed(self, index):
        m = self.current()
        if m is None:
            return
        source = "model" if index == 1 else None
        if index == 2:
            source, _ = QFileDialog.getOpenFileName(self, "Choose diffuse texture",
                                                    m.texture if m.external_image else str(Path(m.path).parent),
                                                    "Texture image (*.png *.jpg *.jpeg)")
            if not source:
                self._show_props()
                return
        before = self._snapshot()
        try:
            m.set_texture(source)
        except ValueError as e:
            QMessageBox.warning(self, "Model texture", str(e))
        else:
            self._rebuild_items(m)
            self._commit_edit(before)
        self._show_props()

    def _pick_colour(self):
        m = self.current()
        if m is None:
            return
        c = QColorDialog.getColor(QColor.fromRgbF(*m.colour), self, "Model colour")
        if c.isValid():
            before = self._snapshot()
            m.colour = (c.redF(), c.greenF(), c.blueF())
            self._sync_item(m)
            self._show_props()
            self._commit_edit(before)

    def _light_edited(self, *_):
        before = self._snapshot()
        self._lighting = self.ambient.value(), self.key.value()
        self._commit_edit(before)

    def _set_lighting(self, ambient, key):
        with QSignalBlocker(self.ambient), QSignalBlocker(self.key):
            self.ambient.setValue(ambient)
            self.key.setValue(key)
        self._lighting = self.ambient.value(), self.key.value()

    def _bump(self, *_):
        self.revision = next(_REVISIONS)    # never reused, also after an undo went back to an older revision
        self.changed.emit()

    def _centre(self):
        if not self.models:
            return (0.0, 40.0)
        p = np.concatenate([m.corners() for m in self.models])
        return (0.5 * (p[:, 0].min() + p[:, 0].max()), 0.5 * (p[:, 2].min() + p[:, 2].max()))

    def estimated_patch(self, radius):
        """Front-view extent of the whole arrangement, centred at the patch, not a recording measurement."""
        p = np.concatenate([m.corners() for m in self.models])
        w, h = np.maximum(np.ptp(p[:, [0, 2]], axis=0), 0.5)
        return (-w / 2, w / 2, radius - h / 2, radius + h / 2)

    def _note(self):
        if self.engine == "window":
            text = ("Whole disc: the scene is used at true scale. The models show through the disc as through a "
                    "window: only what lies inside the cone from the eye to the recordable ring (the yellow lines) "
                    "is seen. The disc steers light along its tracks only, so the parts at 3 and 9 o'clock stay "
                    "dark: place the models above and below the hub.")
        else:
            text = ("Patch: with Largest that fits, the dashed outline follows the models' size. Preview target "
                    "measures the actual recording area. The engine fits all models together; set Scene width "
                    "for a specific size and Depth placement for depth or relief.")
        self.note_label.setText(text)

    # ---- views ------------------------------------------------------------------------------------------------
    def _bounds(self, with_eye=False):
        pts = [np.array([[-DISC_RADIUS_MM, 0, -DISC_RADIUS_MM], [DISC_RADIUS_MM, 0, DISC_RADIUS_MM]])]
        pts += [m.corners() for m in self.models]
        if with_eye:
            pts.append(np.array([[0.0, -self.eye_mm, 0.0]]))
        p = np.concatenate(pts)
        return p.min(0), p.max(0)

    def _look(self, elevation, azimuth, with_eye=False):
        if self.view is None:
            return
        lo, hi = self._bounds(with_eye)
        c = 0.5 * (lo + hi)
        ext = float(np.linalg.norm(hi - lo))
        dist = 0.5 * ext / math.tan(math.radians(0.5 * self.view.opts["fov"])) * 1.05
        self.view.setCameraPosition(pos=QVector3D(*c), distance=max(dist, 50.0), elevation=elevation,
                                    azimuth=azimuth)

    def view_front(self):
        self._look(0.0, -90.0)

    def view_top(self):
        self._look(90.0, -90.0, with_eye=True)

    def view_side(self):
        self._look(0.0, 0.0, with_eye=True)

    def fit_view(self):
        if self.view is None:
            return
        self._look(self.view.opts["elevation"], self.view.opts["azimuth"])

    # ---- files --------------------------------------------------------------------------------------------------
    def _add_dialog(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Add 3D models", "", MODEL_FILTER)
        if files:
            self.add_files(files)

    def _save_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save arrangement", "arrangement.scene.json", SCENE_FILTER)
        if path:
            Path(path).write_text(json.dumps(self.state(), indent=1), encoding="utf-8")

    def _open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open arrangement", "", SCENE_FILTER + ";;JSON (*.json)")
        if path:
            errors = self.load_state(json.loads(Path(path).read_text(encoding="utf-8")))
            if errors:
                QMessageBox.warning(self, "Open arrangement", "\n".join(errors))

    def load_state(self, state):
        """Replace the models with those of a saved arrangement; returns the messages of files that failed."""
        if state.get("format") != FORMAT:
            return ["This is not a scene arrangement saved by this application."]
        mix = state.get("classic_mix") or {}
        if mix.get("photos") and self.layers.isHidden():
            return ["Select the path-traced patch with the 3D scene editor to open a mixed arrangement."]
        self.clear()
        errors = []
        if self.layers.photos:
            self.layers._load([], -1)
        self.layers.priority.setChecked(bool(mix.get("priority")))
        if mix.get("photos"):
            photos = mix["photos"]
            errors.extend(self.layers.add_files([p["file"] for p in photos], placements=photos))
            self.restore_patch.emit(state.get("patch_settings") or {})
        self.layers.clear_history()
        for d in state.get("models", []):
            try:
                mesh = load_mesh(d["file"])
            except (ValueError, KeyError) as e:
                errors.append(str(e))
                continue
            m = Model(d["file"], mesh, name=d.get("name"), up=d.get("up"))
            m.set_from(d)
            try:
                m.set_texture(d.get("texture"))  # legacy arrangements explicitly used their flat colours
            except ValueError as e:
                errors.append(f"{e} Showing {m.name} in solid colour.")
                m.set_texture(None)
            self._add(m)
        light = state.get("lighting") or {}
        previous = self._lighting
        self._set_lighting(float(light.get("ambient", previous[0])), float(light.get("key", previous[1])))
        if self._lighting != previous:
            self._bump()
        self._show_props()
        return errors

    def dragEnterEvent(self, e):
        types = SUFFIXES if self.layers.isHidden() else SUFFIXES + PHOTO_TYPES
        if any(Path(u.toLocalFile()).suffix.lower() in types for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        files = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if files:
            centre = None
            if self.view is not None and not self.layers.isHidden():
                pos = self.view.mapFrom(self, e.position().toPoint())
                if self.view.rect().contains(pos):
                    hit = _plane_hit(*self.view.ray(pos), np.zeros(3), np.array([0., 1., 0.]))
                    if hit is not None:
                        centre = tuple(float(np.clip(hit[a], -60, 60)) for a in (0, 2))
            self.add_files(files, centre=centre)
            e.acceptProposedAction()


def _depth_text(d):
    if d >= 0:
        return f"{d:.1f} mm behind the disc"
    return f"{-d:.1f} mm in front of it"


def _xml_text(s):
    return s.replace("--", "- -").replace("<", "(").replace(">", ")")
