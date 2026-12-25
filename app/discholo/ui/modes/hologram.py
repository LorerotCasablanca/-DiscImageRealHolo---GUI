"""Hologram mode: the realholo engines (DiscImageRealHoloDMD) run by engine/scripts/holo_job.py.

Patch holograms (make_cube_hologram.py) are drawn by one patch of the disc, designed as if centred at 12 o'clock,
x = 0, and written turned clockwise to the chosen position (12, 1:30, 3, ... o'clock): the viewer turns the disc to
bring it to the top. The engine chooses the lamp angle (unless it is given) and, in auto mode, the largest size that
fits the recordable ring. Several patches can share one disc ("Holograms on this disc"): each is computed on its own
and realholo.multi writes them into one image. A whole-disc window (make_window_hologram.py) uses the entire ring.
Coordinates are in mm, seen from the recorded (data) side: x right, y up, the hub at the origin.
"""
import copy
import json
import math
import os
import re
import shutil
import uuid
from pathlib import Path

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGraphicsRectItem, QGroupBox,
                               QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QMessageBox, QPushButton,
                               QSizePolicy, QSpinBox, QStackedWidget, QToolButton, QVBoxLayout, QWidget)

from ... import paths
from ..compute_tab import ModePanel
from ..disc_canvas import Placement
from ..history import History
from ..steps import collapsible
from ..widgets import ImageView

SCRIPT = ("scripts", "holo_job.py")

# key, label, engine, tooltip
EFFECTS = [
    ("cubes", "Patch: two wireframe cubes", "patch",
     "Two concentric wireframe cubes floating behind the disc: the reference target of the engine. Good for a first "
     "disc and for checking a calibration."),
    ("lineset", "Patch: wire drawing (line set .json)", "patch",
     "Points joined by lines in 3D (the line-set JSON the engine writes as target_lineset.json: \"points\" (N, 3) mm, "
     "x right, y up, z towards the viewer, and \"lines\" as pairs of point indices)."),
    ("scene", "Patch: 3D scene (path tracing)", "patch",
     "3D models path traced from the eye positions (shading, occlusion) and fitted into one patch at 12 o'clock. "
     "Arrange the models in the 3D scene tab or give a Mitsuba scene file. Needs a CUDA graphics card."),
    ("window", "Whole disc: 3D scene seen through the disc (path tracing)", "window",
     "The scene is seen through the entire recordable ring, as through a window, at true scale. The slowest effect "
     "(each pass takes minutes). Needs a CUDA graphics card."),
]
EFFECT = {e[0]: e for e in EFFECTS}

# key, label, effects, tooltip
METHODS = [
    ("wgs-wire", "3D weighted Gerchberg-Saxton, wires", ("cubes", "lineset"),
     "Weighted Gerchberg-Saxton over the whole 3D target: every line is drawn by the disc's grating; each pass "
     "levels the brightness along the lines. The engine's default for cubes and wire drawings."),
    ("wgs-points", "3D weighted Gerchberg-Saxton, points", ("cubes", "lineset", "scene"),
     "Weighted Gerchberg-Saxton with the lines (or the scene) sampled as points."),
    ("mpgs", "Multi-plane Gerchberg-Saxton, depth layers (experimental)", ("cubes", "lineset", "scene"),
     "Experimental. The target's points are grouped into depth layers; every pass computes the whole hologram, "
     "measures every point (so the light the other layers take is counted) and then constrains only one layer, "
     "sweeping near to far and back. A layer is updated once per sweep, so it needs about as many times more passes "
     "as there are layers; it is not proven better than the 3D weighted Gerchberg-Saxton."),
    ("sgd", "Path tracing + binary SGD", ("scene",),
     "The path-traced points are written by the binary stochastic gradient descent of the DMD frames (realholo.sgd): "
     "the engine's default for scenes. Each pass moves the points' amplitudes."),
    ("window", "Path tracing + amplitude passes (whole disc)", ("window",),
     "The whole-disc engine: path-traced points, amplitude passes with the EFMPlus Viterbi search as the projection."),
]
METHOD = {m[0]: m for m in METHODS}
GS_METHODS = ("wgs-wire", "wgs-points", "mpgs")

# label, type, wavelength nm, lamp distance mm, eye distance mm, eyebox mm
LIGHT_PRESETS = [
    ("Red laser pointer, 650 nm, at 80 cm (recommended)", "laser", 650.0, 800.0, 400.0, 100.0),
    ("Red laser pointer, 635 nm, at 80 cm", "laser", 635.0, 800.0, 400.0, 100.0),
    ("Red laser pointer, 660 nm, at 80 cm", "laser", 660.0, 800.0, 400.0, 100.0),
    ("Red laser pointer, 650 nm, at 1.5 m (sharper, dimmer)", "laser", 650.0, 1500.0, 400.0, 100.0),
    ("Red LED torch, 630 nm, at 1 m", "led", 630.0, 1000.0, 400.0, 100.0),
    ("White LED torch, designed for 560 nm, at 1 m", "white", 560.0, 1000.0, 400.0, 80.0),
    ("Custom", None, None, None, None, None),
]
SOURCE_TYPES = [("laser", "Laser pointer (point source)"), ("led", "Red LED torch (small source)"),
                ("white", "White LED torch (small source)")]

# where a patch target sits against the disc: key, label; and its (nearest, farthest) depth, mm (< 0: in front)
DEPTH_PLACEMENTS = [("behind", "Behind the disc (depth)"), ("front", "Out of the disc (relief)"),
                    ("through", "Through the disc (half out, half in)"), ("custom", "Custom")]
DEPTH_PRESETS = {"behind": (6.0, 40.0), "front": (-20.0, -1.0), "through": (-12.0, 12.0)}
# sideways smear of a point per mm of its distance from the disc: carrier u ~ 0.46 (lamp at ~27 degrees) times the
# source's band over 650 nm; a red LED spans ~20 nm, a white LED ~250 nm (430-680 nm). A hologram designed for the
# white LED's luminous centre (560 nm, u ~ 0.40) has the same smear centred on the point
LED_SMEAR_PER_MM = 0.46 * 20.0 / 650.0
WHITE_SMEAR_PER_MM = 0.46 * 250.0 / 650.0
WHITE_DESIGN_SMEAR_PER_MM = 0.40 * 260.0 / 560.0

# frame of the patch against the target's size, before a preview measured it (two cubes, the engine's defaults)
DEFAULT_FRAME = {"kx": 1.625, "ky": 1.44, "dy": -0.016, "cx": 0.0}

# where a patch is written: label, degrees clockwise from 12 o'clock
POSITIONS = [("12 o'clock (top)", 0.0), ("1:30", 45.0), ("3 o'clock (right)", 90.0), ("4:30", 135.0),
             ("6 o'clock (bottom)", 180.0), ("7:30", 225.0), ("9 o'clock (left)", 270.0), ("10:30", 315.0)]
MAX_HOLOGRAMS = 24

# the panel's controls a hologram of the disc list keeps, in the order they are restored
STATE_WIDGETS = ("effect", "method", "inner_ratio", "yaw", "pitch", "marker", "lineset_file", "ls_yaw", "ls_pitch",
                 "scene_source", "scene_file", "channel", "eye_samples", "spp", "bounces", "near", "max_depth",
                 "max_front", "source_type", "wavelength", "lamp_distance", "auto_angle", "angle", "eye_distance",
                 "eyebox", "auto_size", "size", "auto_radius", "radius", "position_deg", "layers", "passes", "tol",
                 "patience", "seed")


def clock(angle_deg):
    """A position on the disc as on a clock face: 0 -> '12:00', 90 -> '3:00', 45 -> '1:30' (as realholo.config)."""
    minutes = int(round((float(angle_deg) % 360.0) * 2.0)) % 720
    h, m = divmod(minutes, 60)
    return f"{h or 12}:{m:02d}"


def to_disc(x, y, angle_deg):
    """A point of a patch drawn at 12 o'clock, on the disc once the patch is turned clockwise by angle_deg."""
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    return x * c + y * s, -x * s + y * c


def to_local(x, y, angle_deg):
    """The inverse of to_disc."""
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    return x * c - y * s, x * s + y * c


def footprint(box, angle_deg):
    """Corners on the disc of a patch's box (x0, x1, y0, y1 at 12 o'clock) written at angle_deg."""
    x0, x1, y0, y1 = box
    return [to_disc(x, y, angle_deg) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]


def overlap(a, b):
    """Whether two convex polygons [(x, y), ...] overlap (separating axis test; touching is not overlapping)."""
    for poly in (a, b):
        for i in range(len(poly)):
            (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % len(poly)]
            nx, ny = y0 - y1, x1 - x0
            pa = [nx * x + ny * y for x, y in a]
            pb = [nx * x + ny * y for x, y in b]
            if max(pa) <= min(pb) or max(pb) <= min(pa):
                return False
    return True


def scaled_box(entry, scale):
    """Scale in the patch's local frame about the optical centre, not the bounding box centre."""
    x0, x1, y0, y1 = entry["box"]
    r = entry["radius_mm"]
    return [x0 * scale, x1 * scale, r + (y0 - r) * scale, r + (y1 - r) * scale]


def resized(entry, size):
    """Resize a saved row without loading or re-exporting its scene. The new footprint is only an estimate."""
    size = round(max(2.0, min(size, 120.0)), 2)
    radius = entry["radius_mm"]
    scale = size / entry["target_mm"]
    widgets = dict(entry["widgets"], auto_size=False, size=size, auto_radius=False, radius=radius)
    placement = dict(entry["placement"], auto_size=False, size_mm=size, auto_center=False, center_mm=[0.0, radius])
    args = entry["args"].copy()
    args[args.index("--outer") + 1] = str(size)
    args[args.index("--radius") + 1] = str(radius)
    if "--marker" in args and scale < 1:
        widgets["marker"] = round(widgets["marker"] * scale, 1)
        args[args.index("--marker") + 1] = str(widgets["marker"])
    return dict(entry, widgets=widgets, placement=placement, args=args, target_mm=size, key=None,
                box=scaled_box(entry, scale), measured=False)


def shared_rows(infos):
    """Indices involved in a collision, including frames shared across a gap too small to see on the canvas."""
    rows = set()
    for i, info in enumerate(infos):
        if info.get("shared"):
            rows.add(i)
            rows.update(int(j) - 1 for j in info["shared"])
    return rows


def shrink_overlaps(entries, rows):
    """Find a common reduction for colliding targets. A fresh worker preview checks the nonlinear result."""
    def fits(scale):
        polys = []
        for i, e in enumerate(entries):
            factor = max(2 / e["target_mm"], scale) if i in rows else 1.0
            x0, x1, y0, y1 = scaled_box(e, factor)
            # A sync frame is about 0.2 mm long. Leave room on both edges for the track and the next fit.
            poly = footprint((x0 - .25, x1 + .25, y0 - .25, y1 + .25), e["angle_deg"])
            if any((i in rows or j in rows) and overlap(poly, other) for j, other in enumerate(polys)):
                return False
            polys.append(poly)
        return True

    lo, hi = 0.0, 1.0
    for _ in range(12):
        mid = (lo + hi) / 2
        if fits(mid):
            lo = mid
        else:
            hi = mid
    return [resized(e, e["target_mm"] * lo * .95) if i in rows else e for i, e in enumerate(entries)]


class _PatchCorner(QGraphicsRectItem):
    """Scale this outline during the drag. Commit just once on release, without touching the other scenes."""
    def __init__(self, outline, corner, size, commit):
        super().__init__(-5, -5, 10, 10, outline)
        self.size, self.commit = size, commit
        self.setPos(corner)
        self.setFlag(QGraphicsRectItem.ItemIgnoresTransformations)
        self.setBrush(QColor("#ffcc66"))
        self.setAcceptedMouseButtons(Qt.LeftButton)
        self.axis = corner - outline.transformOriginPoint()
        self.setCursor(Qt.SizeFDiagCursor if self.axis.x() * self.axis.y() > 0 else Qt.SizeBDiagCursor)
        self.setToolTip("Drag to resize this hologram about its centre. Release to save.")

    def mousePressEvent(self, event):
        self.start = event.scenePos()
        event.accept()

    def mouseMoveEvent(self, event):
        delta = event.scenePos() - self.start
        scale = 1 + QPointF.dotProduct(delta, self.axis) / QPointF.dotProduct(self.axis, self.axis)
        self.parentItem().setScale(max(2 / self.size, min(120 / self.size, scale)))
        event.accept()

    def mouseReleaseEvent(self, event):
        event.accept()
        scale = self.parentItem().scale()
        if scale != 1:
            self.commit(self.size * scale)


def add_corners(outline, poly, angle, radius, size, commit):
    x, y = to_disc(0.0, radius, angle)
    outline.setTransformOriginPoint(x, -y)
    for x, y in poly:
        _PatchCorner(outline, QPointF(x, -y), size, commit)


def dspin(lo, hi, value, suffix="", step=1.0, dec=1, tip=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(value)
    s.setSuffix(suffix)
    s.setToolTip(tip)
    s.setKeyboardTracking(False)
    return s


def ispin(lo, hi, value, tip=""):
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(value)
    s.setToolTip(tip)
    s.setKeyboardTracking(False)
    return s


class FileRow(QWidget):
    def __init__(self, caption, filters, parent=None):
        super().__init__(parent)
        self.caption, self.filters = caption, filters
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit()
        b = QToolButton()
        b.setText("...")
        b.clicked.connect(self._browse)
        lay.addWidget(self.edit, 1)
        lay.addWidget(b)

    def _browse(self):
        name, _ = QFileDialog.getOpenFileName(self, self.caption, self.edit.text(), self.filters)
        if name:
            self.edit.setText(name)

    def path(self):
        t = self.edit.text().strip().strip('"')
        return Path(t) if t else None


class HologramPanel(ModePanel):
    key = "hologram"
    title = "Hologram"
    media = ("dvd-r",)
    finish_now = True
    tip = ("A reflection hologram drawn by the disc's spiral: lit by a small lamp, the disc shows a 3D target that "
           "floats behind (or in front of) it. DVD-R only; computed on a CUDA graphics card.")

    def __init__(self, ctx, parent=None):
        super().__init__(ctx, parent)
        self.active = False
        self.preview_info = None        # the last preview's result, and the settings it was made with
        self.preview_key = None
        self.frame = dict(DEFAULT_FRAME)
        self.last_sidecar = None
        self.editor = None
        self.editor_error = None
        self.holograms = []             # the disc list: holograms computed together into one image
        self.disc_preview = None        # the last whole-disc preview's result
        # undo: the panel's settings, the 3D scene's models and the disc list (the Classic photos keep their own)
        self.undo = History(self._undo_capture, self._undo_restore, self._undo_key)
        self._gesture = False
        self._frame_timer = QTimer(self)
        self._frame_timer.setSingleShot(True)
        self._frame_timer.setInterval(33)
        self._frame_timer.timeout.connect(self._redraw_frame)
        self.setup_view = ImageView("The lamp, the disc and the viewer appear here after a preview.")
        self.setup_view.note = ("Set-up drawing from the engine: where the lamp, the disc and the eyes are. The lamp "
                                "angle is chosen by the engine unless you set it.")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        # ---- effect and method
        box = QGroupBox("Hologram")
        f = QFormLayout(box)
        self.effect = QComboBox()
        for key, label, _, tip in EFFECTS:
            self.effect.addItem(label, key)
            self.effect.setItemData(self.effect.count() - 1, tip, Qt.ToolTipRole)
        self.method = QComboBox()
        f.addRow("Effect", self.effect)
        f.addRow("Method", self.method)
        self.method_note = QLabel()
        self.method_note.setWordWrap(True)
        self.method_note.setStyleSheet("color: #bcb3cc")
        f.addRow(self.method_note)
        lay.addWidget(box)

        # ---- target
        self.target_box = QGroupBox("Target")
        tl = QVBoxLayout(self.target_box)
        self.target_stack = QStackedWidget()
        tl.addWidget(self.target_stack)
        # cubes
        w = QWidget()
        f = QFormLayout(w)
        self.inner_ratio = dspin(0.0, 0.9, 0.45, "", 0.05, 2, "Inner cube's edge against the outer cube's (0: one cube).")
        self.yaw = dspin(-180, 180, 35.0, " \u00b0", 5, 1, "Turn about the vertical axis.")
        self.pitch = dspin(-90, 90, 25.0, " \u00b0", 5, 1, "Turn about the horizontal axis.")
        self.marker = dspin(0.0, 6.0, 2.5, " mm", 0.5, 1, "Side of a small bright reference square beside the "
                                                            "drawing, to find the image quickly (0: none).")
        f.addRow("Inner / outer", self.inner_ratio)
        f.addRow("Yaw", self.yaw)
        f.addRow("Pitch", self.pitch)
        f.addRow("Reference square", self.marker)
        self.target_stack.addWidget(w)
        # line set
        w = QWidget()
        f = QFormLayout(w)
        self.lineset_file = FileRow("Line set", "Line set (*.json)")
        self.lineset_file.edit.setToolTip("A line-set JSON: {\"points\": [[x, y, z], ...] (mm), \"lines\": [[i, j], ...]}.")
        self.ls_yaw = dspin(-180, 180, 0.0, " \u00b0", 5, 1, "Turn about the vertical axis.")
        self.ls_pitch = dspin(-90, 90, 0.0, " \u00b0", 5, 1, "Turn about the horizontal axis.")
        f.addRow("File", self.lineset_file)
        f.addRow("Yaw", self.ls_yaw)
        f.addRow("Pitch", self.ls_pitch)
        self.target_stack.addWidget(w)
        # scenes (patch and window)
        w = QWidget()
        f = QFormLayout(w)
        self.scene_source = QComboBox()
        self.scene_source.addItem("3D scene editor (the \"3D scene\" tab)", "editor")
        self.scene_source.addItem("Mitsuba scene file (.xml)", "file")
        self.scene_source.setToolTip("Where the scene comes from. The editor writes a Mitsuba scene with the models "
                                     "you arranged; a file must follow the conventions in the user guide.")
        self.scene_file = FileRow("Mitsuba scene", "Mitsuba scene (*.xml)")
        self.channel = QComboBox()
        for key, label in (("r", "Red (a red lamp sees the red of the scene)"), ("y", "Luminance (grey)"),
                           ("g", "Green"), ("b", "Blue")):
            self.channel.addItem(label, key)
        self.channel.setToolTip("Which colour of the rendered scene becomes the hologram's brightness. The hologram "
                                "itself is single-coloured, in the lamp's colour.")
        self.eye_samples = ispin(3, 61, 21, "Eye positions across the viewing zone at which every point's light is "
                                            "path traced (more: smoother parallax, slower).")
        self.spp = ispin(1, 256, 16, "Paths per point and eye position (more: less noise, slower).")
        self.bounces = ispin(1, 16, 6, "Longest light path of the path tracer.")
        self.near = dspin(-150, 100, 6.0, " mm", 0.5, 1,
                          "Distance from the disc of the target's point nearest to you: positive behind the disc, "
                          "negative in front of it (the target comes out of the disc, a relief).")
        self.max_depth = dspin(-150, 300, 40.0, " mm", 5, 0,
                               "Patch scene: the farthest point, positive behind the disc, negative in front of it. "
                               "Patch scenes deeper than the room between the nearest and the farthest point are "
                               "compressed in depth. Whole disc: the deepest point behind the disc.")
        self.max_front = dspin(0, 300, 100.0, " mm", 5, 0, "Whole disc: points farther than this in front of the "
                                                           "disc are left out.")
        self.depth_place = QComboBox()
        for key, label in DEPTH_PLACEMENTS:
            self.depth_place.addItem(label, key)
        self.depth_place.setToolTip("Where the target sits relative to the disc. Behind: you look into the disc. Out "
                                  "of the disc: the target floats between you and the disc (a relief). Through: half "
                                  "in front, half behind. The two depths below are set for you and can be changed.")
        self.depth_hint = QLabel()
        self.depth_hint.setWordWrap(True)
        self.depth_hint.setStyleSheet("color: gray;")
        f.addRow("Scene", self.scene_source)
        f.addRow("Scene file", self.scene_file)
        f.addRow("Colour channel", self.channel)
        f.addRow("Eye positions", self.eye_samples)
        f.addRow("Samples per point", self.spp)
        f.addRow("Light bounces", self.bounces)
        self.scene_form = f
        self.target_stack.addWidget(w)
        common = QFormLayout()
        common.addRow("Depth placement", self.depth_place)
        common.addRow("Nearest depth", self.near)
        common.addRow("Deepest point", self.max_depth)
        common.addRow("Farthest in front", self.max_front)
        common.addRow("", self.depth_hint)
        self.common_form = common
        tl.addLayout(common)
        lay.addWidget(self.target_box)

        # ---- light and viewing
        box = QGroupBox("Light source and viewing")
        f = QFormLayout(box)
        self.light_preset = QComboBox()
        for p in LIGHT_PRESETS:
            self.light_preset.addItem(p[0])
        self.light_preset.setToolTip("Starting points for the lamp and the viewer. Preview target checks that they "
                                     "fit the disc.")
        self.source_type = QComboBox()
        for key, label in SOURCE_TYPES:
            self.source_type.addItem(label, key)
        self.source_type.setToolTip("A laser pointer gives the sharpest image. A LED's wider spectrum and larger "
                                    "emitter blur the depth; the design is the same, the simulation shows the "
                                    "difference. For a white LED choose the white preset: the hologram is then designed "
                                    "for the middle of its light (560 nm) and the colours smear evenly about each "
                                    "point instead of all to one side.")
        self.wavelength = dspin(400, 700, 650.0, " nm", 5, 0, "Wavelength of the lamp the hologram is designed for. "
                                                              "A red laser pointer is usually 635-660 nm.")
        self.lamp_distance = dspin(200, 5000, 800.0, " mm", 50, 0,
                                   "Distance from the disc to the lamp. Farther: sharper and dimmer.")
        self.auto_angle = QCheckBox("Auto")
        self.auto_angle.setChecked(True)
        self.auto_angle.setToolTip("Let the engine choose the lamp angle that puts every grating period in the band "
                                   "the burner can write (recommended).")
        self.angle = dspin(5, 60, 29.0, " \u00b0", 0.5, 1,
                           "Illumination angle: between the line of sight (eye to patch centre) and the lamp, "
                           "measured towards the lamp, which stands to the right of the viewer, level with the "
                           "patch, seen from the recorded side.")
        row = QHBoxLayout()
        row.addWidget(self.auto_angle)
        row.addWidget(self.angle, 1)
        self.eye_distance = dspin(150, 2000, 400.0, " mm", 25, 0, "Distance from the disc to the viewer's eyes.")
        self.eyebox = dspin(20, 300, 100.0, " mm", 5, 0,
                            "Width of the viewing zone: how far the head can move sideways and still see the image. "
                            "Wider: more parallax, but the target gets smaller.")
        f.addRow("Preset", self.light_preset)
        f.addRow("Source", self.source_type)
        f.addRow("Wavelength", self.wavelength)
        f.addRow("Lamp distance", self.lamp_distance)
        f.addRow("Illumination angle", row)
        f.addRow("Viewing distance", self.eye_distance)
        f.addRow("Viewing zone width", self.eyebox)
        self.angle_note = QLabel()
        self.angle_note.setWordWrap(True)
        self.angle_note.setStyleSheet("color: #bcb3cc")
        f.addRow(self.angle_note)
        lay.addWidget(box)

        # ---- size and position
        self.size_box = QGroupBox("Size and position")
        f = QFormLayout(self.size_box)
        self.auto_size = QCheckBox("Largest that fits")
        self.auto_size.setChecked(True)
        self.size = dspin(2, 120, 22.0, " mm", 0.5, 2, "")
        row = QHBoxLayout()
        row.addWidget(self.auto_size)
        row.addWidget(self.size, 1)
        self.size_label = QLabel("Size")
        f.addRow(self.size_label, row)
        self.position = QComboBox()
        for label, deg in POSITIONS:
            self.position.addItem(label, deg)
        self.position.addItem("Other angle", None)
        self.position.setToolTip("Where on the disc the hologram is written. It is designed to be seen at the top "
                                 "(12 o'clock) with the lamp to the right of the viewer: to see a hologram written "
                                 "elsewhere, turn the disc until it is at the top.")
        self.position_deg = dspin(0, 359.9, 0.0, " \u00b0", 15, 1, "Clockwise from 12 o'clock, seen from the "
                                                                   "recorded side (90\u00b0: 3 o'clock).")
        self.position_deg.setWrapping(True)
        self.position_deg.setEnabled(False)
        row = QHBoxLayout()
        row.addWidget(self.position, 1)
        row.addWidget(self.position_deg)
        f.addRow("Position on the disc", row)
        self.auto_radius = QCheckBox("Fitted")
        self.auto_radius.setChecked(True)
        self.auto_radius.setToolTip("Let the engine centre the patch in the ring (with a manual size: 40 mm).")
        self.radius = dspin(20, 60, 40.0, " mm", 0.5, 2, "Distance of the patch centre from the disc centre, along "
                                                         "the line to the chosen position.")
        row = QHBoxLayout()
        row.addWidget(self.auto_radius)
        row.addWidget(self.radius, 1)
        f.addRow("Patch centre", row)
        self.size_note = QLabel()
        self.size_note.setWordWrap(True)
        self.size_note.setStyleSheet("color: #bcb3cc")
        f.addRow(self.size_note)
        lay.addWidget(self.size_box)

        # ---- several holograms on one disc
        self.disc_box = QGroupBox("Holograms on this disc")
        v = QVBoxLayout(self.disc_box)
        note = QLabel("Add each hologram to the list. Drag a yellow corner on the disc to resize a saved hologram. "
                      "To include other effects, switch to Mixed. With an empty list, Compute uses the settings above.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #bcb3cc")
        v.addWidget(note)
        self.disc_list = QListWidget()
        self.disc_list.setToolTip("Double-click a hologram to rename it.")
        self.disc_list.setMinimumHeight(70)
        v.addWidget(self.disc_list)
        row = QHBoxLayout()
        self.add_btn = QPushButton("Add to disc")
        self.add_btn.setToolTip("Add the hologram set up in the panel to the disc (its 3D scene is saved with it).")
        self.replace_btn = QPushButton("Replace")
        self.replace_btn.setToolTip("Replace the selected hologram with the one set up in the panel.")
        self.load_btn = QPushButton("Edit")
        self.load_btn.setToolTip("Bring the selected hologram's settings (and 3D scene) back into the panel. Press "
                                 "Replace to keep the changes.")
        self.remove_btn = QPushButton("Remove")
        for b in (self.add_btn, self.replace_btn, self.load_btn, self.remove_btn):
            row.addWidget(b)
        v.addLayout(row)
        self.priority = QCheckBox("Use list priority on overlap (top wins)")
        self.priority.setToolTip("Shared recording frames go to the first hologram. Lower rows may lose detail.")
        v.addWidget(self.priority)
        row = QHBoxLayout()
        self.up_btn = QPushButton("Higher priority")
        self.down_btn = QPushButton("Lower priority")
        for b in (self.up_btn, self.down_btn):
            row.addWidget(b)
        v.addLayout(row)
        self.fit_btn = QPushButton("Auto-fit without overlap")
        self.fit_btn.setToolTip("Measure, shrink overlapping holograms and check again. Keeps angles and radii. "
                                "Reference squares shrink with their drawings.")
        v.addWidget(self.fit_btn)
        self.disc_preview_btn = QPushButton("Preview the whole disc")
        self.disc_preview_btn.setToolTip("Build every hologram of the list without optimising: their footprints, an "
                                         "exact check that they do not overlap, and the disc drawing.")
        v.addWidget(self.disc_preview_btn)
        self.disc_note = QLabel()
        self.disc_note.setWordWrap(True)
        self.disc_note.setStyleSheet("color: #bcb3cc")
        v.addWidget(self.disc_note)
        lay.addWidget(self.disc_box)

        # ---- optimisation (folded: the defaults suit most holograms)
        box = QGroupBox("Optimisation")
        inner = QWidget()
        f = QFormLayout(inner)
        f.setContentsMargins(0, 0, 0, 0)
        self.passes = ispin(1, 1000, 1000, "")
        self.tol = dspin(0.0, 0.2, 0.005, "", 0.001, 4,
                         "Stop once the figure of merit has improved by less than this share for the given number "
                         "of passes in a row (0: run every pass). More passes do not always mean a better disc.")
        self.patience = ispin(1, 50, 3, "Passes without enough improvement before stopping.")
        self.seed = ispin(0, 999999, 1, "Seed of the random start: another seed gives another, equally good, result.")
        self.layers = ispin(1, 16, 4, "Depth layers of equal thickness between the nearest and the deepest point "
                                      "(empty ones are dropped). One layer is constrained per pass; 1 layer updates "
                                      "every point in every pass, as the 3D weighted Gerchberg-Saxton does.")
        self.optim_form = f
        f.addRow("Depth layers", self.layers)
        f.addRow("Passes (at most)", self.passes)
        f.addRow("Early stop below", self.tol)
        f.addRow("Patience", self.patience)
        f.addRow("Random seed", self.seed)
        self.optim_section = collapsible("Settings", inner, self._optim_summary)
        QVBoxLayout(box).addWidget(self.optim_section)
        lay.addWidget(box)

        # ---- actions
        box = QGroupBox("Check")
        v = QVBoxLayout(box)
        self.preview_btn = QPushButton("Preview target")
        self.preview_btn.setToolTip("Build the design without optimising (seconds; minutes for scenes): the target "
                                    "views, the lamp angle and the patch's footprint on the disc.")
        self.preview_btn.clicked.connect(self.preview)
        self.sim_btn = QPushButton("Simulate result...")
        self.sim_btn.setToolTip("Simulate what the eyes see from a computed image (several minutes).")
        self.sim_btn.clicked.connect(self.simulate)
        v.addWidget(self.sim_btn)
        self.sim_led = QCheckBox("Also simulate a red LED (20 nm wide spectrum)")
        v.addWidget(self.sim_led)
        self.sim_white = QCheckBox("Also simulate a white LED (430-690 nm, slower)")
        v.addWidget(self.sim_white)
        self.sim_auto = QCheckBox("Simulate the result automatically after computing")
        self.sim_auto.setChecked(True)
        self.sim_auto.setToolTip("Fill the Simulated tab as soon as a computation (or Finish now) completes. "
                                 "The simulation adds a few minutes and can be cancelled.")
        v.addWidget(self.sim_auto)
        lay.addWidget(box)

        # ---- wiring
        self.effect.currentIndexChanged.connect(self._effect_changed)
        self.method.currentIndexChanged.connect(self._method_changed)
        self.light_preset.currentIndexChanged.connect(self._preset_chosen)
        for s in (self.wavelength, self.lamp_distance, self.eye_distance, self.eyebox):
            s.valueChanged.connect(self._light_edited)
        self.source_type.currentIndexChanged.connect(self._light_edited)
        self.auto_angle.toggled.connect(self._edited)
        self.auto_size.toggled.connect(self._size_edited)
        self.auto_radius.toggled.connect(self._size_edited)
        self.size.valueChanged.connect(self._size_edited)
        self.radius.valueChanged.connect(self._size_edited)
        self.scene_source.currentIndexChanged.connect(self._edited)
        for wdg in (self.inner_ratio, self.yaw, self.pitch, self.marker, self.ls_yaw, self.ls_pitch, self.angle,
                    self.max_front, self.eye_samples, self.spp, self.bounces):
            wdg.valueChanged.connect(self._edited)
        self.channel.currentIndexChanged.connect(self._edited)
        self.depth_place.currentIndexChanged.connect(self._placement_chosen)
        self.near.valueChanged.connect(self._depth_edited)
        self.max_depth.valueChanged.connect(self._depth_edited)
        self.lineset_file.edit.textChanged.connect(self._edited)
        self.scene_file.edit.textChanged.connect(self._edited)
        for wdg in (self.passes, self.tol, self.patience, self.seed, self.layers):
            wdg.valueChanged.connect(lambda *_: self.changed.emit())
            wdg.valueChanged.connect(lambda *_: self.optim_section.refresh())
        self.position.currentIndexChanged.connect(self._position_chosen)
        self.position_deg.valueChanged.connect(self._position_typed)
        self.add_btn.clicked.connect(self._add_hologram)
        self.replace_btn.clicked.connect(self._replace_hologram)
        self.load_btn.clicked.connect(self._edit_hologram)
        self.remove_btn.clicked.connect(self._remove_hologram)
        self.priority.toggled.connect(lambda: self._list_changed())
        self.up_btn.clicked.connect(lambda: self._move_hologram(-1))
        self.down_btn.clicked.connect(lambda: self._move_hologram(1))
        self.fit_btn.clicked.connect(self._auto_fit)
        self.disc_preview_btn.clicked.connect(self.preview_disc)
        self.disc_list.currentRowChanged.connect(self._list_selected)
        self.disc_list.itemDoubleClicked.connect(self._rename_hologram)
        ctx.canvas.placement_changed.connect(self._frame_moved)
        ctx.picker.changed.connect(self._geometry_edited)
        self._effect_changed()
        self._load_list()
        # every edit ends in `changed`; the step is recorded once the edit and what it set off are complete
        self._undo_timer = QTimer(self)
        self._undo_timer.setSingleShot(True)
        self._undo_timer.timeout.connect(lambda: self.undo.commit(self._undo_label))
        self.changed.connect(lambda: self._undo_timer.start(0))
        ctx.canvas.gesture_started.connect(self._gesture_started)
        ctx.canvas.gesture_finished.connect(self._gesture_finished)
        delete = QShortcut(QKeySequence(Qt.Key_Delete), self.disc_list)
        delete.setContext(Qt.WidgetShortcut)
        delete.activated.connect(self._remove_hologram)
        self.undo.reset()

    # ---- state ----------------------------------------------------------------------------------------------
    def effect_key(self):
        return self.effect.currentData()

    def engine(self):
        return EFFECT[self.effect_key()][2]

    def method_key(self):
        return self.method.currentData()

    def is_scene(self):
        return self.effect_key() in ("scene", "window")

    def _effect_changed(self, *_):
        key = self.effect_key()
        self.method.blockSignals(True)
        self.method.clear()
        for mkey, label, effects, tip in METHODS:
            if key in effects:
                self.method.addItem(label, mkey)
                self.method.setItemData(self.method.count() - 1, tip, Qt.ToolTipRole)
        self.method.blockSignals(False)
        page = {"cubes": 0, "lineset": 1}.get(key, 2)
        self.target_stack.setCurrentIndex(page)
        for i in range(self.target_stack.count()):
            # a stack is as tall as its tallest page unless the hidden pages are ignored
            policy = QSizePolicy.Preferred if i == page else QSizePolicy.Ignored
            self.target_stack.widget(i).setSizePolicy(QSizePolicy.Preferred, policy)
        self.target_stack.updateGeometry()
        self.target_box.setTitle({"cubes": "Target: two wireframe cubes", "lineset": "Target: wire drawing",
                                  "scene": "Target: 3D scene", "window": "Target: 3D scene"}[key])
        patch = self.engine() == "patch"
        self.size_box.setVisible(patch)
        self.common_form.setRowVisible(self.depth_place, patch)
        self.common_form.setRowVisible(self.near, patch)
        self.common_form.setRowVisible(self.max_front, not patch)
        self.common_form.setRowVisible(self.max_depth, self.is_scene())
        self.common_form.setRowVisible(self.depth_hint, patch)
        self.depth_place.model().item(self.depth_place.findData("through")).setEnabled(key == "scene")
        placed = DEPTH_PRESETS.get(self.depth_place.currentData())
        self.max_depth.setValue(150.0 if not patch else placed[1] if placed else 40.0)
        self._depth_edited()
        self.auto_angle.setEnabled(patch)
        self.angle.setEnabled(patch and not self.auto_angle.isChecked())
        self.scene_form.setRowVisible(self.scene_file, self.scene_source.currentData() == "file")
        self.size_label.setText({"cubes": "Outer cube edge", "lineset": "Longest side", "scene": "Scene width"}
                                .get(key, "Size"))
        self.size.setToolTip({"cubes": "Edge of the outer cube.", "lineset": "Longest side of the drawing.",
                              "scene": "Width of the scene on the disc."}.get(key, ""))
        self._method_changed()
        self._list_buttons()
        if self.active:
            self._sync_editor_tab()
            self._draw()

    def _method_changed(self, *_):
        m = self.method_key()
        if m is None:
            return
        self.method_note.setText(METHOD[m][3])
        self.optim_form.setRowVisible(self.layers, m == "mpgs")
        self.optim_section.refresh()
        if m in GS_METHODS:
            self.passes.setValue(1000)
            self.passes.setToolTip("Gerchberg-Saxton passes after the first (random superposition) pass. Each takes "
                                   "time proportional to the frame count; the first can include GPU compilation. "
                                   "Early stopping may end the run before this limit."
                                   + (" Multi-plane: each pass constrains one depth layer, and early stopping "
                                      "waits at least one full sweep over the layers." if m == "mpgs" else ""))
        elif m == "sgd":
            self.passes.setValue(4)
            self.passes.setToolTip("Full SGD passes over the points' amplitudes (the engine's default is 4). Each "
                                   "takes minutes.")
        else:
            self.passes.setValue(5)
            self.passes.setToolTip("Amplitude passes over the whole disc (the engine's default is 5). Each takes "
                                   "about two minutes.")
        self._edited()

    def _preset_chosen(self, index):
        p = LIGHT_PRESETS[index]
        if p[1] is None:
            return
        widgets = (self.wavelength, self.lamp_distance, self.eye_distance, self.eyebox, self.source_type)
        for w in widgets:
            w.blockSignals(True)
        self.source_type.setCurrentIndex(self.source_type.findData(p[1]))
        self.wavelength.setValue(p[2])
        self.lamp_distance.setValue(p[3])
        self.eye_distance.setValue(p[4])
        self.eyebox.setValue(p[5])
        for w in widgets:
            w.blockSignals(False)
        self._simulated_sources()
        self._edited()

    def _simulated_sources(self):
        """The LED simulations a source type calls for (the user may still tick the others)."""
        self.sim_led.setChecked(self.source_type.currentData() == "led")
        self.sim_white.setChecked(self.source_type.currentData() == "white")

    def _light_edited(self, *_):
        current = (self.source_type.currentData(), self.wavelength.value(), self.lamp_distance.value(),
                   self.eye_distance.value(), self.eyebox.value())
        match = next((i for i, p in enumerate(LIGHT_PRESETS) if p[1] is not None and p[1:] == current),
                     len(LIGHT_PRESETS) - 1)
        self.light_preset.blockSignals(True)
        self.light_preset.setCurrentIndex(match)
        self.light_preset.blockSignals(False)
        self._simulated_sources()
        self.sim_white.setChecked(self.source_type.currentData() == "white")
        self._edited()

    def _edited(self, *_):
        self.angle.setEnabled(self.engine() == "patch" and not self.auto_angle.isChecked())
        self.scene_form.setRowVisible(self.scene_file, self.scene_source.currentData() == "file")
        self._show_angle()
        self._show_depth()
        self._disc_note()
        if self.active:
            if self.editor is not None:
                self.editor.show_mixture(self.effect_key() == "scene" and self.uses_editor())
            self._draw()
        self.changed.emit()

    def _size_edited(self, *_):
        self.size.setEnabled(not self.auto_size.isChecked())
        self.radius.setEnabled(not self.auto_radius.isChecked())
        self._edited()

    def _placement_chosen(self, *_):
        depths = DEPTH_PRESETS.get(self.depth_place.currentData())
        if depths is None:
            return
        for w, v in zip((self.near, self.max_depth), depths):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self._depth_edited()

    def _depth_edited(self, *_):
        """Show the preset the two depths match (else Custom) and say in words where the target is."""
        near, far = self.near.value(), self.max_depth.value()
        scene = self.is_scene()
        match = next((k for k, (n, f) in DEPTH_PRESETS.items()
                      if (scene or k != "through") and abs(n - near) < 1e-6 and (not scene or abs(f - far) < 1e-6)),
                     "custom")
        self.depth_place.blockSignals(True)
        self.depth_place.setCurrentIndex(self.depth_place.findData(match))
        self.depth_place.blockSignals(False)
        self._edited()

    def _show_depth(self):
        near, far = self.near.value(), self.max_depth.value()
        scene = self.is_scene()

        def where(v):
            if abs(v) < 0.05:
                return "on the disc"
            return f"{abs(v):g} mm {'in front of' if v < 0 else 'behind'} the disc"
        measured = (self.preview_info.get("fitted") or {}).get("depth_mm") if scene and self.preview_current() else None
        if measured:
            near, far = (round(v, 2) for v in measured)
            text = f"Preview: nearest point {where(near)}, farthest {where(far)}."
        elif scene:
            text = f"Nearest point {where(near)}, depth limit {where(far)}."
            if far <= near:
                text += " The deepest point must be farther than the nearest one."
            elif self.depth_place.currentData() == "through":
                text = f"Centred on the disc, up to {far:g} mm on each side. Preview target shows the actual depths."
            elif far < 0:
                text += " The whole scene comes out of the disc (a relief)."
            elif near < 0:
                text += " The scene can extend behind the disc. Preview target shows the actual depths."
        else:
            text = f"Nearest point {where(near)}."
            if near < 0:
                text += (" With wires the drawing stays wholly in front of the disc, so its size is limited by "
                         "this distance." if self.method_key() == "wgs-wire" else
                         " A larger target reaches through the disc to behind it.")
        reach = max(abs(near), abs(far)) if scene else abs(near)
        if reach >= 0.05 and self.source_type.currentData() == "white":
            text += (f" With a white LED a point {reach:g} mm from the disc smears sideways by up to "
                     f"{reach * WHITE_DESIGN_SMEAR_PER_MM:.1f} mm, centred on the point (the hologram is designed for "
                     f"the middle of the LED's light); within 1-2 mm of the disc it stays sharp.")
        elif reach >= 0.05:
            text += (f" A point {reach:g} mm from the disc stays sharp with a laser, widens by about "
                     f"{reach * LED_SMEAR_PER_MM:.1f} mm with a red LED and smears into a rainbow up to "
                     f"{reach * WHITE_SMEAR_PER_MM:.1f} mm long in white light.")
        self.depth_hint.setText(text)

    def _geometry_edited(self):
        self.disc_preview = None
        for entry in self.holograms:
            entry["measured"] = False
        self._refresh_list()
        if self.active:
            self._show_depth()
            self._draw()
            self.changed.emit()

    def angle_deg(self):
        """Where the patch is written, degrees clockwise from 12 o'clock."""
        return self.position_deg.value() % 360.0 if self.engine() == "patch" else 0.0

    def _position_chosen(self, index):
        deg = self.position.itemData(index)
        self.position_deg.setEnabled(deg is None)
        if deg is not None and abs(self.position_deg.value() - deg) > 1e-6:
            self.position_deg.setValue(deg)                       # _position_typed redraws
        else:
            self._edited()

    def _position_typed(self, _value):
        self._edited()

    def _set_angle(self, deg):
        deg = float(deg) % 360.0
        match = next((i for i, (_, d) in enumerate(POSITIONS) if abs(d - deg) < 1e-6), len(POSITIONS))
        for w in (self.position, self.position_deg):
            w.blockSignals(True)
        self.position.setCurrentIndex(match)
        self.position_deg.setValue(deg)
        self.position_deg.setEnabled(match == len(POSITIONS))
        for w in (self.position, self.position_deg):
            w.blockSignals(False)
        self._edited()

    def settings_key(self):
        """Everything a preview depends on."""
        try:
            args = self.engine_args(preview_only=True)
        except ValueError:
            args = []
        g = self.ctx.picker.geometry()
        scene = getattr(self.editor, "revision", 0) if self.is_scene() and self.scene_source.currentData() == "editor" else 0
        return json.dumps([self.engine(), args, g.to_dict() if g else None, scene])

    def preview_current(self):
        return self.preview_info is not None and self.preview_key == self.settings_key()

    def state_key(self):
        layers = self._mixed() if not self.holograms else None
        photos = layers.spec() if layers is not None and layers.photos else None
        return self._undo_key(self._undo_capture()), photos

    def checked(self):
        """With a disc list, Compute makes the list: its whole-disc preview is the check."""
        return self.disc_preview is not None if self.holograms else self.preview_current()

    def check_button(self):
        return self.disc_preview_btn if self.holograms else self.preview_btn

    def _optim_summary(self):
        text = (f"At most {self.passes.value()} passes, early stop below {self.tol.value():g} for "
                f"{self.patience.value()} passes in a row, seed {self.seed.value()}")
        if self.method_key() == "mpgs":
            text += f", {self.layers.value()} depth layers"
        return text + "."

    def _show_angle(self):
        info = self.preview_info if self.preview_current() else None
        if self.engine() == "window":
            self.angle_note.setText("The whole-disc engine chooses the lamp angle for the widest window.")
            return
        if info is None:
            self.angle_note.setText("Run Preview target to see the lamp angle and check that the design fits the "
                                    "band of grating periods the burner writes.")
            return
        d = info.get("design") or {}
        lo, hi = info.get("u_range") or (0, 0)
        b_lo, b_hi = info.get("u_band") or (0, 0)
        ok = info.get("in_band")
        self.angle_note.setText(
            f"Lamp {d.get('lamp_angle_deg', 0):.1f}\u00b0 to the right of the line of sight, level with the patch. "
            f"Grating use {lo:.3f}-{hi:.3f} of the usable {b_lo:.3f}-{b_hi:.3f}: "
            + ("fits." if ok else "does NOT fit: change the angle, the viewing zone or the size."))

    # ---- the canvas -----------------------------------------------------------------------------------------
    def activate(self):
        self.active = True
        c = self.ctx.canvas
        self.ctx.tab.place_box.setVisible(False)
        c.set_pixmap(None, keep_aspect=False)
        c.constrain = self._constrain
        if self.ctx.previews.indexOf(self.setup_view) < 0:
            self.ctx.previews.insertTab(2, self.setup_view, "Set-up")
        self._sync_editor_tab()
        self._draw()

    def deactivate(self):
        if not self.active:
            return
        self._gesture_finished()
        self.active = False
        for w in (self.setup_view, self.editor):
            if w is not None and self.ctx.previews.indexOf(w) >= 0:
                self.ctx.previews.removeTab(self.ctx.previews.indexOf(w))
        self.ctx.canvas.constrain = None

    def _sync_editor_tab(self):
        want = self.is_scene()
        if want and self.editor is None and self.editor_error is None:
            try:
                from ..scene_editor import SceneEditor
                self.editor = SceneEditor()
                self.editor.changed.connect(self._edited)
                self.editor.photos_changed.connect(self._edited)
                self.editor.patch_drag_started.connect(self._gesture_started)
                self.editor.patch_drag_finished.connect(self._gesture_finished)
                self.editor.patch_shift.connect(self._shift_patch)
                self.editor.restore_patch.connect(self._restore_patch)
            except Exception as e:                                 # noqa: BLE001 - shown in the panel
                self.editor_error = f"The 3D scene editor is not available: {e}"
        if self.editor is None:
            return
        self.editor.set_layout_mode(self.engine())
        self.editor.show_mixture(self.effect_key() == "scene" and self.uses_editor())
        self._editor_context()
        idx = self.ctx.previews.indexOf(self.editor)
        if want and idx < 0:
            self.ctx.previews.insertTab(1, self.editor, "3D scene")
        elif not want and idx >= 0:
            self.ctx.previews.removeTab(idx)

    def _editor_context(self):
        if self.editor is None:
            return
        g = self.ctx.picker.geometry()
        self.editor.set_viewing(self.eye_distance.value(), (g.inner_mm, g.outer_mm) if g else None)

    def uses_editor(self):
        return self.is_scene() and self.scene_source.currentData() == "editor" and self.editor is not None

    def _frame_size(self):
        """Target size and patch radius the frame stands for: the manual values, else those of the last fit."""
        fitted = (self.preview_info or {}).get("fitted") or {}
        size = self.size.value() if not self.auto_size.isChecked() else fitted.get("size_mm")
        radius = self.radius.value() if not self.auto_radius.isChecked() else (
            fitted.get("radius_mm") or (((self.preview_info or {}).get("design") or {}).get("center_mm") or [0, None])[1])
        if radius is None and not self.auto_size.isChecked():
            radius = 40.0
        return size, radius

    def _constrain(self, p):
        f, a = self.frame, self.angle_deg()
        _, y = to_local(p.x_mm, p.y_mm, a)
        x, y = to_disc(f["cx"], y, a)
        return Placement(x, y, p.width_mm, p.width_mm * f["ky"] / f["kx"], a)

    def _shift_patch(self, delta):
        if self.ctx.tab.busy():
            return
        _, r = self._frame_size()
        self.auto_radius.setChecked(False)
        self.radius.setValue((r or self.radius.value()) + delta)

    def _restore_patch(self, settings):
        if settings:
            self.size.setValue(settings["width"])
            self.radius.setValue(settings["radius"])
            self.auto_size.setChecked(settings["auto_size"])
            self.auto_radius.setChecked(settings["auto_radius"])

    def _mixed(self):
        return self.editor.layers if self.effect_key() == "scene" and self.uses_editor() else None

    def _draw_mix(self, info, size, radius):
        layers = self._mixed()
        if layers is None or self.angle_deg():
            return
        self.editor.patch_settings = dict(width=self.size.value(), radius=self.radius.value(),
                                          auto_size=self.auto_size.isChecked(), auto_radius=self.auto_radius.isChecked())
        box = info.get("reserved_box_mm") if info else None
        measured = box is not None
        if not measured and self.auto_size.isChecked() and self.editor.models:
            box = self.editor.estimated_patch(radius or self.radius.value())
        elif not measured:
            f = self.frame
            size, radius = size or self.size.value(), radius or self.radius.value()
            x, y = f["cx"], radius + size * f["dy"]
            box = (x-size*f["kx"]/2, x+size*f["kx"]/2, y-size*f["ky"]/2, y+size*f["ky"]/2)
        layers.set_patch(tuple(box), measured, self.editor.ring)
        self.editor.sync_texture()
        if layers.photos:
            self.ctx.canvas.show_disc_texture(QPixmap.fromImage(layers.ink))

    def _label(self, text, x, y, color, size=2.5):
        """Text centred above (x, y) on the disc, kept on the canvas."""
        item = self.ctx.canvas.add_overlay_text(text, x, y, color, size)
        w = item.boundingRect().width()
        item.setPos(min(max(x - w / 2, -64.0), 64.0 - w), -y)
        return item

    def _draw(self):
        self._editor_context()
        c = self.ctx.canvas
        c.clear_overlays()
        if self.engine() == "window":
            c.show_content(False)
            c.add_overlay_text("Whole disc: the entire recordable ring is written", -30, -63, "#ffcc66", 3)
            self._draw_disc_list()
            return
        info = self.preview_info if self.preview_current() else None
        size, radius = self._frame_size()
        a = self.angle_deg()
        key = self._panel_key()
        listed = next((e for e in self.holograms if e.get("key") == key and e.get("box")
                       and e.get("target_mm") and e.get("radius_mm")), None)
        if listed and not info:
            size, radius = listed["target_mm"], listed["radius_mm"]
            self._set_frame(listed["box"], size, radius)
        if info and info.get("box_canvas_mm"):
            self._learn_frame(info)
            x0, x1, y0, y1 = info["box_canvas_mm"]
            c.show_content(True)
            c.set_editable(True)
            c.set_placement(Placement(*to_disc(0.5 * (x0 + x1), 0.5 * (y0 + y1), a), x1 - x0, y1 - y0, a))
            r = (info.get("design") or {}).get("center_mm", [0, 0])[1]
            c.add_overlay_path([to_disc(-1.5, r, a), to_disc(1.5, r, a)], "#66c2ff", 0.3)
            c.add_overlay_path([to_disc(0, r - 1.5, a), to_disc(0, r + 1.5, a)], "#66c2ff", 0.3)
            self._label("patch footprint (from the preview)", *to_disc(0.5 * (x0 + x1), y1 + 4, a), "#ffcc66")
            self.size_note.setText("The dashed frame is the patch the engine will write. Drag it along its line "
                                   "from the hub, or scale it with the mouse wheel, to set the size and the position "
                                   "by hand.")
        elif size and radius:
            f = self.frame
            c.show_content(True)
            c.set_editable(True)
            c.set_placement(Placement(*to_disc(f["cx"], radius + f["dy"] * size, a), f["kx"] * size, f["ky"] * size, a))
            if listed:
                c.frame.setVisible(False)  # keep the draggable content, but draw only the saved outline
                self.size_note.setText("On the disc list. Drag a yellow corner to resize directly, or change the "
                                       "settings here and press Replace.")
            else:
                self._label("estimated footprint: run Preview target",
                            *to_disc(f["cx"], radius + (f["dy"] + 0.5 * f["ky"]) * size + 4, a), "#ff9e64")
                self.size_note.setText("Estimated frame: Preview target measures the real footprint and checks that it "
                                       "fits the ring and the band of the burner.")
        else:
            c.show_content(False)
            c.add_overlay_text("Largest that fits: run Preview target to see the footprint", -40, 62, "#ffcc66", 2.5)
            self.size_note.setText("The engine makes the target as large as the recordable ring allows; Preview "
                                   "target shows how large.")
        if a:
            self.size_note.setText(self.size_note.text() + f" Written at {clock(a)}: turn the disc until the "
                                   "hologram is at the top to see it.")
        if not listed and c.content.isVisible() and size and radius:
            self._draft_corners(size, radius)
        self._draw_mix(info, size, radius)
        self._draw_disc_list()

    def _draft_corners(self, size, radius):
        c = self.ctx.canvas
        poly = c.placement.corners()
        outline = c.add_overlay_path(poly, "#ffcc66", 0.25, closed=True, dashed=True)
        add_corners(outline, poly, self.angle_deg(), radius, size, lambda mm: self._resize_panel(mm, radius))

    def _resize_panel(self, size, radius):
        self._restore_patch(dict(width=size, radius=radius, auto_size=False, auto_radius=False))

    def _frame_moved(self, p):
        if not self.active or self.engine() != "patch" or self.ctx.tab.busy():
            return
        f, a = self.frame, self.angle_deg()
        size = max(2.0, p.width_mm / f["kx"])
        _, y = to_local(p.x_mm, p.y_mm, a)
        radius = y - f["dy"] * size
        for w in (self.auto_size, self.auto_radius, self.size, self.radius):
            w.blockSignals(True)
        self.auto_size.setChecked(False)
        self.auto_radius.setChecked(False)
        self.size.setValue(size)
        self.radius.setValue(radius)
        for w in (self.auto_size, self.auto_radius, self.size, self.radius):
            w.blockSignals(False)
        self.size.setEnabled(True)
        self.radius.setEnabled(True)
        self._pending_frame = size, radius, y + 0.5 * p.height_mm + 4
        if not self._gesture:
            self._redraw_frame()
        elif not self._frame_timer.isActive():
            self._frame_timer.start()

    def _redraw_frame(self):
        self._frame_timer.stop()
        size, radius, label_y = self._pending_frame
        self._show_angle()
        self._disc_note()
        self.ctx.canvas.clear_overlays()
        self._label("estimated footprint: run Preview target", *to_disc(self.frame["cx"], label_y, self.angle_deg()),
                    "#ff9e64")
        self._draft_corners(size, radius)
        self._draw_mix(None, size, radius)
        self._draw_disc_list()
        self.changed.emit()

    def _learn_frame(self, info):
        """How the patch's footprint relates to the target's size and the patch centre, from a preview."""
        box, fitted = info.get("box_canvas_mm"), info.get("fitted") or {}
        size = fitted.get("size_mm") or (self.size.value() if not self.auto_size.isChecked() else None)
        r = ((info.get("design") or {}).get("center_mm") or [0, None])[1]
        if not box or not size or r is None:
            return
        self._set_frame(box, size, r)

    def _set_frame(self, box, size, r):
        x0, x1, y0, y1 = box
        self.frame = {"kx": (x1 - x0) / size, "ky": (y1 - y0) / size, "dy": (0.5 * (y0 + y1) - r) / size,
                      "cx": 0.5 * (x0 + x1)}

    # ---- several holograms on one disc ----------------------------------------------------------------------
    @staticmethod
    def _list_path():
        return paths.user_dir() / "disc_holograms" / "holograms.json"

    def _load_list(self):
        try:
            data = json.loads(self._list_path().read_text(encoding="utf-8"))
            self.holograms = [e for e in data.get("holograms", []) if isinstance(e, dict) and e.get("args")]
            for e in self.holograms:
                e["measured"] = False
                # Older lists only stored manual dimensions. Automatic fits need a new measurement.
                placement = e.get("placement") or {}
                size = placement.get("size_mm")
                center = placement.get("center_mm")
                if e.get("box") and size and center and center[1] is not None:
                    e.setdefault("target_mm", size)
                    e.setdefault("radius_mm", center[1])
            self.priority.blockSignals(True)
            self.priority.setChecked(data.get("hologram_priority") is True)
            self.priority.blockSignals(False)
        except FileNotFoundError:
            pass
        except (OSError, ValueError, AttributeError) as exc:
            self.ctx.log.append(f"The list of holograms could not be read: {exc}")
        else:
            try:
                self._prune_folders(self.holograms)
            except OSError as exc:
                self.ctx.log.append(f"Old hologram files could not be removed: {exc}")
        self._refresh_list()

    def _save_list(self):
        path = self._list_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            data = {"format": "discimagerealholo-disc-holograms", "version": 1,
                    "hologram_priority": self.priority.isChecked(), "holograms": self.holograms}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
            tmp.replace(path)
        except OSError as e:
            self.ctx.log.append(f"The list of holograms could not be saved: {e}")

    def _panel_key(self):
        """What makes the panel's hologram what it is (to tell whether it is on the disc list)."""
        try:
            args = self.engine_args(preview_only=True)
        except ValueError:
            args = []
        scene = getattr(self.editor, "revision", 0) if self.uses_editor() else 0
        return json.dumps([self.engine(), args, scene])

    def _selected(self):
        row = self.disc_list.currentRow()
        return self.holograms[row] if 0 <= row < len(self.holograms) else None

    def _list_buttons(self):
        patch = self.engine() == "patch"
        self.add_btn.setEnabled(patch and len(self.holograms) < MAX_HOLOGRAMS)
        self.add_btn.setToolTip("Add the hologram set up in the panel to the disc (its 3D scene is saved with it)."
                                if patch else "Only patch holograms can share a disc: a whole-disc window uses "
                                              "the entire ring.")
        chosen = self._selected() is not None
        self.replace_btn.setEnabled(patch and chosen)
        self.load_btn.setEnabled(chosen)
        self.remove_btn.setEnabled(chosen)
        row = self.disc_list.currentRow()
        self.priority.setEnabled(len(self.holograms) > 1)
        self.up_btn.setEnabled(row > 0)
        self.down_btn.setEnabled(chosen and row < len(self.holograms) - 1)
        self.fit_btn.setEnabled(len(self.holograms) > 1)
        self.disc_preview_btn.setEnabled(bool(self.holograms))

    def _refresh_list(self, select=None):
        row = self.disc_list.currentRow() if select is None else select
        self.disc_list.blockSignals(True)
        self.disc_list.clear()
        bad = self._overlapping()
        infos = (self.disc_preview or {}).get("patches", [])
        for i, e in enumerate(self.holograms):
            box = e.get("box")
            size = (f", {box[1] - box[0]:.0f} \u00d7 {box[3] - box[2]:.0f} mm" + ("" if e.get("measured")
                                                                                 else " (estimated)")) if box else \
                ", size not known yet (Preview the whole disc)"
            text = f"{i + 1}. {e['label']} at {clock(e['angle_deg'])}{size}"
            if i in bad:
                if not self.priority.isChecked():
                    text += " \u2014 OVERLAPS" if infos else " \u2014 possible overlap"
                elif not infos:
                    text += " \u2014 check priority"
                elif infos[i].get("covered"):
                    text += " \u2014 FULLY COVERED"
                elif infos[i].get("shared"):
                    text += f" \u2014 {100 * sum(infos[i]['shared'].values()) / infos[i]['frame_count']:.1f}% clipped"
            self.disc_list.addItem(text)
        self.disc_list.setCurrentRow(min(row, len(self.holograms) - 1) if self.holograms else -1)
        self.disc_list.blockSignals(False)
        self._list_buttons()
        self._disc_note()

    def _disc_note(self):
        n = len(self.holograms)
        if not n:
            self.disc_note.setText("")
            return
        text = [f"Compute writes these {n} hologram{'s' if n > 1 else ''} into one image, one after the other "
                "(about as long as computing each on its own)."]
        if self._panel_key() not in {e.get("key") for e in self.holograms}:
            text.append("The hologram in the panel is not on the list: press Add to disc to include it.")
        if any(not (e.get("box") and e.get("target_mm") and e.get("radius_mm")) for e in self.holograms):
            text.append("Preview the whole disc to enable corner resizing for older rows.")
        if self.disc_preview:
            text.extend(self._disc_problems() or self._clip_notes() or ["Whole disc checked: no overlap."])
        elif n > 1:
            if self._overlapping():
                text.append("Possible overlap. Resize, auto-fit or use list priority.")
            text.append("Compute checks the whole disc before optimising.")
        self.disc_note.setText(" ".join(text))

    def _list_selected(self, *_):
        self._list_buttons()
        if self.active:
            self._draw()

    def _move_hologram(self, step):
        row = self.disc_list.currentRow()
        dest = row + step
        if row >= 0 and 0 <= dest < len(self.holograms):
            self.holograms.insert(dest, self.holograms.pop(row))
            self._list_changed(dest)

    def _default_label(self):
        key = self.effect_key()
        if key == "cubes":
            return "Cubes"
        if key == "lineset":
            p = self.lineset_file.path()
            return p.stem if p else "Drawing"
        if self.scene_source.currentData() == "file":
            p = self.scene_path()
            return p.stem if p else "Scene"
        names = [m.name for m in getattr(self.editor, "models", [])]
        return ", ".join(names[:3]) + (", ..." if len(names) > 3 else "") if names else "Scene"

    def _snapshot(self):
        out = {}
        for name in STATE_WIDGETS:
            w = getattr(self, name)
            if isinstance(w, QComboBox):
                out[name] = w.currentData()
            elif isinstance(w, QCheckBox):
                out[name] = w.isChecked()
            elif isinstance(w, FileRow):
                out[name] = w.edit.text()
            else:
                out[name] = w.value()
        return out

    def _restore(self, state):
        for name in STATE_WIDGETS:
            if name not in state or name == "position_deg":
                continue
            w, v = getattr(self, name), state[name]
            if isinstance(w, QComboBox):
                i = w.findData(v)
                if i >= 0:
                    w.setCurrentIndex(i)
            elif isinstance(w, QCheckBox):
                w.setChecked(bool(v))
            elif isinstance(w, FileRow):
                w.edit.setText(v or "")
            elif isinstance(w, QSpinBox):
                w.setValue(int(v))
            else:
                w.setValue(float(v))
        self._set_angle(state.get("position_deg", 0.0))

    # ---- undo and redo --------------------------------------------------------------------------------------
    def _undo_capture(self):
        return {"widgets": self._snapshot(), "holograms": copy.deepcopy(self.holograms),
                "priority": self.priority.isChecked(), "row": self.disc_list.currentRow(),
                "scene": self.editor.undo_state() if self.editor is not None else None}

    def _undo_key(self, state):
        """What an undo step changes: not the selection, nor what a preview measured."""
        holograms = [{k: v for k, v in e.items() if k not in ("measured", "key")} for e in state["holograms"]]
        scene = self.editor.undo_key(state["scene"]) if state["scene"] is not None and self.editor else None
        return json.dumps([state["widgets"], holograms, state["priority"], scene], sort_keys=True, default=str)

    def _undo_label(self, old, new):
        """Quick edits of the same controls (typing a number, the mouse wheel on one model) make one step; list
        changes, models added or removed do not."""
        if old["holograms"] != new["holograms"] or old["priority"] != new["priority"]:
            return None
        scene = False
        if old["scene"] is not None and new["scene"] is not None:
            (a, light_a), (b, light_b) = self.editor.undo_key(old["scene"]), self.editor.undo_key(new["scene"])
            if len(a) != len(b):
                return None
            models = [(i, tuple(sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))))
                      for i, (x, y) in enumerate(zip(a, b)) if x != y]
            if len(models) > 1 or (models and light_a != light_b):
                return None
            scene = models[0] if models else ("lighting",) if light_a != light_b else False
        return tuple(k for k, v in new["widgets"].items() if old["widgets"].get(k) != v), scene

    def _undo_restore(self, state):
        self._restore(state["widgets"])
        if state["scene"] is not None and self.editor is not None:
            self.editor.restore_undo_state(state["scene"])
        self.holograms = copy.deepcopy(state["holograms"])
        self.priority.blockSignals(True)
        self.priority.setChecked(state["priority"])
        self.priority.blockSignals(False)
        self._list_changed(state["row"])

    def history(self, undo):
        """Edit > Undo (Ctrl+Z) and Redo (Ctrl+Y): the Classic photos of the 3D scene while their tool is chosen,
        else the panel's settings, the 3D models and the disc list."""
        if self.ctx.tab.busy():
            return False
        layers = self.editor.layers if self.editor is not None else None
        if layers is not None and not layers.isHidden() and layers.tool.currentIndex() == 1:
            return layers.history(undo)
        self._undo_timer.stop()
        return self.undo.step(undo)

    def _gesture_started(self):
        if self.active and not self._gesture:
            self._gesture = True
            self.undo.begin()

    def _gesture_finished(self):
        if self._gesture:
            self.flush_pending()
            self._gesture = False
            self.undo.end()

    def flush_pending(self):
        if self.editor is not None and self.editor.view is not None:
            self.editor.view.flush_drag()
        if self._frame_timer.isActive():
            self._redraw_frame()

    @staticmethod
    def _prune_folders(holograms):
        """Delete the folders of holograms no longer on the list and the scenes a Replace left behind. Removing or
        replacing a row keeps its files, so that undo can bring the row back; they go when the list is next loaded."""
        root = paths.user_dir() / "disc_holograms"
        if not root.is_dir():
            return
        listed = {e.get("id") for e in holograms}
        used = {os.path.normcase(str(Path(a).resolve())) for e in holograms for a in e.get("args", [])
                if isinstance(a, str) and a.lower().endswith(".xml")}
        for folder in root.iterdir():
            if not folder.is_dir() or not re.fullmatch(r"[0-9a-f]{12}", folder.name):
                continue
            if folder.name not in listed:
                shutil.rmtree(folder, ignore_errors=True)
                continue
            scenes = folder / "scene"
            for f in (scenes.iterdir() if scenes.is_dir() else ()):
                stem = re.match(r"(scene(?:-[0-9a-f]{6})?)[._]", f.name)
                if f.is_file() and stem and os.path.normcase(str((scenes / f"{stem[1]}.xml").resolve())) not in used:
                    f.unlink(missing_ok=True)

    def _entry(self, ident, label):
        """The panel's hologram as an entry of the disc list; its 3D scene is written into its own folder."""
        if self.engine() != "patch":
            raise ValueError("Only patch holograms can share a disc: a whole-disc window uses the entire ring.")
        probs = [p for p in self._panel_problems(preview=True) if "calibration" not in p.lower()]
        if probs:
            raise ValueError("\n".join(probs))
        layers = self._mixed()
        if layers is not None and layers.photos:
            raise ValueError("Classic photos cannot be mixed with several holograms on one disc. Remove the photos "
                             "from the 3D scene first.")
        folder = paths.user_dir() / "disc_holograms" / ident
        folder.mkdir(parents=True, exist_ok=True)
        # a new name for every export: the scene a replaced row used stays as it was, for undo
        scene = self._scene_for(folder, f"scene-{uuid.uuid4().hex[:6]}")
        m = self.method_key()
        info = self.preview_info if self.preview_current() else None
        size, radius = self.size.value(), self.radius.value()
        measured = bool(info and info.get("box_canvas_mm"))
        if measured:
            box = list(info["box_canvas_mm"])
            size = (info.get("fitted") or {}).get("size_mm", size)
            radius = info["design"]["center_mm"][1]
        else:
            if self.auto_radius.isChecked():
                radius = 40.0
            f = self.frame
            cy = radius + f["dy"] * size
            box = [f["cx"] - 0.5 * f["kx"] * size, f["cx"] + 0.5 * f["kx"] * size,
                   cy - 0.5 * f["ky"] * size, cy + 0.5 * f["ky"] * size]
        return {"id": ident, "label": label, "angle_deg": self.angle_deg(), "effect": self.effect_key(),
                "method": m, "args": self.engine_args(scene_xml=scene),
                "target_mm": size, "radius_mm": radius,
                "passes": self.passes.value() + (1 if m in GS_METHODS else 0), "box": box, "measured": measured,
                "folder": str(folder), "widgets": self._snapshot(),
                "editor": self.editor.state() if self.uses_editor() else None, "parameters": self.parameters(),
                "placement": self.placement(), "key": self._panel_key()}

    def _add_hologram(self):
        if len(self.holograms) >= MAX_HOLOGRAMS:
            return
        try:
            e = self._entry(uuid.uuid4().hex[:12], self._default_label())
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Add to disc", str(exc))
            return
        self.holograms.append(e)
        self._list_changed(len(self.holograms) - 1)

    def _replace_hologram(self):
        old = self._selected()
        if old is None:
            return
        try:
            e = self._entry(old["id"], old["label"])
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Replace", str(exc))
            return
        row = self.disc_list.currentRow()
        self.holograms[row] = e
        self._list_changed(row)

    def _edit_hologram(self):
        e = self._selected()
        if e is None:
            return
        with self.undo.hold():
            self._restore(e.get("widgets") or {})
            if e.get("editor"):
                self._sync_editor_tab()
                if self.editor is not None:
                    errors = self.editor.load_state(e["editor"])
                    if errors:
                        QMessageBox.warning(self, "Edit", "\n".join(errors))
            e["key"] = self._panel_key()
            self._disc_note()
            self._draw()

    def _remove_hologram(self):
        e = self._selected()
        if e is None:
            return
        row = self.disc_list.currentRow()
        del self.holograms[row]          # its folder stays until the list is next loaded, for undo
        self._list_changed(row)

    def _rename_hologram(self, item):
        row = self.disc_list.row(item)
        if not 0 <= row < len(self.holograms):
            return
        text, ok = QInputDialog.getText(self, "Rename", "Name of the hologram:", text=self.holograms[row]["label"])
        if ok and text.strip():
            self.holograms[row]["label"] = text.strip()
            self._list_changed(row)

    def _list_changed(self, row=None):
        self.disc_preview = None
        self._save_list()
        self._refresh_list(row)
        if self.active:
            self._draw()
        self.changed.emit()

    def _footprints(self):
        return [footprint(e["box"], e["angle_deg"]) if e.get("box") else None for e in self.holograms]

    def _overlapping(self):
        """Indices of the holograms whose footprints overlap another's."""
        if self.disc_preview is not None:
            return shared_rows(self.disc_preview["patches"])
        polys, out = self._footprints(), set()
        for i in range(len(polys)):
            for j in range(i + 1, len(polys)):
                if polys[i] is None or polys[j] is None:
                    continue
                if overlap(polys[i], polys[j]):
                    out.update((i, j))
        return out

    def _draw_disc_list(self):
        c = self.ctx.canvas
        bad, sel = self._overlapping(), self.disc_list.currentRow()
        priority = self.priority.isChecked()
        outlines = []
        for i, (e, poly) in enumerate(zip(self.holograms, self._footprints())):
            if poly is None:
                continue
            col = "#9be37a" if i == sel else "#8fb8e0"
            if i in bad and not priority:
                col = "#ff6b5e"
            outline = c.add_overlay_path(poly, col, 0.4 if i == sel else 0.3, closed=True, dashed=not e.get("measured"))
            if i in bad:
                for other in outlines:
                    cut = outline.path().intersected(other.path())
                    if not cut.isEmpty():
                        fill = QColor("#ffaf40" if priority else "#ff6b5e")
                        fill.setAlpha(110)
                        item = c.scene().addPath(cut, Qt.NoPen, fill)
                        item.setParentItem(outline)
                        item.setAcceptedMouseButtons(Qt.NoButton)
            outlines.append(outline)
            if e.get("target_mm") and e.get("radius_mm"):
                outline.setZValue(14 if i == sel else 13)
                add_corners(outline, poly, e["angle_deg"], e["radius_mm"], e["target_mm"],
                            lambda size, row=i: self._resize_saved(row, size))
            x0, x1, y0, y1 = e["box"]
            self._label(f"{i + 1}. {e['label']} ({clock(e['angle_deg'])})",
                        *to_disc(0.5 * (x0 + x1), 0.5 * (y0 + y1) + 1.5, e["angle_deg"]), col, 2)

    def _resize_saved(self, row, size):
        entries = self.holograms.copy()
        entries[row] = resized(entries[row], size)
        self._apply_sizes(entries)
        self._list_changed(row)

    def _apply_sizes(self, entries):
        """Keep the current controls in sync only if they still show a resized entry, not an unsaved edit."""
        key = self._panel_key()
        for old, new in zip(self.holograms, entries):
            if old.get("key") == key and old["widgets"] != new["widgets"]:
                self.marker.setValue(new["widgets"]["marker"])
                self._resize_panel(new["target_mm"], new["radius_mm"])
                new["key"] = self._panel_key()
                break
        self.holograms = entries

    @staticmethod
    def _measure(entries, infos):
        by_id = {info["id"]: info for info in infos}
        measured = []
        for e in entries:
            info = by_id[e["id"]]
            fitted = info.get("fitted") or {}
            center = (info.get("design") or {}).get("center_mm")
            measured.append(dict(e, box=info["box_canvas_mm"], measured=True,
                                 target_mm=fitted.get("size_mm") or e["widgets"]["size"],
                                 radius_mm=center[1] if center else e["widgets"]["radius"]))
        return measured

    def _learn_disc(self, infos):
        """Measured footprints of the list's holograms, from a whole-disc preview or computation."""
        self.undo.commit(self._undo_label)          # an edit (an auto-fit) is a step; the measurement is not
        self.holograms = self._measure(self.holograms, infos)
        self._save_list()
        self._refresh_list()
        if self.active:
            self._draw()
        self.undo.rebase()

    # ---- the job --------------------------------------------------------------------------------------------
    def default_name(self):
        key = self.effect_key()
        if key == "lineset" and self.lineset_file.path():
            return self.lineset_file.path().stem + "_hologram"
        return {"cubes": "cubes_hologram", "lineset": "drawing_hologram", "scene": "scene_hologram",
                "window": "window_hologram"}[key]

    def scene_path(self):
        if self.scene_source.currentData() == "file":
            return self.scene_file.path()
        return None

    def problems(self, *, preview=False):
        if self.holograms and not preview:
            return self._disc_problems()
        return self._panel_problems(preview)

    def _disc_inputs(self):
        out = []
        for i, e in enumerate(self.holograms):
            args = [str(a) for a in e["args"]]
            target = args[args.index("--target") + 1] if "--target" in args else "cubes"
            if target != "cubes" and not Path(target).is_file():
                out.append(f"Hologram {i + 1} ({e['label']}): {target} is missing. Edit it and press Replace, or "
                           "remove it.")
        cal = self.ctx.picker.calibration()
        if cal is not None and not (self.ctx.picker.media_ids() or cal.mids):
            out.append("The calibration names no disc code (MID): insert the disc or add its MID to the calibration.")
        return out

    def _disc_problems(self):
        out = self._disc_inputs()
        # Rectangles are a visual estimate. Only a current frame check can block a job for overlap.
        infos = (self.disc_preview or {}).get("patches", [])
        for i, info in enumerate(infos):
            if info.get("in_band") is False:
                out.append(f"Hologram {i + 1} ({info['label']}): its grating periods do NOT fit the band "
                           "the burner writes. Edit it: change the lamp angle, the viewing zone or the size.")
            if info.get("covered"):
                out.append(f"Hologram {i + 1} ({info['label']}) is completely covered. Move it or use Auto-fit.")
        if not self.priority.isChecked():
            bad = sorted(shared_rows(infos))
            if bad:
                out.append("Holograms " + ", ".join(str(i + 1) for i in bad) + " overlap. Resize, use Auto-fit "
                           "or enable list priority.")
        return out

    def _panel_problems(self, preview=False):
        out = []
        key = self.effect_key()
        if key == "lineset":
            p = self.lineset_file.path()
            if p is None:
                out.append("Choose the line-set file.")
            elif not p.is_file():
                out.append(f"{p} does not exist.")
        if self.is_scene():
            if self.scene_source.currentData() == "file":
                p = self.scene_file.path()
                if p is None:
                    out.append("Choose the Mitsuba scene file.")
                elif not p.is_file():
                    out.append(f"{p} does not exist.")
            elif self.editor is None:
                out.append(self.editor_error or "Open the 3D scene tab and add models.")
            else:
                out += self.editor.problems()
        g = self.ctx.picker.geometry()
        if self.effect_key() == "scene" and self.max_depth.value() <= self.near.value():
            out.append("The Deepest point must be farther than the Nearest depth (negative values are in front of "
                       "the disc).")
        layers = self._mixed()
        if layers is not None and layers.photos:
            if self.angle_deg():
                out.append("Classic photos can only be mixed with one hologram at 12 o'clock: set the position to "
                           "12 o'clock or remove the photos.")
            if g is not None and g.twist_deg_per_mm:
                out.append("Mixed DVDs need a calibration without radial twist.")
            if any(not Path(p[0]).is_file() for p in layers.photos):
                out.append("A Classic photo is missing. Remove it or restore its source file.")
            if not preview and not layers.priority.isChecked() and layers.conflicts():
                out.append(("Overlap in the measured patch. " if layers.measured else "Possible overlap in the "
                            "estimated patch. Use Preview target for an exact check. ") +
                           "Move photos or enable 'Give hologram priority'.")
        cal = self.ctx.picker.calibration()
        if cal is not None and not (self.ctx.picker.media_ids() or cal.mids):
            out.append("The calibration names no disc code (MID): insert the disc or add its MID to the calibration.")
        if g is not None and self.engine() == "patch" and not self.auto_radius.isChecked():
            size, radius = self._frame_size()
            if radius is not None and not (g.inner_mm < radius < g.outer_mm):
                out.append("The patch centre must lie inside the recordable ring.")
        return out

    def warnings(self):
        if self.holograms:
            return self._disc_warnings()
        out = []
        if self.editor is not None and self.editor.layers.photos and self._mixed() is None:
            out.append("Your Classic photos are kept in the editor but are NOT included in this job. To include "
                       "them, use Patch: 3D scene (path tracing) with the 3D scene editor.")
        if self.engine() == "patch" and not self.preview_current():
            out.append("The target has not been previewed with these settings: if it does not fit the disc, the "
                       "engine stops with a message after the first stage.")
        m = self.method_key()
        if m in GS_METHODS and self.passes.value() < 20:
            out.append(f"Only {self.passes.value()} Gerchberg-Saxton passes: the brightness along the lines may stay "
                       "uneven.")
        if m == "mpgs":
            if self.passes.value() < 2 * self.layers.value():
                out.append(f"{self.passes.value()} passes for {self.layers.value()} depth layers: each layer is "
                           "constrained at most a few times.")
            out.append("Multi-plane Gerchberg-Saxton is experimental: compare its result with the 3D weighted "
                       "Gerchberg-Saxton before burning.")
        if self.engine() == "window":
            out.append("A whole-disc window takes a long time (tens of minutes or more) and the whole graphics card.")
        if self.uses_editor():
            out += self.editor.warnings()
        return out

    def _disc_warnings(self, *, mixed=False):
        out = []
        n = len(self.holograms)
        if not mixed and self._panel_key() not in {e.get("key") for e in self.holograms}:
            out.append(f"Compute writes the {n} hologram{'s' if n > 1 else ''} of the list 'Holograms on this disc'. "
                       "The hologram set up in the panel is NOT on it: press Add to disc to include it.")
        if self.priority.isChecked() and self._overlapping():
            out.append("Priority: earlier rows keep shared frames. Lower rows lose recording area and may look "
                       "dimmer or incomplete.\n" + "\n".join(self._clip_notes()))
        angles = [e["angle_deg"] for e in self.holograms]
        if any(abs((a - b) % 360.0 - 180.0) < 1.0 for i, a in enumerate(angles) for b in angles[i + 1:]):
            out.append("Two holograms face each other across the hub: each can show a faint, mirrored ghost of the "
                       "other when lit.")
        if self.editor is not None and self.editor.layers.photos:
            out.append("Photos in the 3D editor are not included with this list. Add them via Classic > Add to "
                       "Mixed disc for a mixed DVD.")
        weak = [str(i + 1) for i, e in enumerate(self.holograms)
                if e.get("method") in GS_METHODS and e.get("passes", 0) < 21]
        if weak:
            out.append(f"Hologram(s) {', '.join(weak)} have fewer than 20 Gerchberg-Saxton passes: the brightness "
                       "along the lines may stay uneven.")
        return out

    def engine_args(self, preview_only=False, scene_xml=None):
        """The engine script's options for the current settings."""
        key, m = self.effect_key(), self.method_key()
        args = ["--wavelength", self.wavelength.value(), "--eye-distance", self.eye_distance.value(),
                "--eyebox", self.eyebox.value(), "--lamp-distance", self.lamp_distance.value(),
                "--seed", self.seed.value()]
        scene = scene_xml or self.scene_path() or "<scene from the editor>"
        if self.engine() == "window":
            args = ["--scene", scene] + args
            args += ["--mm-per-unit", 1000, "--max-depth", self.max_depth.value(), "--max-front",
                     self.max_front.value(), "--eye-samples", self.eye_samples.value(), "--spp", self.spp.value(),
                     "--channel", self.channel.currentData(), "--max-bounces", self.bounces.value()]
            if self.editor is not None and self.scene_source.currentData() == "editor":
                args += ["--describe", self.editor.describe()]
        else:
            if key == "cubes":
                target = "cubes"
            elif key == "lineset":
                target = str(self.lineset_file.path() or "")
            else:
                target = scene
            args = ["--target", target] + args
            args += ["--outer", 0 if self.auto_size.isChecked() else round(self.size.value(), 3),
                     "--radius", 0 if self.auto_radius.isChecked() else round(self.radius.value(), 3),
                     "--near", self.near.value()]
            if not self.auto_angle.isChecked():
                args += ["--carrier-u", round(math.sin(math.radians(self.angle.value())), 6)]
            if self.angle_deg():
                args += ["--angle", round(self.angle_deg(), 3)]
            if key == "cubes":
                args += ["--inner-ratio", self.inner_ratio.value(), "--yaw", self.yaw.value(),
                         "--pitch", self.pitch.value(), "--marker", self.marker.value()]
            elif key == "lineset":
                args += ["--yaw", self.ls_yaw.value(), "--pitch", self.ls_pitch.value(),
                         "--marker", self.marker.value()]
            else:
                args += ["--max-depth", self.max_depth.value(), "--eye-samples", self.eye_samples.value(),
                         "--spp", self.spp.value(), "--channel", self.channel.currentData(),
                         "--max-bounces", self.bounces.value()]
                if (self.near.value(), self.max_depth.value()) == DEPTH_PRESETS["through"]:
                    args.append("--center-depth")
            if m == "wgs-wire":
                args += ["--method", "wire", "--optimizer", "wgs"]
            elif m == "wgs-points":
                args += ["--method", "points", "--optimizer", "wgs"]
            elif m == "mpgs":
                args += ["--method", "points", "--optimizer", "mpgs", "--layers", self.layers.value()]
            elif m == "sgd":
                args += ["--method", "points", "--optimizer", "sgd"]
        if preview_only:
            return [str(a) for a in args]
        if m in GS_METHODS:
            args += ["--iterations", self.passes.value()]
        else:
            args += ["--amp-iters", self.passes.value()]
        args += ["--early-stop", self.tol.value(), "--patience", self.patience.value()]
        return [str(a) for a in args]

    def parameters(self):
        out = {"effect": self.effect_key(), "method": self.method_key(),
                "light": {"source": self.source_type.currentData(), "wavelength_nm": self.wavelength.value(),
                          "lamp_distance_mm": self.lamp_distance.value(),
                          "illumination_angle_deg": None if self.auto_angle.isChecked() else self.angle.value()},
                "viewing": {"eye_distance_mm": self.eye_distance.value(), "eyebox_mm": self.eyebox.value()},
                "optimisation": {"max_passes": self.passes.value(), "early_stop": self.tol.value(),
                                 "patience": self.patience.value(), "seed": self.seed.value()},
                "coordinates": "mm, seen from the recorded side: x right, y up, hub at the origin"}
        if self.method_key() == "mpgs":
            out["optimisation"]["depth_layers"] = self.layers.value()
        if self.uses_editor():
            out["scene"] = self.editor.state()
            mix = out["scene"].pop("classic_mix", None)
            if mix and self._mixed() is not None:
                out["classic_mix"] = mix
        elif self.is_scene():
            out["scene_file"] = str(self.scene_path() or "")
        return out

    def placement(self):
        if self.engine() == "window":
            return {"whole_disc": True}
        return {"center_mm": [0.0, None if self.auto_radius.isChecked() else round(self.radius.value(), 3)],
                "size_mm": None if self.auto_size.isChecked() else round(self.size.value(), 3),
                "auto_size": self.auto_size.isChecked(), "auto_center": self.auto_radius.isChecked(),
                "angle_deg": round(self.angle_deg(), 3), "clock": clock(self.angle_deg()),
                "frame": "center_mm as if at 12 o'clock; the patch is turned clockwise by angle_deg"}

    def _scene_for(self, folder, name):
        """The scene .xml for a scene effect: the chosen file, or the editor's models written into folder."""
        if not self.is_scene():
            return None
        if self.scene_source.currentData() == "file":
            return str(self.scene_file.path())
        if self.editor is None:
            raise ValueError(self.editor_error or "The 3D scene editor is not available.")
        return str(self.editor.export(Path(folder) / "scene", name, self.engine(),
                                      eye_distance_mm=self.eye_distance.value()))

    def request(self, out_dir, name, preview, disc=None, *, entries=None, pictures=None):
        """Write the worker's request: the panel's hologram, or (disc, by default when the list is not empty)
        every hologram of the disc list."""
        pick = self.ctx.picker
        cal, g = pick.calibration(), pick.geometry()
        if cal is None or g is None:
            raise ValueError("Choose the disc calibration.")
        calibration = {"id": cal.id, "media": pick.media(), "mids": list(pick.media_ids() or cal.mids),
                       "recorders": list(cal.recorders), "twist_deg_per_mm": g.twist_deg_per_mm,
                       "preset": g.to_dis()}
        entries = self.holograms if entries is None else entries
        if pictures or (bool(entries) if disc is None else disc):
            if not entries and not pictures:
                raise ValueError("Add holograms to the disc first.")
            req = {"engine": "patch", "out": str(out_dir), "name": name, "preview": preview,
                   "passes": max((e["passes"] for e in entries), default=0), "calibration": calibration, "args": [],
                   "patches": [{"id": e["id"], "label": e["label"], "angle_deg": e["angle_deg"], "args": e["args"],
                                "passes": e["passes"]} for e in entries],
                   "app_job": {"name": name, "target": "multi",
                               "method": ", ".join(dict.fromkeys(e["method"] for e in entries))},
                   "placement": {"holograms": [dict(e.get("placement") or {}, label=e["label"]) for e in entries]},
                   "parameters": {"hologram_priority": len(entries) > 1 and self.priority.isChecked(),
                                  "holograms": [dict(e.get("parameters") or {}, label=e["label"],
                                                    angle_deg=e["angle_deg"]) for e in entries]}}
            if pictures:
                req["pictures"] = pictures
        else:
            scene = self._scene_for(out_dir, name)
            m = self.method_key()
            passes = self.passes.value() + (1 if m in GS_METHODS else 0)
            req = {"engine": self.engine(), "out": str(out_dir), "name": name, "preview": preview, "passes": passes,
                   "calibration": calibration, "args": self.engine_args(scene_xml=scene),
                   "app_job": {"name": name, "target": self.effect_key(), "method": self.method_key()},
                   "placement": self.placement(), "parameters": self.parameters()}
        path = Path(out_dir) / f"{name}.request.json"
        path.write_text(json.dumps(req, indent=1), encoding="utf-8")
        return path

    def command(self, out_dir, name):
        script = paths.engine_script(*SCRIPT)
        req = self.request(out_dir, name, preview=False)
        return paths.worker_command(script, ["--request", req]), str(script.parent), paths.worker_environment(script)

    def finished(self, result):
        prev = result.get("previews") or {}
        self.ctx.target_view.set_path(prev.get("target"))
        self.setup_view.set_path(prev.get("layout"))
        if result.get("patches"):
            self.disc_preview = result
            self._learn_disc(result["patches"])
        if result.get("box_canvas_mm"):
            info = {k: result.get(k) for k in ("box_canvas_mm", "reserved_box_mm", "fitted", "design")}
            self._learn_frame(info)
            if info["reserved_box_mm"]:
                self.preview_info, self.preview_key = info, self.settings_key()
                self._draw()
        if result.get("trial"):
            QMessageBox.information(self, "Hologram", "This image is a trial and cannot be burned.")
        self.last_sidecar = result.get("sidecar")
        if result.get("early_stop"):
            self.ctx.log.append(f"Early stop: {result['early_stop']}")
        if self.last_sidecar and self.sim_auto.isChecked():
            self.ctx.log.append("Simulating the computed hologram (untick 'Simulate the result automatically' to skip).")
            QTimer.singleShot(0, self.simulate)
        return self.last_sidecar

    # ---- side tasks -----------------------------------------------------------------------------------------
    def preview(self):
        self.flush_pending()
        if self.ctx.picker.geometry() is None:
            QMessageBox.warning(self, "Preview", "Choose the disc calibration first.")
            return
        probs = [p for p in self.problems(preview=True) if "calibration" not in p.lower()]
        if probs:
            QMessageBox.warning(self, "Preview", "\n".join(probs))
            return
        folder = paths.user_dir() / "preview" / "hologram"
        folder.mkdir(parents=True, exist_ok=True)
        try:
            req = self.request(folder, "preview", preview=True, disc=False)
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "Preview", str(e))
            return
        key = self.settings_key()
        script = paths.engine_script(*SCRIPT)

        def done(result):
            self.preview_info, self.preview_key = result, key
            prev = result.get("previews") or {}
            self.ctx.target_view.set_path(prev.get("target"))
            self.setup_view.set_path(prev.get("layout"))
            self._show_angle()
            self._show_depth()
            self._draw()
            self.changed.emit()
            self.ctx.show_tab(self.ctx.canvas if self.engine() == "patch" else self.ctx.target_view)
        self.ctx.run_worker(paths.worker_command(script, ["--request", req]), str(script.parent),
                            paths.worker_environment(script), done, "Preview")

    def prepare_compute(self):
        if len(self.holograms) < 2 or self.disc_preview is not None:
            return True
        self._preview_entries(self.holograms, compute=True)
        return False

    def _clip_notes(self):
        notes = []
        for i, info in enumerate((self.disc_preview or {}).get("patches", [])):
            if info.get("shared"):
                lost = sum(info["shared"].values())
                notes.append(f"{i + 1}. {info['label']} at {info['clock']}: {lost:,} of {info['frame_count']:,} "
                             f"frames clipped ({100 * lost / info['frame_count']:.1f}%).")
        return notes

    def preview_disc(self):
        """Every hologram of the disc list built without optimising: measured footprints and an exact overlap check."""
        self._preview_entries(self.holograms)

    def _auto_fit(self):
        if self.disc_preview is not None:
            self._fit_step(self.holograms, self.disc_preview, 0)
        else:
            self._preview_entries(self.holograms, attempt=0)

    def _fit_step(self, entries, result, attempt):
        rows = shared_rows(result["patches"])
        if not rows:
            if any(info.get("in_band") is False for info in result["patches"]):
                QMessageBox.warning(self, "Auto-fit", "The result would be outside the burner's band. "
                                    "Check the lamp angle and viewing zone. Your sizes have not changed.")
                return
            self._apply_sizes(entries)
            self._show_disc_preview(result)
            return
        smaller = shrink_overlaps(entries, rows)
        if attempt >= 4 or all(smaller[i]["target_mm"] == entries[i]["target_mm"] for i in rows):
            QMessageBox.warning(self, "Auto-fit", "No fit found at these positions. Move the holograms farther "
                                "apart. Your saved sizes have not changed.")
            return
        self._preview_entries(smaller, attempt=attempt + 1)

    def _preview_entries(self, entries, *, attempt=None, compute=False):
        if not self.holograms:
            return
        title = "Preview the whole disc" if attempt is None else f"Auto-fit: checking layout {attempt + 1}"
        if self.ctx.picker.geometry() is None:
            QMessageBox.warning(self, title, "Choose the disc calibration first.")
            return
        probs = self._disc_inputs()
        if probs:
            QMessageBox.warning(self, title, "\n".join(probs))
            return
        folder = paths.user_dir() / "preview" / "disc"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            req = self.request(folder, "disc", preview=True, disc=True, entries=entries)
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, title, str(e))
            return
        script = paths.engine_script(*SCRIPT)

        def done(result):
            if attempt is not None:
                self._fit_step(self._measure(entries, result["patches"]), result, attempt)
            elif self._show_disc_preview(result) and compute:
                self.ctx.tab.compute()
        self.ctx.run_worker(paths.worker_command(script, ["--request", req]), str(script.parent),
                            paths.worker_environment(script), done, title)

    def _show_disc_preview(self, result):
        self.disc_preview = result
        self._learn_disc(result["patches"])
        prev = result.get("previews") or {}
        self.ctx.target_view.set_path(prev.get("target"))
        self.setup_view.set_path(prev.get("layout"))
        notes = self._disc_problems()
        if not self.priority.isChecked():
            notes.extend(result.get("overlaps", []))
        self.changed.emit()
        self.ctx.show_tab(self.ctx.canvas)
        if notes:
            QMessageBox.warning(self, "Preview the whole disc", "\n\n".join(notes))
        return not notes

    def simulate(self):
        sidecar = self.last_sidecar
        if not sidecar or not Path(sidecar).is_file():
            start = str(self.ctx.tab.job_dir().parent)
            sidecar, _ = QFileDialog.getOpenFileName(self, "Simulate a computed hologram", start,
                                                     "Hologram job (*.iso.json)")
            if not sidecar:
                return
        script = paths.engine_script(*SCRIPT)
        args = (["--simulate", sidecar] + (["--led"] if self.sim_led.isChecked() else [])
                + (["--white"] if self.sim_white.isChecked() else []))

        def done(result):
            images = result.get("images") or []
            if not images:
                self.ctx.log.append("The simulation wrote no picture.")
                return
            best = next((p for p in images if "views" in Path(p).name), images[0])
            self.ctx.sim_view.set_path(best)
            for p in images:
                self.ctx.log.append(f"Simulated: {p}")
            self.ctx.show_tab(self.ctx.sim_view)
        self.ctx.run_worker(paths.worker_command(script, args), str(script.parent), paths.worker_environment(script),
                            done, "Simulation")
