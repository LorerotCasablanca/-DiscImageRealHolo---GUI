"""Hologram mode: the realholo engines (DiscImageRealHoloDMD) run by engine/scripts/holo_job.py.

Patch holograms (make_cube_hologram.py) are drawn by one patch of the disc centred at 12 o'clock, x = 0; the engine
chooses the lamp angle (unless it is given) and, in auto mode, the largest size that fits the recordable ring. A
whole-disc window (make_window_hologram.py) uses the entire ring. Coordinates are in mm, seen from the recorded
(data) side: x right, y up, the hub at the origin.
"""
import json
import math
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QSizePolicy, QSpinBox,
                               QStackedWidget, QToolButton, QVBoxLayout, QWidget)

from ... import paths
from ..compute_tab import ModePanel
from ..disc_canvas import Placement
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
    ("Custom", None, None, None, None, None),
]
SOURCE_TYPES = [("laser", "Laser pointer (point source)"), ("led", "Red LED torch (small source)")]

# frame of the patch against the target's size, before a preview measured it (two cubes, the engine's defaults)
DEFAULT_FRAME = {"kx": 1.625, "ky": 1.44, "dy": -0.016, "cx": 0.0}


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
        self.near = dspin(0.5, 100, 6.0, " mm", 0.5, 1, "Depth of the target's point nearest to the disc, behind it.")
        self.max_depth = dspin(5, 300, 40.0, " mm", 5, 0, "Deepest point behind the disc. Patch scenes deeper than "
                                                          "this are compressed in depth.")
        self.max_front = dspin(0, 300, 100.0, " mm", 5, 0, "Whole disc: points farther than this in front of the "
                                                           "disc are left out.")
        f.addRow("Scene", self.scene_source)
        f.addRow("Scene file", self.scene_file)
        f.addRow("Colour channel", self.channel)
        f.addRow("Eye positions", self.eye_samples)
        f.addRow("Samples per point", self.spp)
        f.addRow("Light bounces", self.bounces)
        self.scene_form = f
        self.target_stack.addWidget(w)
        common = QFormLayout()
        common.addRow("Nearest depth", self.near)
        common.addRow("Deepest point", self.max_depth)
        common.addRow("Farthest in front", self.max_front)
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
                                    "difference.")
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
        self.size_box = QGroupBox("Size and position (patch at 12 o'clock)")
        f = QFormLayout(self.size_box)
        self.auto_size = QCheckBox("Largest that fits")
        self.auto_size.setChecked(True)
        self.size = dspin(2, 120, 22.0, " mm", 0.5, 2, "")
        row = QHBoxLayout()
        row.addWidget(self.auto_size)
        row.addWidget(self.size, 1)
        self.size_label = QLabel("Size")
        f.addRow(self.size_label, row)
        self.auto_radius = QCheckBox("Fitted")
        self.auto_radius.setChecked(True)
        self.auto_radius.setToolTip("Let the engine centre the patch in the ring (with a manual size: 40 mm).")
        self.radius = dspin(20, 60, 40.0, " mm", 0.5, 2, "Distance of the patch centre from the disc centre, straight "
                                                         "up (12 o'clock).")
        row = QHBoxLayout()
        row.addWidget(self.auto_radius)
        row.addWidget(self.radius, 1)
        f.addRow("Patch centre", row)
        self.size_note = QLabel()
        self.size_note.setWordWrap(True)
        self.size_note.setStyleSheet("color: #bcb3cc")
        f.addRow(self.size_note)
        lay.addWidget(self.size_box)

        # ---- optimisation
        box = QGroupBox("Optimisation")
        f = QFormLayout(box)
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
                    self.near, self.max_depth, self.max_front, self.eye_samples, self.spp, self.bounces):
            wdg.valueChanged.connect(self._edited)
        self.channel.currentIndexChanged.connect(self._edited)
        self.lineset_file.edit.textChanged.connect(self._edited)
        self.scene_file.edit.textChanged.connect(self._edited)
        for wdg in (self.passes, self.tol, self.patience, self.seed, self.layers):
            wdg.valueChanged.connect(lambda *_: self.changed.emit())
        ctx.canvas.placement_changed.connect(self._frame_moved)
        ctx.picker.changed.connect(self._geometry_edited)
        self._effect_changed()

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
        self.common_form.setRowVisible(self.near, patch)
        self.common_form.setRowVisible(self.max_front, not patch)
        self.common_form.setRowVisible(self.max_depth, self.is_scene())
        self.max_depth.setValue(150.0 if not patch else 40.0)
        self.auto_angle.setEnabled(patch)
        self.angle.setEnabled(patch and not self.auto_angle.isChecked())
        self.scene_form.setRowVisible(self.scene_file, self.scene_source.currentData() == "file")
        self.size_label.setText({"cubes": "Outer cube edge", "lineset": "Longest side", "scene": "Scene width"}
                                .get(key, "Size"))
        self.size.setToolTip({"cubes": "Edge of the outer cube.", "lineset": "Longest side of the drawing.",
                              "scene": "Width of the scene on the disc."}.get(key, ""))
        self._method_changed()
        if self.active:
            self._sync_editor_tab()
            self._draw()

    def _method_changed(self, *_):
        m = self.method_key()
        if m is None:
            return
        self.method_note.setText(METHOD[m][3])
        self.optim_form.setRowVisible(self.layers, m == "mpgs")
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
        self.source_type.setCurrentIndex(0 if p[1] == "laser" else 1)
        self.wavelength.setValue(p[2])
        self.lamp_distance.setValue(p[3])
        self.eye_distance.setValue(p[4])
        self.eyebox.setValue(p[5])
        for w in widgets:
            w.blockSignals(False)
        self._edited()

    def _light_edited(self, *_):
        current = (self.source_type.currentData(), self.wavelength.value(), self.lamp_distance.value(),
                   self.eye_distance.value(), self.eyebox.value())
        match = next((i for i, p in enumerate(LIGHT_PRESETS) if p[1] is not None and p[1:] == current),
                     len(LIGHT_PRESETS) - 1)
        self.light_preset.blockSignals(True)
        self.light_preset.setCurrentIndex(match)
        self.light_preset.blockSignals(False)
        self.sim_led.setChecked(self.source_type.currentData() == "led")
        self._edited()

    def _edited(self, *_):
        self.angle.setEnabled(self.engine() == "patch" and not self.auto_angle.isChecked())
        self.scene_form.setRowVisible(self.scene_file, self.scene_source.currentData() == "file")
        self._show_angle()
        if self.active:
            if self.editor is not None:
                self.editor.show_mixture(self.effect_key() == "scene" and self.uses_editor())
            self._draw()
        self.changed.emit()

    def _size_edited(self, *_):
        self.size.setEnabled(not self.auto_size.isChecked())
        self.radius.setEnabled(not self.auto_radius.isChecked())
        self._edited()

    def _geometry_edited(self):
        if self.active:
            self._draw()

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
        f = self.frame
        return Placement(f["cx"], p.y_mm, p.width_mm, p.width_mm * f["ky"] / f["kx"], 0.0)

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
        if layers is None:
            return
        self.editor.patch_settings = dict(width=self.size.value(), radius=self.radius.value(),
                                          auto_size=self.auto_size.isChecked(), auto_radius=self.auto_radius.isChecked())
        box = info.get("reserved_box_mm") if info else None
        measured = box is not None
        if not measured:
            f = self.frame
            size, radius = size or self.size.value(), radius or self.radius.value()
            x, y = f["cx"], radius + size * f["dy"]
            box = (x-size*f["kx"]/2, x+size*f["kx"]/2, y-size*f["ky"]/2, y+size*f["ky"]/2)
        layers.set_patch(tuple(box), measured, self.editor.ring)
        self.editor.sync_texture()
        if layers.photos:
            self.ctx.canvas.show_disc_texture(QPixmap.fromImage(layers.ink))

    def _draw(self):
        self._editor_context()
        c = self.ctx.canvas
        c.clear_overlays()
        if self.engine() == "window":
            c.show_content(False)
            c.add_overlay_text("Whole disc: the entire recordable ring is written", -30, -63, "#ffcc66", 3)
            return
        info = self.preview_info if self.preview_current() else None
        size, radius = self._frame_size()
        if info and info.get("box_canvas_mm"):
            x0, x1, y0, y1 = info["box_canvas_mm"]
            c.show_content(True)
            c.set_editable(True)
            c.set_placement(Placement(0.5 * (x0 + x1), 0.5 * (y0 + y1), x1 - x0, y1 - y0, 0.0))
            r = (info.get("design") or {}).get("center_mm", [0, 0])[1]
            c.add_overlay_path([(-1.5, r), (1.5, r)], "#66c2ff", 0.3)
            c.add_overlay_path([(0, r - 1.5), (0, r + 1.5)], "#66c2ff", 0.3)
            c.add_overlay_text("patch footprint (from the preview)", x0, y1 + 4, "#ffcc66", 2.5)
            self.size_note.setText("The dashed frame is the patch the engine will write. Drag it up or down, or "
                                   "scale it with the mouse wheel, to set the size and the position by hand.")
        elif size and radius:
            f = self.frame
            c.show_content(True)
            c.set_editable(True)
            c.set_placement(Placement(f["cx"], radius + f["dy"] * size, f["kx"] * size, f["ky"] * size, 0.0))
            c.add_overlay_text("estimated footprint: run Preview target", -22, radius + 0.5 * f["ky"] * size + 4,
                               "#ff9e64", 2.5)
            self.size_note.setText("Estimated frame: Preview target measures the real footprint and checks that it "
                                   "fits the ring and the band of the burner.")
        else:
            c.show_content(False)
            c.add_overlay_text("Largest that fits: run Preview target to see the footprint", -40, 62, "#ffcc66", 2.5)
            self.size_note.setText("The engine makes the target as large as the recordable ring allows; Preview "
                                   "target shows how large.")
        self._draw_mix(info, size, radius)

    def _frame_moved(self, p):
        if not self.active or self.engine() != "patch" or self.ctx.tab.busy():
            return
        f = self.frame
        size = max(2.0, p.width_mm / f["kx"])
        radius = p.y_mm - f["dy"] * size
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
        self._show_angle()
        self.ctx.canvas.clear_overlays()
        self.ctx.canvas.add_overlay_text("estimated footprint: run Preview target", -22,
                                         p.y_mm + 0.5 * p.height_mm + 4, "#ff9e64", 2.5)
        self._draw_mix(None, size, radius)
        self.changed.emit()

    def _learn_frame(self, info):
        """How the patch's footprint relates to the target's size and the patch centre, from a preview."""
        box, fitted = info.get("box_canvas_mm"), info.get("fitted") or {}
        size = fitted.get("size_mm") or (self.size.value() if not self.auto_size.isChecked() else None)
        r = ((info.get("design") or {}).get("center_mm") or [0, None])[1]
        if not box or not size or r is None:
            return
        x0, x1, y0, y1 = box
        self.frame = {"kx": (x1 - x0) / size, "ky": (y1 - y0) / size, "dy": (0.5 * (y0 + y1) - r) / size,
                      "cx": 0.5 * (x0 + x1)}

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
        layers = self._mixed()
        if layers is not None and layers.photos:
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
                "auto_size": self.auto_size.isChecked(), "auto_center": self.auto_radius.isChecked()}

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

    def request(self, out_dir, name, preview):
        pick = self.ctx.picker
        cal, g = pick.calibration(), pick.geometry()
        if cal is None or g is None:
            raise ValueError("Choose the disc calibration.")
        scene = self._scene_for(out_dir, name)
        m = self.method_key()
        passes = self.passes.value() + (1 if m in GS_METHODS else 0)
        req = {"engine": self.engine(), "out": str(out_dir), "name": name, "preview": preview, "passes": passes,
               "calibration": {"id": cal.id, "media": pick.media(), "mids": list(pick.media_ids() or cal.mids),
                               "recorders": list(cal.recorders), "twist_deg_per_mm": g.twist_deg_per_mm,
                               "preset": g.to_dis()},
               "args": self.engine_args(scene_xml=scene),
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
            req = self.request(folder, "preview", preview=True)
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "Preview", str(e))
            return
        key = self.settings_key()
        script = paths.engine_script(*SCRIPT)

        def done(result):
            self.preview_info, self.preview_key = result, key
            self._learn_frame(result)
            prev = result.get("previews") or {}
            self.ctx.target_view.set_path(prev.get("target"))
            self.setup_view.set_path(prev.get("layout"))
            self._show_angle()
            self._draw()
            self.changed.emit()
            self.ctx.show_tab(self.ctx.canvas if self.engine() == "patch" else self.ctx.target_view)
        self.ctx.run_worker(paths.worker_command(script, ["--request", req]), str(script.parent),
                            paths.worker_environment(script), done, "Preview")

    def simulate(self):
        sidecar = self.last_sidecar
        if not sidecar or not Path(sidecar).is_file():
            start = str(self.ctx.tab.job_dir().parent)
            sidecar, _ = QFileDialog.getOpenFileName(self, "Simulate a computed hologram", start,
                                                     "Hologram job (*.iso.json)")
            if not sidecar:
                return
        script = paths.engine_script(*SCRIPT)
        args = ["--simulate", sidecar] + (["--led"] if self.sim_led.isChecked() else [])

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
