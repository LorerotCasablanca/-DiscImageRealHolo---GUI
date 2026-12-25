"""Computation: choose the disc calibration and the mode, place the content, compute a burnable job."""
import html
import re
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QFileDialog, QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel,
                               QLineEdit, QMessageBox, QProgressBar, QPushButton, QRadioButton, QScrollArea, QSplitter,
                               QSizePolicy, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from .. import calibration as cal
from .. import hardware, paths
from ..eta import Eta
from ..tasks import WorkerTask
from .disc_canvas import DiscCanvas, PlacementEditor
from .steps import StepBar, draw_attention, step_states
from .widgets import ImageView, LogView, StatusDot, show_tutorial


class CalibrationPicker(QGroupBox):
    """The disc the job is computed for: automatically from the disc in the drive, or chosen by hand."""
    changed = Signal()

    def __init__(self, hw, store, parent=None):
        super().__init__("1 \u00b7 Disc and calibration", parent)
        self.hw, self.store = hw, store
        self.allowed_media = ("dvd-r",)
        self.auto = QRadioButton("From the disc in the drive")
        self.auto.setToolTip("Read the disc's manufacturer code (MID) and choose the calibration recorded for it and "
                             "this burner.")
        self.manual = QRadioButton("Choose")
        self.manual.setToolTip("Compute without a disc in the drive, or override the automatic choice.")
        self.auto.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self.auto)
        grp.addButton(self.manual)
        self.media_box = QComboBox()
        self.media_box.setToolTip("The kind of disc the image is for. It is written into the job: the burner refuses "
                                  "any other kind.")
        self.cal_box = QComboBox()
        self.cal_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cal_box.setMinimumContentsLength(20)
        self.status = StatusDot()
        self.warnings = QLabel()
        self.warnings.setWordWrap(True)
        self.warnings.setObjectName("studioWarning")
        row = QHBoxLayout()
        row.addWidget(self.auto)
        row.addWidget(self.manual)
        row.addStretch(1)
        form = QFormLayout()
        form.addRow("Disc type", self.media_box)
        form.addRow("Calibration", self.cal_box)
        lay = QVBoxLayout(self)
        lay.addLayout(row)
        lay.addLayout(form)
        lay.addWidget(self.status)
        lay.addWidget(self.warnings)
        for sig in (self.auto.toggled, self.cal_box.currentIndexChanged):
            sig.connect(self._update)
        self.media_box.currentIndexChanged.connect(self._fill)
        hw.changed.connect(self._update)
        store.listeners.append(self._fill)
        self._sel = None
        self.set_allowed_media(("dvd-r",))

    def set_allowed_media(self, media):
        self.allowed_media = tuple(media)
        keep = self.media_box.currentData()
        self.media_box.blockSignals(True)
        self.media_box.clear()
        for m in self.allowed_media:
            self.media_box.addItem(hardware.kind_label(m), m)
        i = self.media_box.findData(keep)
        self.media_box.setCurrentIndex(max(i, 0))
        self.media_box.setEnabled(len(self.allowed_media) > 1)
        self.media_box.blockSignals(False)
        self._fill()

    def media(self):
        return self.media_box.currentData() or "dvd-r"

    def _fill(self):
        keep = self.cal_box.currentData()
        self.cal_box.blockSignals(True)
        self.cal_box.clear()
        for c in self.store.entries:
            if c.media == self.media() and c.geometry is not None:
                self.cal_box.addItem(c.describe(), c.id)
        i = self.cal_box.findData(keep)
        self.cal_box.setCurrentIndex(max(i, 0))
        self.cal_box.blockSignals(False)
        self._update()

    def _update(self, *_):
        mid, kind, rec = self.hw.disc()
        auto = self.auto.isChecked()
        if auto and kind in self.allowed_media and kind != self.media():
            self.media_box.blockSignals(True)
            self.media_box.setCurrentIndex(self.media_box.findData(kind))
            self.media_box.blockSignals(False)
            self._fill()
            return
        self.cal_box.setEnabled(not auto)
        if auto:
            if self.hw.busy:
                self._show(None, "busy", "Inspecting the drive...")
                return
            if not self.hw.report:
                self._show(None, "pending", "The drive has not been inspected yet (Drive > Refresh), or choose a "
                                            "calibration by hand.")
                return
            if kind is None:
                self._show(None, "block", "No disc in the drive. Insert a blank disc and refresh, or choose a "
                                          "calibration by hand.")
                return
            if kind not in self.allowed_media:
                self._show(None, "block", f"The disc is a {hardware.kind_label(kind)}; this mode needs "
                                          f"{' or '.join(hardware.kind_label(m) for m in self.allowed_media)}.")
                return
            sel = cal.choose(mid, kind, rec, self.store.entries)
            if sel.calibration is not None:
                i = self.cal_box.findData(sel.calibration.id)
                if i >= 0:
                    self.cal_box.blockSignals(True)
                    self.cal_box.setCurrentIndex(i)
                    self.cal_box.blockSignals(False)
                mids = [mid]
                self._show(sel, "warn" if sel.match == "another burner" else "ok",
                           f"{sel.calibration.id}: {sel.reason} Disc code {mid}"
                           + (f", {sel.match}." if sel.match else "."), mids)
            else:
                self._show(None, "block", sel.reason)
        else:
            c = self.store.get(self.cal_box.currentData())
            if c is None:
                self._show(None, "block", f"No {hardware.kind_label(self.media())} calibration is available. Import "
                                          "one in the Calibrations tab.")
                return
            sel = cal.manual(c, mid if kind == self.media() else None, self.media())
            self._show(sel, "warn" if not c.mids else "ok",
                       f"{c.id}" + (f" for disc codes {', '.join(c.mids)}." if c.mids else
                                    ": not tied to a disc code, so the burner cannot check the disc."), list(c.mids))

    def _show(self, sel, level, text, mids=None):
        self._sel = sel
        self._mids = mids or []
        self.status.set(level, text)
        self.warnings.setText("\n".join("\u2022 " + w for w in (sel.warnings if sel else [])))
        self.warnings.setVisible(bool(self.warnings.text()))
        self.changed.emit()

    def selection(self):
        return self._sel

    def calibration(self):
        return self._sel.calibration if self._sel else None

    def geometry(self):
        c = self.calibration()
        return c.geometry if c else None

    def media_ids(self):
        return list(self._mids)


class ModePanel(QWidget):
    """One output mode. Subclasses fill the controls and know how to start their worker."""
    key = ""
    title = ""
    media = ("dvd-r",)
    finish_now = False
    tip = ""
    changed = Signal()

    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx

    def activate(self):
        """Called when the mode is shown: set up the canvas and the previews."""

    def deactivate(self):
        pass

    def default_name(self):
        return self.key

    def problems(self):
        """Blocking problems, each a sentence ([] when the job can be computed)."""
        return []

    def validate(self):
        """Update any panel-specific controls and return the same checks for the footer."""
        return self.problems()

    def flush_pending(self):
        """Finish any deferred editor work before validating a job."""

    def warnings(self):
        return []

    def state_key(self):
        """Everything the computed job depends on, comparable with ==, or None when the panel cannot tell."""
        return None

    def checked(self):
        """True when the last preview shows what Compute would make now."""
        return False

    def check_button(self):
        """The button that previews the result (the Check step)."""
        return getattr(self, "preview_btn", None)

    def prepare_compute(self):
        """Return False if the panel must first check the job in a side task."""
        return True

    def command(self, out_dir, name):
        """(command list, cwd, env) of the worker that computes the job into out_dir."""
        raise NotImplementedError

    def line_progress(self, line):
        """(fraction, text) from an engine's own log line, or None."""
        return None

    def finished(self, result):
        """Called with the worker's @result: show previews. Return the sidecar path, if any."""
        return result.get("sidecar")


class ComputeContext:
    """What a mode panel can use."""

    def __init__(self, tab):
        self.tab = tab
        self.hw = tab.hw
        self.store = tab.store
        self.picker = tab.picker
        self.canvas = tab.canvas
        self.placement = tab.placement
        self.target_view = tab.target_view
        self.sim_view = tab.sim_view
        self.previews = tab.previews
        self.log = tab.log

    def show_tab(self, widget):
        self.previews.setCurrentWidget(widget)

    def run_worker(self, command, cwd=None, env=None, on_result=None, title="Working"):
        return self.tab.run_side_task(command, cwd, env, on_result, title)


class ModeStack(QWidget):
    """A normal layout excludes hidden pages from every size calculation, including height-for-width."""

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)

    def addWidget(self, widget):
        self.layout().addWidget(widget)
        widget.hide()

    def setCurrentWidget(self, current):
        for i in range(self.layout().count()):
            widget = self.layout().itemAt(i).widget()
            widget.setVisible(widget is current)


class ComputeTab(QWidget):
    job_ready = Signal(str)
    work_started = Signal()     # a computation, preview or simulation is about to use the GPU
    burn_requested = Signal(str)  # the step bar's Burn step: the sidecar of the job computed last ("" when none)

    STEP_TITLES = ("Disc", "Mode", "Content", "Check", "Compute", "Burn")
    STEP_TIPS = ("Which disc the job is for: the disc in the drive, or a calibration chosen by hand.",
                 "Choose one effect or Mixed to combine several effects on the same DVD-R.",
                 "The pictures, holograms or 3D models and their place on the disc.",
                 "A quick preview of the result before the long computation (optional).",
                 "Compute the disc image (.iso) and its description (.iso.json).",
                 "Write the computed image in Burning/Printing.")
    NO_CALIBRATION = "Choose the disc calibration."

    def __init__(self, hw, store, parent=None):
        super().__init__(parent)
        self.hw, self.store = hw, store
        self.task = None
        self.side_task = None
        self.started = None
        self.panels = {}

        # right side: previews
        self.canvas = DiscCanvas()
        self.target_view = ImageView("The target appears here.")
        self.sim_view = ImageView("A simulated view appears here after a preview or a computation.")
        self.log = LogView()
        self.previews = QTabWidget()
        self.previews.setDocumentMode(True)
        self.previews.tabBar().setObjectName("previewNav")
        self.previews.tabBar().setExpanding(False)
        self.previews.tabBar().setDrawBase(False)
        self.previews.addTab(self.canvas, "Layout on the disc")
        self.previews.addTab(self.target_view, "Target")
        self.previews.addTab(self.sim_view, "Simulated result")
        self.previews.addTab(self.log, "Log")
        preview_help = QPushButton("Tutorial: preview tabs")
        preview_help.setToolTip("Learn what each preview shows, when to use it and what it cannot verify.")
        preview_help.clicked.connect(lambda: show_tutorial(self, "preview-tabs", "Preview tabs tutorial"))
        self.preview_note = QLabel()
        self.preview_note.setWordWrap(True)
        self.preview_note.setObjectName("studioHint")
        right = QGroupBox("Disc preview")
        rl = QVBoxLayout(right)
        rl.addWidget(self.previews, 1)
        caption = QHBoxLayout()
        caption.addWidget(self.preview_note, 1)
        caption.addWidget(preview_help)
        rl.addLayout(caption)
        self.previews.currentChanged.connect(self._preview_note)

        # left side: settings
        self.picker = CalibrationPicker(hw, store)
        self.placement = PlacementEditor(self.canvas, height=False)
        self.mode_buttons = QHBoxLayout()
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.stack = ModeStack()
        self.out_dir = QLineEdit(str(paths.default_jobs_dir()))
        browse = QToolButton()
        browse.setText("...")
        browse.clicked.connect(self._browse)
        self.name = QLineEdit()
        self.name.setPlaceholderText("job name")
        self.name.setToolTip("The job's files are written to <output folder>\\<name>\\<name>.iso (and .iso.json).")
        self.compute_btn = QPushButton("Compute")
        self.compute_btn.setObjectName("compute")
        self.compute_btn.clicked.connect(self.compute)
        self.finish_btn = QPushButton("Finish now")
        self.finish_btn.setToolTip("Stop after the current pass completes, then write the best pass so far. A pass "
                                   "cannot be interrupted, and writing the disc image takes about a minute.")
        self.finish_btn.clicked.connect(self.finish_now)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setToolTip("Stop the computation. Nothing is kept.")
        self.cancel_btn.clicked.connect(self.cancel)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.eta = Eta()
        self.stage = QLabel()
        self.stage.setWordWrap(True)
        self.problems = QLabel()
        self.problems.setWordWrap(True)
        self.problems.setObjectName("studioProblem")
        self.problems.setTextFormat(Qt.RichText)
        self._probs, self._warns = [], []
        self.check_timer = QTimer(self)
        self.check_timer.setSingleShot(True)
        self.check_timer.setInterval(250)
        self.check_timer.timeout.connect(self._gather_warnings)
        self._dragging = False
        self._state_timer = QTimer(self)
        self._state_timer.setSingleShot(True)
        self._state_timer.setInterval(50)
        self._state_timer.timeout.connect(self.update_state)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

        mode_box = QGroupBox("2 \u00b7 Output mode")
        self.mode_box = mode_box
        ml = QVBoxLayout(mode_box)
        ml.addLayout(self.mode_buttons)
        self.mode_tip = QLabel()
        self.mode_tip.setWordWrap(True)
        self.mode_tip.setObjectName("studioHint")
        ml.addWidget(self.mode_tip)
        self.tutorial_btn = QPushButton("Tutorial")
        self.tutorial_btn.clicked.connect(self._tutorial)
        ml.addWidget(self.tutorial_btn, 0, Qt.AlignLeft)
        self.content_title = QLabel()
        self.content_title.setObjectName("stepHeading")
        place_box = QGroupBox("Placement on the disc")
        QVBoxLayout(place_box).addWidget(self.placement)
        self.place_box = place_box
        out_box = QGroupBox("4\u20135 \u00b7 Check and compute")
        out_box.setObjectName("outputBar")
        of = QVBoxLayout(out_box)
        row = QHBoxLayout()
        folder_label = QLabel("Folder")
        folder_label.setBuddy(self.out_dir)
        row.addWidget(folder_label)
        row.addWidget(self.out_dir, 2)
        row.addWidget(browse)
        name_label = QLabel("Name")
        name_label.setBuddy(self.name)
        row.addWidget(name_label)
        row.addWidget(self.name, 1)
        self.preview_actions = ModeStack()
        row.addSpacing(8)
        for widget in (self.finish_btn, self.cancel_btn, self.preview_actions, self.compute_btn):
            row.addWidget(widget)
        of.addLayout(row)
        of.addWidget(self.problems)
        of.addWidget(self.progress)
        of.addWidget(self.stage)
        self.out_box = out_box

        left = QWidget()
        ll = self.left_layout = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 4, 0)
        ll.setSpacing(8)
        ll.addWidget(self.picker)
        ll.addWidget(mode_box)
        ll.addWidget(self.content_title)
        ll.addWidget(self.stack)
        ll.addWidget(place_box)
        ll.addStretch(1)
        scroll = self.settings_scroll = QScrollArea()
        scroll.setWidget(left)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(420)
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.addWidget(scroll)
        split.addWidget(right)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        self.steps = StepBar(self.STEP_TITLES, self.STEP_TIPS)
        self.steps.step_clicked.connect(self.go_to_step)
        lay = QVBoxLayout(self)
        lay.addWidget(self.steps)
        lay.addWidget(split, 1)
        lay.addWidget(out_box)
        self.computed = None            # (panel, what the job was computed from, sidecar) of the last computation

        self.ctx = ComputeContext(self)
        self.picker.changed.connect(self._geometry_changed)
        from .modes import MODE_PANELS
        for cls in MODE_PANELS:
            self.add_mode(cls(self.ctx))
        self.canvas.gesture_started.connect(self._begin_drag)
        self.canvas.gesture_finished.connect(self._end_drag)
        if self.panels:
            self.mode_group.buttons()[0].setChecked(True)
            self._mode_changed()
        self.name.textChanged.connect(self.update_state)
        self._preview_note()
        self.update_state()

    # ---- modes ---------------------------------------------------------------------------------------------
    def add_mode(self, panel):
        b = QPushButton(panel.title)
        b.setCheckable(True)
        b.setToolTip(panel.tip)
        b.setProperty("mode", panel.key)
        self.mode_group.addButton(b)
        self.mode_buttons.addWidget(b)
        b.toggled.connect(lambda on: on and self._mode_changed())
        self.panels[panel.key] = panel
        self.stack.addWidget(panel)
        self.preview_actions.addWidget(panel.preview_btn)
        panel.changed.connect(self._panel_changed)

    def _begin_drag(self):
        self._dragging = True

    def _panel_changed(self):
        # The active panel has already applied the placement and invalidated stale previews.
        if not self._dragging:
            self.update_state()
        elif not self._state_timer.isActive():
            self.check_timer.stop()
            self._state_timer.start()

    def _end_drag(self):
        self._dragging = False
        if self._state_timer.isActive():
            self.update_state()

    def panel(self):
        b = self.mode_group.checkedButton()
        return self.panels.get(b.property("mode")) if b else None

    def history(self, undo):
        """Edit > Undo (Ctrl+Z) and Redo (Ctrl+Y) of the current mode; nothing while a job runs."""
        p = self.panel()
        if p is None or self.busy() or not hasattr(p, "history"):
            return False
        return p.history(undo) is not False

    def _tutorial(self):
        panel = self.panel()
        if panel is not None:
            show_tutorial(self, panel.key, f"{panel.title} tutorial")

    def _mode_changed(self):
        p = self.panel()
        if p is None:
            return
        self._dragging = False
        for other in self.panels.values():
            if other is not p:
                other.deactivate()
        self.stack.setCurrentWidget(p)
        # a panel that can use more height (the image list) takes all the room left under it; the others keep
        # their natural height and the spare room goes below them
        fill = getattr(p, "fills_height", False)
        self.stack.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding if fill else QSizePolicy.Maximum)
        self.left_layout.setStretchFactor(self.stack, 1 if fill else 0)
        self.left_layout.setStretch(self.left_layout.count() - 1, 0 if fill else 1)
        self.preview_actions.setCurrentWidget(p.preview_btn)
        self.mode_tip.setText(p.tip)
        self.content_title.setText(f"3 \u00b7 {p.title}: what goes on the disc")
        self.tutorial_btn.setText(f"Tutorial: {p.title}")
        self.picker.set_allowed_media(p.media)
        self.canvas.clear_overlays()
        self.canvas.constrain = None
        self.canvas.set_editable(True)
        self.canvas.show_content(True)
        self.place_box.setVisible(True)
        p.activate()
        self._preview_note()
        if not self.name.text().strip() or getattr(self, "_auto_name", None) == self.name.text():
            self._auto_name = p.default_name()
            self.name.setText(self._auto_name)
        self.update_state()

    def _geometry_changed(self):
        g = self.picker.geometry()
        if g is not None:
            self.canvas.set_ring(g.inner_mm, g.outer_mm)

    CLASSIC_EDITOR_TIPS = (
        "Drag a picture to move it; hold Shift to keep it on a horizontal or vertical rail.\n"
        "Drag a corner to resize, keeping the proportions (a pink line shows when its edge meets a neighbour's edge).\n"
        "Drag the round handle to rotate (guide lines at every 45\u00b0; Shift snaps to 15\u00b0, Alt turns snapping off).\n"
        "Ctrl+click adds or removes a picture from the selection; Shift+click selects a range in the list.\n"
        "Arrow keys nudge 0.2 mm (Shift 2 mm, Ctrl 0.05 mm). Ctrl+Z undoes, Ctrl+Y redoes.\n"
        "Ctrl+D duplicates, Del removes, Ctrl+A selects all. Right-click a picture for more tools.\n"
        "Ctrl+wheel (or the wheel off the pictures) zooms; drag with the middle button to pan; Ctrl+0 shows the whole "
        "disc.")
    VIEW_TIPS = "Ctrl+wheel zooms, middle-drag pans, Ctrl+0 shows the whole disc; Ctrl+Z / Ctrl+Y undo and redo. "

    def _preview_note(self, *_):
        w = self.previews.currentWidget()
        panel = self.panel()
        classic = panel is not None and panel.key == "classic"
        hologram = panel is not None and panel.key == "hologram"
        notes = {self.canvas: ("Geometric preview: drag pictures to move, their corners to resize, the round handle to "
                               "rotate. Hover for the shortcuts; right-click a picture for more tools. "
                               if classic else
                               "Geometric preview: drag the dashed frame along its line to move the hologram, wheel "
                               "over it to scale it (it keeps its proportions); drag a yellow corner of a listed "
                               "hologram to resize it. "
                               if hologram else
                               "Geometric preview: drag the picture to move, its corners to resize, or the round "
                               "handle to rotate. Wheel scales; Shift + wheel rotates. ")
                              + self.VIEW_TIPS + "It does not show how the disc looks under light.",
                 self.target_view: "The target as the engine receives it.",
                 self.sim_view: "Simulated result: computed from the model of the disc, the light and the viewer "
                                "described with it. A real disc also depends on the burner, the dye and the light.",
                 self.log: "Messages of the computation."}
        self.canvas.setToolTip(self.CLASSIC_EDITOR_TIPS if classic else "")
        self.preview_note.setText(notes.get(w, getattr(w, "note", "")))

    # ---- running -------------------------------------------------------------------------------------------
    def busy(self):
        return (self.task is not None and self.task.running) or (self.side_task is not None and self.side_task.running)

    def all_problems(self):
        p = self.panel()
        out = []
        if p is None:
            return ["No output mode is available."]
        if self.picker.geometry() is None:
            out.append(self.NO_CALIBRATION)
        if not self.name.text().strip():
            out.append("Give the job a name.")
        elif (not re.fullmatch(r"[\w .()+-]+", self.name.text().strip()) or self.name.text().strip().endswith(".")
              or Path(self.name.text().strip()).is_reserved()):
            out.append("The name may contain letters, digits, spaces and . ( ) + - _ only.")
        out += p.validate()
        return out

    CHECK_COLOURS = {"problem": "#ff6b61", "warning": "#f0bf65", "ready": "#7fd48a"}

    def checklist_html(self, probs, warns):
        """What is still missing (red), what deserves a look (orange) and, when nothing is missing, a green 'Ready'."""
        def row(kind, text):
            text = html.escape(text.strip().split("\n")[0])
            return (f"<div><span style='color:{self.CHECK_COLOURS[kind]}'>\u25cf</span> "
                    f"<span style='color:{self.CHECK_COLOURS[kind] if kind != 'problem' else '#ff9a93'}'>{text}</span>"
                    "</div>")
        rows = [row("problem", x) for x in probs] + [row("warning", x) for x in warns]
        if not probs:
            rows.insert(0, row("ready", "Ready to compute" + (" (have a look at the notes below)" if warns else ".")))
        return "".join(rows)

    def _show_checklist(self):
        busy, p = self.busy(), self.panel()
        self.problems.setText(self.checklist_html(self._probs, self._warns if not busy else []))
        self.problems.setVisible(not busy and p is not None)

    def _gather_warnings(self):
        p = self.panel()
        self._warns = []
        if p is not None and not self.busy():
            try:
                self._warns = list(p.warnings())
            except Exception:          # a half-built panel: the warnings are asked again before computing
                self._warns = []
        self._show_checklist()

    def update_state(self, *_):
        self._state_timer.stop()
        probs = self.all_problems()
        busy = self.busy()
        p = self.panel()
        self._probs = probs
        if getattr(self, "_warn_panel", None) is not p:
            self._warn_panel, self._warns = p, []
        self._show_checklist()
        if not busy and p is not None:
            self.check_timer.start()       # the notes are gathered when the editing pauses
        self.compute_btn.setEnabled(not busy and not probs)
        self.finish_btn.setEnabled(bool(busy and self.task is not None and self.task.running and p and p.finish_now
                                        and not getattr(self, "finishing", False)))
        self.cancel_btn.setEnabled(busy)
        self.finish_btn.setVisible(bool(busy and self.task is not None and p and p.finish_now))
        self.cancel_btn.setVisible(busy)
        self.preview_actions.setEnabled(not busy)
        self.progress.setVisible(busy or bool(self.stage.text()))
        self.stage.setVisible(bool(self.stage.text()))
        self.stack.setEnabled(not busy)
        if getattr(p, "editor", None) is not None:
            p.editor.setEnabled(not busy)
        self.picker.setEnabled(not busy)
        self.place_box.setEnabled(not busy)
        self.canvas.setInteractive(not busy)
        for b in self.mode_group.buttons():
            b.setEnabled(not busy)
        self._refresh_steps()

    # ---- the step bar --------------------------------------------------------------------------------------
    def _job_key(self, p):
        c = self.picker.calibration()
        return (p.key, p.state_key(), c.id if c else None, self.picker.media(), tuple(self.picker.media_ids()),
                str(self.job_dir()))

    def computed_current(self):
        """The sidecar of the last computation when it was made from the settings as they are now, else None."""
        if self.computed is None:
            return None
        panel, key, sidecar = self.computed
        p = self.panel()
        if p is not panel or not sidecar or not Path(sidecar).is_file():
            return None
        return sidecar if self._job_key(p) == key else None

    def flow(self):
        """(done flags of the six steps, the sentence that says what to do next)."""
        p, g, busy = self.panel(), self.picker.geometry(), self.busy()
        content = [x for x in self._probs if x != self.NO_CALIBRATION]
        checked = bool(p is not None and g is not None and not content and p.checked())
        computed = self.computed_current() if p is not None else None
        done = [g is not None, p is not None, g is not None and p is not None and not content, checked,
                computed is not None, False]
        button = p.check_button() if p is not None else None
        check = button.text() if button is not None else "Preview"
        if self.task is not None and busy:
            hint = "Computing: wait for it to finish (Finish now stops after the current pass, Cancel keeps nothing)."
        elif busy:
            hint = "A preview or a simulation is running. Cancel stops it."
        elif p is None:
            hint = "No output mode is available."
        elif g is None:
            hint = ("Next: choose the disc. Insert a blank disc and press F5 (Drive > Refresh drives), or click "
                    "Choose under 1 \u00b7 Disc and calibration and pick a calibration.")
        elif content:
            hint = "Next: " + content[0].strip().split("\n")[0]
        elif computed:
            hint = ("Done: the disc image is ready. Next: click 6 Burn (or the Burning/Printing tab) to write it. "
                    "Changing anything here means computing again.")
        elif checked:
            hint = "Preview is up to date. Next: press Compute."
        else:
            hint = (f"Next: press Compute. Optional first: {check} shows the result in seconds to minutes, before the "
                    "long computation.")
        return done, hint

    def _refresh_steps(self):
        if not hasattr(self, "steps"):
            return
        done, hint = self.flow()
        self.steps.set_states(step_states(done, optional={3}), hint)

    def go_to_step(self, index):
        """Show where a step is done: scroll to it and outline it for a moment. Never starts any work."""
        p = self.panel()
        if index in (0, 1):
            target = (self.picker, self.mode_box)[index]
            self.settings_scroll.ensureWidgetVisible(target, 0, 40)
            draw_attention(target)
        elif index == 2:
            self.settings_scroll.verticalScrollBar().setValue(self.content_title.y() - 4)
            draw_attention(self.stack)
        elif index == 3:
            button = p.check_button() if p is not None else None
            if button is not None:
                if not button.isVisible():
                    self.settings_scroll.ensureWidgetVisible(button)
                button.setFocus()
            draw_attention(button)
        elif index == 4:
            self.compute_btn.setFocus()
            draw_attention(self.compute_btn)
        elif index == 5:
            self.burn_requested.emit(self.computed_current() or "")

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder", self.out_dir.text())
        if d:
            self.out_dir.setText(d)

    def job_dir(self):
        return Path(self.out_dir.text().strip() or paths.default_jobs_dir()) / self.name.text().strip()

    def compute(self):
        p = self.panel()
        if p is None or self.busy():
            return
        p.flush_pending()
        if self.all_problems():
            return
        if not p.prepare_compute():
            return
        warns = p.warnings()
        if warns:
            ok = QMessageBox.question(self, "Compute", "\n\n".join(warns) + "\n\nCompute anyway?")
            if ok != QMessageBox.Yes:
                return
        out = self.job_dir()
        name = self.name.text().strip()
        if (out / f"{name}.iso").exists() or (out / f"{name}.iso.json").exists():
            ok = QMessageBox.question(self, "Replace", f"{out} already holds a job named {name}. Replace it?")
            if ok != QMessageBox.Yes:
                return
            for suffix in (".iso.json", ".iso"):
                try:
                    (out / f"{name}{suffix}").unlink()
                except FileNotFoundError:
                    pass
                except OSError as e:
                    QMessageBox.warning(self, "Replace", f"{out / (name + suffix)} cannot be removed: {e}")
                    return
        out.mkdir(parents=True, exist_ok=True)
        try:
            cmd, cwd, env = p.command(out, name)
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "Compute", str(e))
            return
        self.task = WorkerTask(cmd, cwd=cwd, env=env, line_hook=p.line_progress, stop_file=p.finish_now)
        self.task.log.connect(self.log.append)
        self.task.progress.connect(self._progress)
        self.task.finished.connect(lambda status, msg: self._done(p, status, msg))
        self.progress.setValue(0)
        self.progress.setFormat("")
        self.eta.reset()
        self.finishing = False
        self._stage_text = "Starting..."
        self.stage.setText(self._stage_text)
        self.started = time.monotonic()
        self.timer.start(1000)
        self.work_started.emit()
        self.task.start()
        self.update_state()

    def add_pictures(self, files, placements=None, bottom=False):
        """Import into the selected mode without switching modes. Collages accept disc placements and backgrounds."""
        if self.busy():
            QMessageBox.information(self, "Cannot add image", "Wait for the current computation to finish.")
            return False
        panel = self.panel()
        mixed = getattr(panel, "_mixed", lambda: None)()
        if mixed is not None and not mixed.isHidden():
            errors = mixed.add_files(files, placements=placements, bottom=bottom)
            if errors:
                QMessageBox.warning(self, "Cannot import photo", "\n".join(errors))
                return False
            if bottom:
                mixed.priority.setChecked(True)
            return True
        if hasattr(panel, "add_files"):
            return panel.add_files(files, placements=placements, bottom=bottom)
        QMessageBox.information(self, "Cannot add image",
                                "Use Classic, Lenticular or Color to prepare the picture, then Add to Mixed disc. "
                                "For a photo background behind one hologram, use the built-in 3D scene editor.")
        return False

    def run_side_task(self, command, cwd, env, on_result, title):
        """A shorter job (a preview, a simulation) with the same progress and cancel controls."""
        if self.busy():
            return None
        t = WorkerTask(command, cwd=cwd, env=env)
        self.side_task = t
        t.log.connect(self.log.append)
        t.progress.connect(self._progress)

        def done(status, msg):
            self.timer.stop()
            self.side_task = None
            if status == "done" and on_result and t.result_data is None:
                status, msg = "failed", "The worker exited without reporting a result. See the log."
            if status == "failed":
                self.previews.setCurrentWidget(self.log)
                QMessageBox.warning(self, title, msg or "The worker failed; see the log.")
            self.stage.setText(f"{title}: " + {"done": "done.", "cancelled": "cancelled."}.get(status, msg))
            self.progress.setRange(0, 1000)
            self.progress.setValue(1000 if status == "done" else 0)
            self.progress.setFormat("%p%")
            if status == "done" and on_result:
                on_result(t.result_data or {})  # may start the next check or the computation
            self.update_state()
        t.finished.connect(done)
        self._stage_text = f"{title}..."
        self.stage.setText(self._stage_text)
        self.progress.setValue(0)
        self.progress.setFormat("")
        self.eta.reset()
        self.started = time.monotonic()
        self.timer.start(1000)
        self.work_started.emit()
        t.start()
        self.update_state()
        return t

    def _progress(self, fraction, text):
        if fraction < 0:
            self.progress.setRange(0, 0)
        else:
            self.progress.setRange(0, 1000)
            self.progress.setValue(int(fraction * 1000))
            self.eta.update(fraction)
        if text:
            if getattr(self, "finishing", False) and text.startswith("Optimising"):
                text = "Finish requested, completing the current pass. " + text
            self._stage_text = text
        self._tick()

    def _tick(self):
        if self.started is None:
            return
        el = int(time.monotonic() - self.started)
        left = self.eta.text()
        self.progress.setFormat(f"%p%  \u00b7  {left}" if left else "%p%")
        self.stage.setText(f"{getattr(self, '_stage_text', 'Working')}  ({el // 60}:{el % 60:02d} elapsed"
                           + (f", {left}" if left else "") + ")")

    def _done(self, panel, status, message):
        self.timer.stop()
        task, self.task = self.task, None
        self.finishing = False
        if status == "done" and not (task.result_data or {}).get("sidecar"):
            status, message = "failed", "The worker exited without reporting a completed job. See the log."
        self._stage_text = ""
        self.progress.setRange(0, 1000)
        self.progress.setFormat("%p%")
        if status == "done":
            self.progress.setValue(1000)
            sidecar = panel.finished(task.result_data or {})
            if sidecar:
                self.computed = (panel, self._job_key(panel), str(sidecar))
            el = int(time.monotonic() - self.started)
            self.stage.setText(f"Finished in {el // 60}:{el % 60:02d}." + (f" Job: {sidecar}" if sidecar else ""))
            self.log.append("Finished.")
            if sidecar:
                self.job_ready.emit(str(sidecar))
        elif status == "cancelled":
            self.progress.setValue(0)
            self.stage.setText("Cancelled. Nothing was kept.")
        else:
            self.progress.setValue(0)
            self.stage.setText("Failed.")
            self.previews.setCurrentWidget(self.log)
            QMessageBox.warning(self, "Computation failed", message or "The computation failed; see the log.")
        self.update_state()

    def finish_now(self):
        if self.task is not None and self.task.running:
            self.task.finish_now()
            self.finishing = True
            self.finish_btn.setEnabled(False)
            self._stage_text = ("Finish requested: completing the current pass (it cannot be interrupted), then "
                                "writing and checking the disc image. Automatic simulation follows if enabled...")
            self.log.append(self._stage_text)
            self._tick()

    def cancel(self):
        for t in (self.task, self.side_task):
            if t is not None and t.running:
                t.cancel()
