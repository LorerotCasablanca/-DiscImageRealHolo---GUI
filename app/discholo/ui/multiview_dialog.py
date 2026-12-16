"""Make the frames of a multi-view picture (Lenticular > B&W animation) from a 3D scene, a video or a GIF."""
from pathlib import Path

from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox,
                               QVBoxLayout)

from .widgets import show_tutorial

MAX_VIEWS = 255         # views_worker.MAX_VIEWS = dvdgrating.presets.MAX_FRAMES
CLEAN_VIEWS = 64        # views_worker.CLEAN_VIEWS
SCENES = (".xml", ".scene.json")
MODELS = (".obj", ".ply", ".stl", ".glb", ".gltf", ".off")
FRAMES = (".gif", ".webp", ".png", ".apng", ".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm", ".wmv", ".mpg", ".mpeg")
SOURCE_FILTER = ("3D scene, 3D model, video or animated GIF (" + " ".join("*" + s for s in SCENES + MODELS + FRAMES)
                 + ");;All files (*)")
PLACEMENTS = [("front", "Out of the disc (relief)"), ("through", "Through the disc (half out, half in)"),
              ("behind", "Behind the disc (depth)")]


def frames_apart(n):
    """dvdgrating.presets.frames_apart() without importing the engine into the GUI: 2-8 frames are a fixed number
    apart, more keep the 8-frame span (the eyes 4 of its 7 steps apart) in finer steps."""
    if n <= 8:
        return {2: 1, 3: 1, 4: 2, 5: 2, 6: 3, 7: 3, 8: 4}[n]
    return 4 * (n - 1) / 7


def source_kind(path):
    name = str(path).lower()
    if name.endswith(SCENES + MODELS):
        return "3d"
    if name.endswith(FRAMES):
        return "frames"
    return None


class MultiViewDialog(QDialog):
    """job(): the views_worker request (without output_dir), or None. from_editor: None, or a function that writes
    the 3D scene editor's models as a scene and returns its XML path (ValueError when it cannot)."""

    def __init__(self, parent=None, width_mm=20.0, center_mm=(0.0, 43.0), from_editor=None):
        super().__init__(parent)
        self.setWindowTitle("Make views")
        self.center_mm = [float(c) for c in center_mm]
        self.from_editor = from_editor
        self.source = QLineEdit()
        self.source.setPlaceholderText("A 3D scene or model, a video, or an animated GIF")
        self.source.textChanged.connect(self._update)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        self.editor_btn = QPushButton("From the scene editor")
        self.editor_btn.setEnabled(from_editor is not None)
        self.editor_btn.setToolTip("Use the models placed in Hologram > 3D scene, with its lights." if from_editor
                                   else "Place models in Hologram > 3D scene first.")
        self.editor_btn.clicked.connect(self._use_editor)
        row = QHBoxLayout()
        row.addWidget(self.source, 1)
        row.addWidget(browse)
        row.addWidget(self.editor_btn)
        self.views = QSpinBox()
        self.views.setRange(2, MAX_VIEWS)
        self.views.setValue(32)
        self.views.setToolTip(f"How many frames to make, 2 to {MAX_VIEWS}. They are spread over the same head "
                              "movement, so more only make the change smoother.")
        self.views.valueChanged.connect(self._update)
        self.about = QLabel()
        self.about.setWordWrap(True)

        self.depth = QDoubleSpinBox()
        self.depth.setRange(0.2, 40.0)
        self.depth.setDecimals(1)
        self.depth.setValue(3.0)
        self.depth.setSuffix(" mm")
        self.depth.setToolTip("How deep the scene is on the disc, from its nearest to its farthest point. Under "
                              "white light deeper scenes get coloured fringes; a few millimetres stay sharp.")
        self.depth.valueChanged.connect(self._update)
        self.place = QComboBox()
        for key, label in PLACEMENTS:
            self.place.addItem(label, key)
        self.place.setToolTip("Where the scene sits: coming out of the disc (relief), half out and half in, or "
                              "behind the disc as through a window.")
        self.width = QDoubleSpinBox()
        self.width.setRange(2.0, 120.0)
        self.width.setDecimals(1)
        self.width.setValue(max(2.0, min(120.0, float(width_mm))))
        self.width.setSuffix(" mm")
        self.width.setToolTip("The picture's width on the disc. The height follows the scene's shape.")
        self.size = QSpinBox()
        self.size.setRange(64, 1600)
        self.size.setValue(480)
        self.size.setSuffix(" px")
        self.size.setToolTip("Width of each rendered view. 480 px is finer than the 0.05 mm grating cells of a "
                             "20 mm picture.")
        self.spp = QSpinBox()
        self.spp.setRange(1, 1024)
        self.spp.setValue(64)
        self.spp.setToolTip("Path-tracing samples per pixel: more give less grain and take longer.")
        self.scene_box = QGroupBox("3D scene")
        f3 = QFormLayout(self.scene_box)
        f3.addRow("Depth", self.depth)
        f3.addRow("Depth placement", self.place)
        f3.addRow("Picture width", self.width)
        f3.addRow("Image size", self.size)
        f3.addRow("Quality (samples)", self.spp)

        self.start = QDoubleSpinBox()
        self.start.setRange(0.0, 36000.0)
        self.start.setDecimals(2)
        self.start.setSuffix(" s")
        self.start.valueChanged.connect(self._update)
        self.end = QDoubleSpinBox()
        self.end.setRange(0.0, 36000.0)
        self.end.setDecimals(2)
        self.end.setSuffix(" s")
        self.end.setSpecialValueText("end")
        self.end.setToolTip("Last moment to take a frame from; 'end' is the end of the clip.")
        self.end.valueChanged.connect(self._update)
        self.clip_box = QGroupBox("Video or GIF")
        fv = QFormLayout(self.clip_box)
        fv.addRow("From", self.start)
        fv.addRow("To", self.end)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.Help)
        self.buttons.button(QDialogButtonBox.Ok).setText("Make views")
        self.buttons.helpRequested.connect(lambda: show_tutorial(self, "multiview", "Tutorial: Multi-view"))
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        form = QFormLayout()
        form.addRow("Source", row)
        form.addRow("Views", self.views)
        lay.addLayout(form)
        lay.addWidget(self.about)
        lay.addWidget(self.scene_box)
        lay.addWidget(self.clip_box)
        lay.addWidget(self.buttons)
        self._update()

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a 3D scene, a video or a GIF", self.source.text(),
                                              SOURCE_FILTER)
        if path:
            self.source.setText(path)

    def _use_editor(self):
        try:
            self.source.setText(str(self.from_editor()))
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Make views", str(exc))

    def _update(self, *_):
        n = self.views.value()
        kind = source_kind(self.source.text().strip())
        self.scene_box.setEnabled(kind == "3d")
        self.clip_box.setEnabled(kind == "frames")
        ok = kind is not None and Path(self.source.text().strip()).is_file()
        if kind == "frames" and 0 < self.end.value() <= self.start.value():
            self.about.setText("Choose a To time later than From, or set To to end.")
            self.buttons.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(ok)
        span = 6.5 * (n - 1) / frames_apart(n)
        text = (f"At 12 or 6 o'clock the eyes see frames about {frames_apart(n):.0f} apart. Moving the head about "
                f"{span:.1f} cm plays the sequence. In white light neighbouring views overlap. More views smooth "
                "the change, but you may not see each one separately. ")
        if n > CLEAN_VIEWS:
            text += f"Above {CLEAN_VIEWS} views fine lines show from close by. "
        if kind == "3d":
            text += ("Rendered for the place the picture has now: keep it at 12 or 6 o'clock for depth. "
                     + ("Deeper than 5 mm gets visible coloured fringes." if self.depth.value() > 5 else ""))
        elif kind == "frames":
            text += "Frames are taken at equal steps of time over the chosen stretch."
        self.about.setText(text.strip())

    def job(self):
        source = self.source.text().strip()
        kind = source_kind(source)
        if kind is None:
            return None
        job = {"source": str(Path(source).resolve()), "views": self.views.value()}
        if kind == "3d":
            job.update(width_mm=self.width.value(), depth_mm=self.depth.value(), placement=self.place.currentData(),
                       size_px=self.size.value(), spp=self.spp.value(), picture_center_mm=self.center_mm)
        else:
            job.update(start_s=self.start.value(), end_s=self.end.value() or None)
        return job
