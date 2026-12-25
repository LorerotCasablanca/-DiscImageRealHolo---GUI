"""Editable Classic layers and a shared, disc-plane texture for both geometric views."""
from pathlib import Path
from dataclasses import replace
import math

from PIL import Image
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QShortcut, QTransform
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QLabel, QListWidget, QMessageBox, QPushButton,
                               QVBoxLayout, QWidget)

from ..mixed_geometry import overlaps
from .disc_canvas import DiscCanvas, Placement
from .photo_tools import fit_ring, photo_menu, ring_slot

PHOTO_TYPES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


class MixedLayers(QGroupBox):
    changed = Signal()

    def __init__(self):
        super().__init__("Classic photos on the disc")
        self.photos = []
        self._undo, self._redo = [], []
        self._before_drag = None
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(33)
        self._render_timer.timeout.connect(self.refresh)
        self.box = None
        self.measured = False
        self.ring = (24, 58)
        self.ink = QImage()
        f = QFormLayout(self)
        self.tool = QComboBox()
        self.tool.addItems(["Edit 3D models", "Move photos on disc", "Move patch (12 o'clock)"])
        f.addRow("Drag tool", self.tool)
        self.column = QWidget(self)
        column = QVBoxLayout(self.column)
        column.setContentsMargins(0, 0, 0, 0)
        add = QPushButton("Add photos...")
        add.clicked.connect(self.browse)
        self.remove = QPushButton("Remove")
        self.remove.clicked.connect(self.remove_photo)
        column.addWidget(add)
        self.list = QListWidget()
        self.list.setMaximumHeight(110)
        column.addWidget(self.list)
        column.addWidget(self.remove)
        self.tools = QPushButton("Photo tools...")
        self.tools.clicked.connect(lambda: self.photo_menu(self.tools.mapToGlobal(self.tools.rect().bottomLeft())))
        row = QHBoxLayout()
        row.addWidget(self.tools)
        self.layout_button = QPushButton("Edit photo layout...")
        self.layout_button.clicked.connect(self.edit_layout)
        row.addWidget(self.layout_button)
        f.addRow(row)
        for widget in (self, self.list):
            shortcut = QShortcut(QKeySequence("Ctrl+D"), widget)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(self.duplicate)
        self.fields = []
        for label, lo, hi in (("Centre X", -60, 60), ("Centre Y", -60, 60), ("Width", 0.1, 120),
                              ("Rotation", -360, 360)):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setKeyboardTracking(False)
            s.setSuffix(" deg" if label == "Rotation" else " mm")
            self.fields.append(s)
            f.addRow(label, s)
            s.valueChanged.connect(self.edit)
        self.priority = QCheckBox("Give hologram priority")
        self.priority.setToolTip("Cut photos only inside the reserved patch. Moving the patch restores the photo.")
        f.addRow(self.priority)
        self.note = QLabel()
        self.note.setWordWrap(True)
        f.addRow(self.note)
        self.priority.toggled.connect(self.refresh)
        self.list.currentRowChanged.connect(self._row_changed)
        self.list.itemPressed.connect(lambda _: self.tool.setCurrentIndex(1))
        self.tool.currentIndexChanged.connect(self.select)
        self.select()
        self.render()

    def _row_changed(self, row):
        if row >= 0 and self.tool.currentIndex() != 1:
            self.tool.setCurrentIndex(1)
        else:
            self.select()

    def browse(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Add Classic photos", "",
                                                 "Photos (" + " ".join("*" + x for x in PHOTO_TYPES) + ")")
        errors = self.add_files(files)
        if errors:
            QMessageBox.warning(self, "Cannot import photo", "\n".join(errors))

    def add_files(self, files, centre=None, placements=None, bottom=False):
        """bottom: put the photos under those already there (drawn first)."""
        errors = []
        before = self.snapshot()
        loaded = []
        for i, file in enumerate(files):
            try:
                with Image.open(file) as im:
                    w, h = im.size
                    im.thumbnail((768, 768))
                    thumb = im.convert("RGBA")
                    img = QImage(thumb.tobytes(), thumb.width, thumb.height, QImage.Format_RGBA8888).copy()
                x, y = centre or (0, -40)
                if placements:
                    spec = placements[i]
                    pose = {k: spec[k] for k in ("x_mm", "y_mm", "width_mm", "height_mm", "rotation_deg")}
                    flip_h, flip_v = spec.get("flip_h", False), spec.get("flip_v", False)
                    if not isinstance(flip_h, bool) or not isinstance(flip_v, bool):
                        raise ValueError("Invalid photo flip flags.")
                    p = Placement(**pose, flip_h=flip_h, flip_v=flip_v)
                else:
                    p = Placement(x, y, 24 * w/max(w, h), 24 * h/max(w, h))
                if (not all(math.isfinite(v) for v in vars(p).values()) or p.width_mm <= 0 or p.height_mm <= 0
                        or not math.isclose(p.height_mm, p.width_mm * h/w, abs_tol=.002)):
                    raise ValueError("Invalid placement or changed image dimensions.")
            except (OSError, ValueError, KeyError, TypeError) as e:
                errors.append(f"{file}: {e}")
                continue
            loaded.append((str(Path(file).resolve()), img, p, h/w))
        if loaded:
            index = 0 if bottom else len(self.photos)
            self.photos[index:index] = loaded
            with QSignalBlocker(self.list):
                self.list.insertItems(index, [Path(file).name for file, *_ in loaded])
                self.list.setCurrentRow(index + len(loaded) - 1)
            self._row_changed(self.list.currentRow())
            self.refresh()
            self._record(before)
        return errors

    def remove_photo(self):
        i = self.list.currentRow()
        if i >= 0:
            before = self.snapshot()
            self.photos.pop(i)
            self._load(self.photos, min(i, len(self.photos) - 1))
            self._record(before)

    def snapshot(self):
        return list(self.photos), self.list.currentRow()

    def _record(self, before):
        if before[0] != self.photos:
            self._undo.append(before)
            del self._undo[:-100]
            self._redo.clear()

    def _load(self, photos, index):
        self.photos = list(photos)
        with QSignalBlocker(self.list):
            self.list.clear()
            self.list.addItems([Path(file).name for file, *_ in self.photos])
            self.list.setCurrentRow(index)
        self.select()
        self.refresh()

    def history(self, undo):
        source, target = (self._undo, self._redo) if undo else (self._redo, self._undo)
        if source and self._before_drag is None:
            target.append(self.snapshot())
            self._load(*source.pop())
            return True
        return False

    def clear_history(self):
        self._undo.clear()
        self._redo.clear()

    def begin_drag(self):
        self._before_drag = self.snapshot()

    def end_drag(self):
        if self._before_drag is not None:
            self._record(self._before_drag)
            self._before_drag = None
            if self._render_timer.isActive():
                self.refresh()

    def _edit_photo(self, change):
        p = self.current()
        if p is not None:
            self.set_placement(change(p))

    def set_placement(self, placement):
        i = self.list.currentRow()
        if self.current() is None:
            return
        before = self.snapshot() if self._before_drag is None else None
        path, image, _, ratio = self.photos[i]
        self.photos[i] = path, image, placement, ratio
        self.select()
        if before is not None:
            self.refresh()
            self._record(before)
        elif not self._render_timer.isActive():
            self._render_timer.start()

    def _reorder(self, how):
        i = self.list.currentRow()
        if i < 0:
            return
        before = self.snapshot()
        last = len(self.photos) - 1
        dest = {"back": 0, "backward": max(0, i - 1), "forward": min(last, i + 1), "front": last}[how]
        self.photos.insert(dest, self.photos.pop(i))
        self._load(self.photos, dest)
        self._record(before)

    def duplicate(self):
        i = self.list.currentRow()
        if self.current() is not None:
            before = self.snapshot()
            path, image, p, ratio = self.photos[i]
            self.photos.append((path, image, replace(p, x_mm=min(60, p.x_mm + 3),
                                                     y_mm=max(-60, p.y_mm - 3)), ratio))
            self._load(self.photos, len(self.photos) - 1)
            self._record(before)

    def photo_menu(self, pos):
        i = self.list.currentRow()
        if i >= 0:
            photo_menu(self, [i], len(self.photos), self._reorder, self._edit_photo, self.duplicate,
                       self.remove_photo,
                       fit=lambda: self._edit_photo(lambda p: fit_ring(p, self.ring[1])),
                       arrange=self.arrange).exec(pos)

    def arrange(self, radial):
        before = self.snapshot()
        count = len(self.photos)
        for i, (path, image, p, ratio) in enumerate(self.photos):
            pos = Placement(*ring_slot(i, count, (1, ratio), self.ring, radial), p.flip_h, p.flip_v)
            self.photos[i] = path, image, pos, ratio
        self.select()
        self.refresh()
        self._record(before)

    def edit_layout(self):
        if not self.photos:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Edit photo layout")
        dialog.resize(640, 680)
        layout = QVBoxLayout(dialog)
        note = QLabel("Drag a photo, resize from a corner or use the rotation handle. Ctrl-click to move photos "
                      "together. Apply to update the 3D scene.")
        note.setWordWrap(True)
        layout.addWidget(note)
        canvas = DiscCanvas()
        canvas.set_ring(*self.ring)
        layout.addWidget(canvas, 1)
        poses = [p for _, _, p, _ in self.photos]
        pixmaps = [QPixmap.fromImage(img) for _, img, _, _ in self.photos]
        current = self.list.currentRow()

        def select(rows, index):
            nonlocal current
            current = index
            canvas.show_collage(list(zip(pixmaps, poses)), index, rows)
            if self.box:
                x0, x1, y0, y1 = self.box
                canvas.add_overlay_path([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], "#ffbd55", closed=True, dashed=True)
            canvas.show_content(index >= 0)
            if index >= 0:
                canvas.set_pixmap(pixmaps[index], aspect=self.photos[index][3])
                canvas.set_placement(poses[index])

        def moved(p):
            if current >= 0:
                poses[current] = p

        def others_moved(placements):
            for index, p in placements.items():
                poses[index] = p

        canvas.selection_changed.connect(select)
        canvas.placement_changed.connect(moved)
        canvas.others_moved.connect(others_moved)
        select([current] if current >= 0 else [], current)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.Accepted:
            before = self.snapshot()
            self._load([(path, img, p, ratio) for (path, img, _, ratio), p in zip(self.photos, poses)],
                       current if current >= 0 else self.list.currentRow())
            self._record(before)

    def select(self, *_):
        i = self.list.currentRow()
        valid = self.tool.currentIndex() == 1 and 0 <= i < len(self.photos)
        self.remove.setEnabled(valid)
        self.tools.setEnabled(valid)
        self.layout_button.setEnabled(valid)
        p = self.photos[i][2] if valid else Placement()
        for s, value in zip(self.fields, (p.x_mm, p.y_mm, p.width_mm, p.rotation_deg)):
            s.setEnabled(valid)
            s.blockSignals(True)
            if s is self.fields[2] and valid:
                s.setMaximum(min(120, 120 / self.photos[i][3]))
            s.setValue(value)
            s.blockSignals(False)

    def edit(self, *_):
        p = self.current()
        if p is None:
            return
        ratio = self.photos[self.list.currentRow()][3]
        x, y, w, rot = [s.value() for s in self.fields]
        self.set_placement(replace(p, x_mm=x, y_mm=y, width_mm=w, height_mm=w * ratio, rotation_deg=rot))

    def move(self, x, y):
        self._edit_photo(lambda p: replace(p, x_mm=max(-60, min(60, x)), y_mm=max(-60, min(60, y))))

    def current(self):
        i = self.list.currentRow()
        if self.tool.currentIndex() == 1 and 0 <= i < len(self.photos):
            return self.photos[i][2]
        return None

    def hit(self, x, y):
        p = self.current()
        if p is None:
            return False
        t = math.radians(p.rotation_deg)
        dx, dy = x - p.x_mm, y - p.y_mm
        return (abs(dx * math.cos(t) - dy * math.sin(t)) <= p.width_mm/2 and
                abs(dx * math.sin(t) + dy * math.cos(t)) <= p.height_mm/2)

    def spec(self):
        return {"priority": self.priority.isChecked(), "photos": [dict(file=f, **vars(p)) for f, _, p, _ in self.photos]}

    def conflicts(self):
        return [Path(f).name for f, _, p, _ in self.photos if self.box and overlaps(vars(p), self.box)]

    def set_patch(self, box, measured, ring):
        if (box, measured, ring) != (self.box, self.measured, self.ring):
            self.box, self.measured, self.ring = box, measured, ring
            self.render()

    def refresh(self, *_):
        self._render_timer.stop()
        self.render()
        self.changed.emit()

    def render(self):
        conflicts = self.conflicts()
        status = "Measured patch." if self.measured else "Estimated patch; Preview target measures its area."
        if conflicts:
            status += (" Cut from photos: " if self.priority.isChecked() else " Overlap: ") + ", ".join(conflicts)
        self.note.setText(status + " Photos are shown in colour here and recorded in grey.")
        side = 640
        self.ink = QImage(side, side, QImage.Format_RGBA8888)
        self.ink.fill(Qt.transparent)
        q = QPainter(self.ink)
        q.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        q.translate(side/2, side/2)
        q.scale(side/120, side/120)
        ring = QPainterPath()
        for r in self.ring:
            ring.addEllipse(QPointF(0, 0), r, r)
        patch = QPainterPath()
        if self.box:
            x0, x1, y0, y1 = self.box
            patch.addRect(QRectF(x0, -y1, x1-x0, y1-y0))
        q.setClipPath(ring.subtracted(patch) if self.priority.isChecked() else ring)
        used = QPainterPath() if conflicts and not self.priority.isChecked() else None
        for _, img, p, _ in self.photos:
            q.save()
            q.translate(p.x_mm, -p.y_mm)
            q.rotate(p.rotation_deg)
            q.scale(-1 if p.flip_h else 1, -1 if p.flip_v else 1)
            rect = QRectF(-p.width_mm/2, -p.height_mm/2, p.width_mm, p.height_mm)
            q.drawImage(rect, img)
            if used is not None:
                shape = QPainterPath()
                shape.addRect(rect)
                tr = QTransform().translate(p.x_mm, -p.y_mm).rotate(p.rotation_deg)
                used = used.united(tr.map(shape))
            q.restore()
        q.setClipPath(ring)
        if used is not None:
            q.fillPath(used.intersected(patch), QColor(245, 45, 50, 180))
        q.setClipping(False)
        q.setPen(QPen(QColor("#5ee1ac" if self.priority.isChecked() else "#ffbd55"), .5,
                      Qt.SolidLine if self.measured else Qt.DashLine))
        q.drawPath(patch)
        q.end()
