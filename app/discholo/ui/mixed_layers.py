"""Editable Classic layers and a shared, disc-plane texture for both geometric views."""
from pathlib import Path
from dataclasses import replace
import math

from PIL import Image, ImageOps
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QShortcut, QTransform
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout)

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
        self.box = None
        self.measured = False
        self.ring = (24, 58)
        self.ink = QImage()
        f = QFormLayout(self)
        self.tool = QComboBox()
        self.tool.addItems(["Edit 3D models", "Move photos on disc", "Move patch (12 o'clock)"])
        f.addRow("Drag tool", self.tool)
        self.list = QComboBox()
        f.addRow("Photo", self.list)
        row = QHBoxLayout()
        add = QPushButton("Add photos...")
        add.clicked.connect(self.browse)
        self.remove = QPushButton("Remove photo")
        self.remove.clicked.connect(self.remove_photo)
        row.addWidget(add)
        row.addWidget(self.remove)
        self.tools = QPushButton("Photo tools...")
        self.tools.clicked.connect(lambda: self.photo_menu(self.tools.mapToGlobal(self.tools.rect().bottomLeft())))
        row.addWidget(self.tools)
        f.addRow(row)
        self.layout_button = QPushButton("Edit photo layout...")
        self.layout_button.clicked.connect(self.edit_layout)
        f.addRow(self.layout_button)
        for key, slot in (("Ctrl+Z", lambda: self.history(True)), ("Ctrl+Y", lambda: self.history(False)),
                          ("Ctrl+Shift+Z", lambda: self.history(False)), ("Ctrl+D", self.duplicate)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(slot)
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
        self.list.currentIndexChanged.connect(self.select)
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
        at = 0
        for i, file in enumerate(files):
            try:
                with Image.open(file) as im:
                    w, h = im.size
                    im.thumbnail((768, 768))
                    rgba = im.convert("RGBA")
                    thumb = ImageOps.grayscale(rgba).convert("RGBA")
                    thumb.putalpha(rgba.getchannel("A"))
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
                if (not all(math.isfinite(v) for v in vars(p).values()) or not 0 < p.width_mm <= 120
                        or not math.isclose(p.height_mm, p.width_mm * h/w, abs_tol=.002)):
                    raise ValueError("Invalid placement or changed image dimensions.")
            except (OSError, ValueError, KeyError, TypeError) as e:
                errors.append(f"{file}: {e}")
                continue
            index = at if bottom else len(self.photos)
            at += 1
            self.photos.insert(index, (str(Path(file).resolve()), img, p, h/w))
            self.list.insertItem(index, Path(file).name)
            self.list.setCurrentIndex(index)
            self.tool.setCurrentIndex(1)
        if at:
            self.select()
            self._record(before)
        return errors

    def remove_photo(self):
        i = self.list.currentIndex()
        if i >= 0:
            before = self.snapshot()
            self.photos.pop(i)
            self._load(self.photos, min(i, len(self.photos) - 1))
            self._record(before)

    def snapshot(self):
        return list(self.photos), self.list.currentIndex()

    def _record(self, before):
        if before[0] != self.photos:
            self._undo.append(before)
            del self._undo[:-100]
            self._redo.clear()

    def _load(self, photos, index):
        self.photos = list(photos)
        self.list.blockSignals(True)
        self.list.clear()
        self.list.addItems([Path(file).name for file, *_ in self.photos])
        self.list.setCurrentIndex(index)
        self.list.blockSignals(False)
        self.select()

    def history(self, undo):
        source, target = (self._undo, self._redo) if undo else (self._redo, self._undo)
        if source and self._before_drag is None:
            target.append(self.snapshot())
            self._load(*source.pop())

    def clear_history(self):
        self._undo.clear()
        self._redo.clear()

    def begin_drag(self):
        self._before_drag = self.snapshot()

    def end_drag(self):
        if self._before_drag is not None:
            self._record(self._before_drag)
            self._before_drag = None

    def _edit_photo(self, change):
        i = self.list.currentIndex()
        if i >= 0:
            before = self.snapshot()
            path, image, p, ratio = self.photos[i]
            self.photos[i] = path, image, change(p), ratio
            self.select()
            if self._before_drag is None:
                self._record(before)

    def _reorder(self, how):
        i = self.list.currentIndex()
        if i < 0:
            return
        before = self.snapshot()
        last = len(self.photos) - 1
        dest = {"back": 0, "backward": max(0, i - 1), "forward": min(last, i + 1), "front": last}[how]
        self.photos.insert(dest, self.photos.pop(i))
        self._load(self.photos, dest)
        self._record(before)

    def duplicate(self):
        i = self.list.currentIndex()
        if i >= 0:
            before = self.snapshot()
            path, image, p, ratio = self.photos[i]
            self.photos.append((path, image, replace(p, x_mm=min(60, p.x_mm + 3),
                                                     y_mm=max(-60, p.y_mm - 3)), ratio))
            self._load(self.photos, len(self.photos) - 1)
            self._record(before)

    def photo_menu(self, pos):
        i = self.list.currentIndex()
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
        current = self.list.currentIndex()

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
                       current if current >= 0 else self.list.currentIndex())
            self._record(before)

    def select(self, *_):
        i = self.list.currentIndex()
        valid = 0 <= i < len(self.photos)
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
        self.refresh()

    def edit(self, *_):
        i = self.list.currentIndex()
        if not 0 <= i < len(self.photos):
            return
        path, img, p, ratio = self.photos[i]
        x, y, w, rot = [s.value() for s in self.fields]
        before = self.snapshot()
        self.photos[i] = path, img, replace(p, x_mm=x, y_mm=y, width_mm=w, height_mm=w * ratio,
                                           rotation_deg=rot), ratio
        self.refresh()
        if self._before_drag is None:
            self._record(before)

    def move(self, x, y):
        self.fields[0].blockSignals(True)
        self.fields[0].setValue(x)
        self.fields[0].blockSignals(False)
        self.fields[1].blockSignals(True)
        self.fields[1].setValue(y)
        self.fields[1].blockSignals(False)
        self.edit()

    def hit(self, x, y):
        for i in reversed(range(len(self.photos))):
            p = self.photos[i][2]
            t = math.radians(p.rotation_deg)
            dx, dy = x - p.x_mm, y - p.y_mm
            if (abs(dx * math.cos(t) - dy * math.sin(t)) <= p.width_mm/2 and
                    abs(dx * math.sin(t) + dy * math.cos(t)) <= p.height_mm/2):
                return i
        return None

    def spec(self):
        return {"priority": self.priority.isChecked(), "photos": [dict(file=f, **vars(p)) for f, _, p, _ in self.photos]}

    def conflicts(self):
        return [Path(f).name for f, _, p, _ in self.photos if self.box and overlaps(vars(p), self.box)]

    def set_patch(self, box, measured, ring):
        if (box, measured, ring) != (self.box, self.measured, self.ring):
            self.box, self.measured, self.ring = box, measured, ring
            self.render()

    def refresh(self, *_):
        self.render()
        self.changed.emit()

    def render(self):
        conflicts = self.conflicts()
        status = "Measured patch." if self.measured else "Estimated patch; Preview target measures its area."
        if conflicts:
            status += (" Cut from photos: " if self.priority.isChecked() else " Overlap: ") + ", ".join(conflicts)
        self.note.setText(status)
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
        used = QPainterPath()
        for _, img, p, _ in self.photos:
            q.save()
            q.translate(p.x_mm, -p.y_mm)
            q.rotate(p.rotation_deg)
            q.scale(-1 if p.flip_h else 1, -1 if p.flip_v else 1)
            rect = QRectF(-p.width_mm/2, -p.height_mm/2, p.width_mm, p.height_mm)
            q.drawImage(rect, img)
            shape = QPainterPath()
            shape.addRect(rect)
            tr = QTransform().translate(p.x_mm, -p.y_mm).rotate(p.rotation_deg)
            used = used.united(tr.map(shape))
            q.restore()
        q.setClipPath(ring)
        if conflicts and not self.priority.isChecked():
            q.fillPath(used.intersected(patch), QColor(245, 45, 50, 180))
        q.setPen(QPen(QColor("#5ee1ac" if self.priority.isChecked() else "#ffbd55"), .5,
                      Qt.SolidLine if self.measured else Qt.DashLine))
        q.drawPath(patch)
        q.end()
