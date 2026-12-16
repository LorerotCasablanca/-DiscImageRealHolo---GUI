"""Picture-based modes share a disc canvas; each worker owns its optical model."""
import json
import tempfile
import time
from dataclasses import astuple, replace
from pathlib import Path

from PySide6.QtCore import QItemSelectionModel, QSize, Qt, Signal
from PySide6.QtGui import QImageReader, QKeySequence, QPixmap, QShortcut, QTransform
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QMessageBox, QPushButton, QSizePolicy, QVBoxLayout)

from ... import paths
from ..compute_tab import ModePanel
from ..disc_canvas import Placement
from ..multiview_dialog import MultiViewDialog
from ..photo_tools import fit_ring, flipped, photo_menu, ring_slot

LAYER_PLACEMENT = Qt.UserRole + 1
LAYER_PIXMAP = Qt.UserRole + 2
HISTORY_DEPTH = 100
MERGE_SECONDS = 0.7        # steps of the same kind this close together (wheel, arrows, spin box) are one undo step


def spin(low, high, value, step):
    s = QDoubleSpinBox()
    s.setDecimals(3 if step < 0.01 else 2)
    s.setRange(low, high)
    s.setSingleStep(step)
    s.setValue(value)
    s.setKeyboardTracking(False)
    return s


class ImageList(QListWidget):
    files_dropped = Signal(list)

    def sizeHint(self):
        # the natural height is small; the settings column hands the list whatever room is left
        return QSize(super().sizeHint().width(), 110)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            if event.possibleActions() & Qt.CopyAction and all(url.isLocalFile() for url in event.mimeData().urls()):
                event.setDropAction(Qt.CopyAction)
                event.accept()
            else:
                event.ignore()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            self.dragEnterEvent(event)
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls and event.possibleActions() & Qt.CopyAction and all(url.isLocalFile() for url in urls):
                self.files_dropped.emit([url.toLocalFile() for url in urls])
                event.setDropAction(Qt.CopyAction)
                event.accept()
            else:
                event.ignore()
        else:
            super().dropEvent(event)


class PicturePanel(ModePanel):
    fills_height = True      # the image list takes the spare height of the settings column

    def __init__(self, ctx):
        super().__init__(ctx)
        self.active = False
        self.position = Placement(0, 0, 92, 92) if self.key == "classic" else Placement(0, 43, 20, 20)
        self._undo, self._redo = [], []
        self._merge = (None, 0.0)
        self._gesture = False               # a drag on the canvas is under way
        self._refreshing = False
        self._primary = -1
        self._sel_sig = None
        self.effect = QComboBox()
        for label, key, _, _ in self.effects:
            self.effect.addItem(label, key)
        self.images = ImageList()
        self.images.files_dropped.connect(self._add_files)
        self.images.setToolTip("Drop image files here from File Explorer. Drag existing rows to reorder views."
                               if self.key != "classic" else
                               "Drop image files here from File Explorer. Drag rows to reorder them (the last is on "
                               "top). Shift+click selects a range of pictures, Ctrl+click adds or removes one.")
        self.images.setMinimumHeight(110)
        self.images.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.images.setDragDropMode(QAbstractItemView.InternalMove)
        self.images.setSelectionMode(QAbstractItemView.ExtendedSelection if self.key == "classic"
                                     else QAbstractItemView.SingleSelection)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setMaximumHeight(self.info.fontMetrics().lineSpacing() * 3)
        add = QPushButton("Add images...")
        add.clicked.connect(self._add)
        remove = QPushButton("Remove")
        remove.clicked.connect(self._remove)
        bar = QHBoxLayout()
        bar.addWidget(add); bar.addWidget(remove)
        self.button_bar = bar
        arrange_bar = None
        if self.key == "classic":
            self.arrange_btn = QPushButton("Arrange around ring")
            self.arrange_btn.setToolTip("Reset the pictures to evenly spaced positions inside the writing ring. "
                                        "With two or more pictures selected, only those are arranged.")
            self.arrange_btn.clicked.connect(self._arrange)
            self.radial_btn = QPushButton("Distribute radially uniformly")
            self.radial_btn.setToolTip("Like Arrange around ring, but each picture is also turned so that its "
                                       "bottom faces the disc centre. With two or more pictures selected, only "
                                       "those are distributed.")
            self.radial_btn.clicked.connect(lambda: self._arrange(radial=True))
            arrange_bar = QHBoxLayout()
            arrange_bar.addWidget(self.arrange_btn)
            arrange_bar.addWidget(self.radial_btn)
            canvas = ctx.canvas
            canvas.selection_changed.connect(self._select_from_canvas)
            canvas.others_moved.connect(self._others_moved)
            canvas.context_requested.connect(self._context_menu)
            canvas.action_requested.connect(self._canvas_action)
        for keys, slot in ((Qt.Key_Delete, self._remove), ("Ctrl+D", self._duplicate)):
            shortcut = QShortcut(QKeySequence(keys), self.images)
            shortcut.setContext(Qt.WidgetShortcut)
            shortcut.activated.connect(slot)
        self.images.setContextMenuPolicy(Qt.CustomContextMenu)
        self.images.customContextMenuRequested.connect(self._list_menu)
        form = QFormLayout()
        form.setFormAlignment(Qt.AlignLeft | Qt.AlignTop)
        form.addRow("Effect", self.effect)
        if self.key == "classic":
            self.dither = spin(0, 1, 0.75, 0.05)
            self.brightness = spin(-64, 64, 0, 1)
            self.linear = QCheckBox("Linearize sRGB")
            form.addRow("Dithering", self.dither)
            form.addRow("Brightness", self.brightness)
            form.addRow(self.linear)
            controls = (self.dither, self.brightness)
            self.linear.toggled.connect(self._invalidate)
        else:
            self.cell = spin(0.025, 0.25, 0.05, 0.005)
            self.turn = spin(-45, 45, 0, 1)
            self.tilt = spin(-45, 45, 0, 1)
            form.addRow("Grating cell (mm)", self.cell)
            form.addRow("Preview turn (deg)", self.turn)
            form.addRow("Preview tilt (deg)", self.tilt)
            controls = (self.cell, self.turn, self.tilt)
        self._controls = controls
        self._previewed = None          # state_key() of the last preview that succeeded
        for widget in controls:
            widget.valueChanged.connect(self._invalidate)
        self.preview_btn = QPushButton("Preview result")
        self.preview_btn.clicked.connect(self.preview)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        images_box = QGroupBox("Images and effect")
        inputs = QVBoxLayout(images_box)
        inputs.addLayout(form)
        inputs.addWidget(self.info)
        inputs.addWidget(self.images, 1)
        inputs.addLayout(bar)
        if arrange_bar is not None:
            inputs.addLayout(arrange_bar)
        lay.addWidget(images_box, 1)
        self.mix_btn = QPushButton("Add to Mixed disc")
        self.mix_btn.setToolTip("Keep this effect and its images as an independent picture on the Mixed disc.")
        self.mix_btn.clicked.connect(lambda: ctx.tab.panels["mixed"].add_from(self))
        clear = QPushButton("Clear inputs")
        clear.setToolTip("Start a new picture without changing any saved Mixed rows or files. Ctrl+Z restores inputs.")
        clear.clicked.connect(self._clear_inputs)
        mixed = QHBoxLayout()
        mixed.addWidget(self.mix_btn, 1)
        mixed.addWidget(clear)
        lay.addLayout(mixed)
        self.effect.currentIndexChanged.connect(self._effect_changed)
        self.images.model().rowsMoved.connect(self._rows_moved)
        if self.key == "classic":
            self.images.itemSelectionChanged.connect(self._list_selection_changed)
            self.images.currentRowChanged.connect(self._list_selection_changed)
        else:
            self.images.currentRowChanged.connect(self._refresh)
        ctx.canvas.placement_changed.connect(self._moved)
        ctx.canvas.gesture_started.connect(self._gesture_started)
        ctx.canvas.gesture_finished.connect(self._gesture_finished)
        ctx.picker.changed.connect(self._invalidate)
        self._effect_changed()
        self._base = self._capture()

    def _effect_changed(self, *_):
        _, key, lo, hi = self.effects[self.effect.currentIndex()]
        self.info.setText("Add one or more pictures, then click one on the disc or in the list to edit it. Right-click "
                          "a picture on the disc for more tools." if self.key == "classic" else
                          f"{lo}" + (f"-{hi}" if hi != lo else "") + " input images. Drag rows to set viewing order."
                          + (" Left eye first, right eye second." if key == "stereo" else ""))
        if self.key != "classic":
            x, y = (43, 0) if key in ("flip", "colorflip") else (0, 43)
            self.position = Placement(x, y, self.position.width_mm, self.position.height_mm, 0)
        if self.active and not self._refreshing:
            self._refresh()
            self._commit()

    def _files(self):
        return [self.images.item(i).data(Qt.UserRole) for i in range(self.images.count())]

    def _add(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Choose input images in viewing order", "",
                                                 "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
        if not files:
            return
        self._add_files(files)

    def add_files(self, files, placements=None, bottom=False):
        return self._add_files(files, placements, bottom)

    def _add_files(self, files, placements=None, bottom=False):
        invalid = [file for file in files if not Path(file).is_file() or not QImageReader(file).canRead()]
        if invalid:
            QMessageBox.warning(self, "Cannot import images",
                                "These files are missing or are not supported images:\n" + "\n".join(invalid))
            return False
        first = 0 if bottom and self.key == "classic" else self.images.count()
        pending = []
        for file in files:
            pix = None
            if self.key == "classic":
                reader = QImageReader(file)
                size = reader.size()
                if max(size.width(), size.height()) > 1200:
                    reader.setScaledSize(size.scaled(QSize(1200, 1200), Qt.KeepAspectRatio))
                pix = QPixmap.fromImage(reader.read())
                if pix.isNull():
                    QMessageBox.warning(self, "Cannot import image", f"{file}: {reader.errorString()}")
                    return False
            pending.append((file, pix))
        self.images.blockSignals(True)
        for k, (file, pix) in enumerate(pending):
            placement = (Placement(**placements[k]) if placements and self.key == "classic" else None)
            self.images.insertItem(first + k, self._new_item(file, pix, placement))
        self.images.blockSignals(False)
        if self.key == "classic":
            # Keep existing placements when appending, including a hand-positioned first photo.
            if not placements:
                self._layout(start=first)
            self._select_rows([first], first)
            self._refresh()
        else:
            if first == 0 and pending:
                size = QImageReader(pending[0][0]).size()
                if not size.isEmpty():
                    self.position = replace(self.position,
                                            height_mm=self.position.width_mm * size.height() / size.width())
            self.images.setCurrentRow(0)
            self._refresh()
        self._commit()
        return True

    @staticmethod
    def _new_item(file, pix=None, placement=None):
        item = QListWidgetItem(Path(file).name)
        item.setData(Qt.UserRole, file)
        item.setToolTip(file)
        if pix is not None:
            item.setData(LAYER_PIXMAP, pix)
        if placement is not None:
            item.setData(LAYER_PLACEMENT, placement)
        return item

    # ---- Classic collage: selection ----------------------------------------------------------------------------
    def _selected_rows(self):
        return sorted(index.row() for index in self.images.selectedIndexes())

    def _select_rows(self, rows, current):
        """Select exactly these rows and make `current` the primary one, without notifying anybody."""
        self.images.blockSignals(True)
        self.images.clearSelection()
        for row in rows:
            self.images.item(row).setSelected(True)
        if 0 <= current < self.images.count():
            self.images.selectionModel().setCurrentIndex(self.images.model().index(current, 0),
                                                         QItemSelectionModel.NoUpdate)
        self.images.blockSignals(False)

    def _sig(self):
        return tuple(self._selected_rows()), self.images.currentRow()

    def _list_selection_changed(self, *_):
        if self.active and not self._refreshing and self._sig() != self._sel_sig:
            self._refresh()
            self._commit()

    def _select_from_canvas(self, rows, current):
        if self.active:
            self._select_rows(rows, current)
            self._refresh()
            self._commit()

    def _rows_moved(self, *_):
        self._refresh()
        self._commit("reorder")

    # ---- Classic collage: arranging ----------------------------------------------------------------------------
    def _layout(self, start=0, radial=False):
        """Place pictures on evenly spaced slots of the writing ring. A selection of two or more pictures is
        distributed among themselves; otherwise every picture from `start` on gets the slot of its row."""
        count = self.images.count()
        canvas = self.ctx.canvas
        rows = self._selected_rows()
        chosen = start == 0 and len(rows) > 1
        targets = rows if chosen else list(range(start, count))
        total = len(rows) if chosen else count
        for k, i in enumerate(targets):
            item = self.images.item(i)
            pix = item.data(LAYER_PIXMAP)
            old = item.data(LAYER_PLACEMENT)
            item.setData(LAYER_PLACEMENT, Placement(
                *ring_slot(k if chosen else i, total, (pix.width(), pix.height()),
                           (canvas.inner_mm, canvas.outer_mm), radial),
                old.flip_h if old else False, old.flip_v if old else False))

    def _arrange(self, _checked=False, *, radial=False):
        self._layout(radial=radial)
        self._refresh()
        self._commit()

    # ---- Classic collage: editing the selection ----------------------------------------------------------------
    def _edit_selection(self, change, merge=None):
        rows = self._selected_rows()
        if not rows:
            return
        for row in rows:
            item = self.images.item(row)
            before = item.data(LAYER_PLACEMENT) or Placement()
            item.setData(LAYER_PLACEMENT, change(before))
        self._refresh()
        self._commit(merge)

    _flipped = staticmethod(flipped)

    def _reorder(self, how):
        count = self.images.count()
        selected = set(self._selected_rows())
        order = list(range(count))
        if how == "front":
            order = [i for i in order if i not in selected] + [i for i in order if i in selected]
        elif how == "back":
            order = [i for i in order if i in selected] + [i for i in order if i not in selected]
        elif how == "forward":
            for i in range(count - 2, -1, -1):
                if order[i] in selected and order[i + 1] not in selected:
                    order[i], order[i + 1] = order[i + 1], order[i]
        else:
            for i in range(1, count):
                if order[i] in selected and order[i - 1] not in selected:
                    order[i], order[i - 1] = order[i - 1], order[i]
        if order == list(range(count)):
            return
        entries = self._entries()
        current = self.images.currentRow()
        self._load([entries[i] for i in order], [k for k, i in enumerate(order) if i in selected],
                   order.index(current) if current in order else -1)
        self._commit()

    def _duplicate(self):
        rows = self._selected_rows()
        if not rows or not self.active:
            return
        entries = self._entries()
        copies = []
        for r in rows:
            file, pix, p = entries[r]
            copies.append((file, pix, replace(p, x_mm=p.x_mm + 3, y_mm=p.y_mm - 3) if self.key == "classic" else p))
        first = len(entries)
        self._load(entries + copies, list(range(first, first + len(copies))), first + len(copies) - 1)
        self._commit()

    def _remove(self):
        rows = self._selected_rows()
        if not rows:
            return
        entries = [e for i, e in enumerate(self._entries()) if i not in rows]
        keep = min(rows[0], len(entries) - 1)
        self._load(entries, [keep] if keep >= 0 else [], keep)
        self._commit()

    def _clear_inputs(self):
        self._load([], [], -1)
        self._commit()

    def _canvas_action(self, name):
        if not self.active:
            return
        if name == "delete":
            self._remove()
        elif name == "duplicate":
            self._duplicate()
        elif name == "select_all":
            count = self.images.count()
            self._select_rows(list(range(count)), self._primary if self._primary >= 0 else count - 1)
            self._refresh()
            self._commit()

    def _list_menu(self, pos):
        item = self.images.itemAt(pos)
        if item is not None:
            if not item.isSelected():
                self.images.setCurrentItem(item)
            self._context_menu(self.images.row(item), self.images.viewport().mapToGlobal(pos))

    def _context_menu(self, _row, pos):
        if not self.active:
            return
        rows = self._selected_rows()
        if rows and not self.ctx.tab.busy():
            classic = self.key == "classic"
            photo_menu(self, rows, self.images.count(), self._reorder, self._edit_selection, self._duplicate,
                       self._remove, fit=self._fit_selected if classic else None, sequence=not classic).exec(pos)

    def _fit_selected(self):
        self._edit_selection(lambda p: fit_ring(p, self.ctx.canvas.outer_mm))

    # ---- Picture lists and their placement: undo and redo ------------------------------------------------------
    def _entries(self):
        return [(self.images.item(i).data(Qt.UserRole), self.images.item(i).data(LAYER_PIXMAP),
                 self.images.item(i).data(LAYER_PLACEMENT)) for i in range(self.images.count())]

    def _capture(self):
        position = None if self.key == "classic" else self.position
        return self._entries(), self._selected_rows(), self.images.currentRow(), self.effect.currentIndex(), position

    @staticmethod
    def _content_key(state):
        entries = [(file, pix.cacheKey() if pix is not None else 0, placement) for file, pix, placement in state[0]]
        return entries, state[3:]

    def _commit(self, merge=None):
        """Record the collage as it is now as an undo step, unless only the selection changed. Steps with the same
        `merge` label that follow each other closely (mouse wheel, arrow keys, spin boxes) become one step."""
        if self._refreshing:
            return
        state = self._capture()
        now = time.monotonic()
        if self._content_key(state) == self._content_key(self._base):
            self._base = state
            return
        if merge is None or merge != self._merge[0] or now - self._merge[1] > MERGE_SECONDS:
            self._undo.append(self._base)
            del self._undo[:-HISTORY_DEPTH]
        self._redo.clear()
        self._base = state
        self._merge = (merge, now)

    def history(self, undo):
        """Edit > Undo (Ctrl+Z) and Redo (Ctrl+Y); False when there is nothing to undo or redo."""
        return self._history(undo)

    def _history(self, undo):
        if not self.active or self._gesture or self.ctx.tab.busy():
            return False
        source, target = (self._undo, self._redo) if undo else (self._redo, self._undo)
        if not source:
            return False
        target.append(self._capture())
        self._load(*source.pop())
        self._base = self._capture()
        self._merge = (None, 0.0)
        return True

    def _load(self, entries, rows, current, effect=None, position=None):
        self._refreshing = True
        if effect is not None:
            self.effect.setCurrentIndex(effect)
        if position is not None:
            self.position = position
        self.images.blockSignals(True)
        self.images.clear()
        for file, pix, placement in entries:
            self.images.addItem(self._new_item(file, pix, placement))
        self.images.blockSignals(False)
        self._refreshing = False
        self._select_rows(rows, current)
        self._refresh()

    def _gesture_started(self):
        self._gesture = self.active

    def _gesture_finished(self):
        if self._gesture:
            self._gesture = False
            self._commit()

    def _others_moved(self, placements):
        if self.active:
            for row, placement in placements.items():
                self.images.item(row).setData(LAYER_PLACEMENT, placement)
            self._invalidate()
            if not self._gesture:
                self._commit("edit")

    def _target(self, *_):
        if self.active:
            if self.key == "classic":
                item = self.images.item(self._primary) if self._primary >= 0 else None
                self.ctx.target_view.set_pixmap(item.data(LAYER_PIXMAP) if item else None)
            else:
                item = self.images.currentItem()
                self.ctx.target_view.set_pixmap(self._frame_pixmap(item) if item else None)

    @staticmethod
    def _frame_pixmap(item):
        pix = QPixmap(item.data(Qt.UserRole))
        p = item.data(LAYER_PLACEMENT)
        if p is not None and (p.rotation_deg or p.flip_h or p.flip_v):
            pix = pix.transformed(QTransform().rotate(p.rotation_deg).scale(-1 if p.flip_h else 1,
                                                                           -1 if p.flip_v else 1))
        return pix

    def _invalidate(self, *_):
        if self.active:
            self.ctx.sim_view.set_pixmap(None)
            self.preview_btn.setEnabled(self.ctx.picker.geometry() is not None and not self.problems())
            self.changed.emit()

    def _moved(self, pos):
        if self.active:
            self.position = pos
            if self.key == "classic":
                if self._primary >= 0 and self._primary < self.images.count():
                    self.images.item(self._primary).setData(LAYER_PLACEMENT, pos)
            if not self._gesture and not self._refreshing:
                self._commit("edit")
            self._invalidate()

    def _refresh(self, *_):
        if not self.active or self._refreshing:
            return
        files = self._files()
        canvas = self.ctx.canvas
        self._refreshing = True
        try:
            if self.key == "classic":
                rows = self._selected_rows()
                row = self.images.currentRow()
                if rows and row not in rows:
                    row = rows[-1]
                    self._select_rows(rows, row)
                if not rows:
                    row = -1
                self._primary = row
                layers = [(self.images.item(i).data(LAYER_PIXMAP), self.images.item(i).data(LAYER_PLACEMENT))
                          for i in range(len(files))]
                pix = None
                if row >= 0:
                    pix, self.position = layers[row]
                canvas.show_collage(layers, row, rows)
                canvas.set_pixmap(pix)
                canvas.show_content(row >= 0 or not files)
                self.arrange_btn.setEnabled(len(files) > 1)
                self.radial_btn.setEnabled(len(files) > 1)
                self._sel_sig = self._sig()
            else:
                pix = self._frame_pixmap(self.images.currentItem() or self.images.item(0)) if files else None
                canvas.set_pixmap(pix, aspect=self.position.height_mm / max(1e-9, self.position.width_mm))
            canvas.set_placement(self.position, emit=True)
            self._target()
        finally:
            self._refreshing = False

    def activate(self):
        self.active = True
        self._refresh()

    def deactivate(self):
        self.active = False

    def problems(self):
        files = self._files()
        _, _, lo, hi = self.effects[self.effect.currentIndex()]
        if len(files) < lo or (hi is not None and len(files) > hi):
            if hi is None:
                return ["Add at least one input picture."]
            return [f"Choose {lo} input image(s)." if lo == hi else f"Choose between {lo} and {hi} input images."]
        if any(not Path(f).is_file() for f in files):
            return ["An input file no longer exists."]
        g = self.ctx.picker.geometry()
        if g and g.problems(self.ctx.picker.media()):
            return g.problems(self.ctx.picker.media())
        if self.key != "classic" and g and g.usable_sectors and g.usable_sectors < g.total_sectors:
            return ["DDS writes the full disc; the selected profile limits usable sectors."]
        if g and g.twist_deg_per_mm:
            return ["This picture engine cannot apply radial twist. Choose a compatible calibration."]
        if self.key == "classic":
            for i in range(len(files)):
                pos = self.images.item(i).data(LAYER_PLACEMENT)
                if pos and max(pos.width_mm, pos.height_mm) > 120.000001:
                    return [f"Picture {i+1} exceeds 120 mm. Select it and reduce its size."]
        elif max(self.position.width_mm, self.position.height_mm) > 120:
            return ["The picture dimensions exceed 120 mm."]
        return []

    def _classic_placement(self, outer_mm):
        layers = [self.images.item(i).data(LAYER_PLACEMENT) for i in range(self.images.count())]
        # only the layer list can mirror a picture
        if len(layers) > 1 or any(layer.flip_h or layer.flip_v for layer in layers):
            return {"layers": [layer.to_dict() for layer in layers]}
        p = layers[0] if layers else self.position
        return {"fit": "contain", "offset_x_mm": p.x_mm, "offset_y_mm": p.y_mm,
                "scale": max(p.width_mm, p.height_mm) / (2 * outer_mm), "rotation_deg": p.rotation_deg}

    def picture_spec(self):
        if self.key == "classic":
            return {"mode": self.key, "effect": self.effect.currentData(), "inputs": self._files(),
                    "parameters": {"dither_strength": self.dither.value(), "brightness": self.brightness.value(),
                                   "srgb_linearization": self.linear.isChecked()},
                    "placement": {"layers": [p.to_dict() for _, _, p in self._entries()]}}
        spec = {"mode": self.key, "effect": self.effect.currentData(), "inputs": self._files(),
                "parameters": {"cell_mm": self.cell.value(), "turn_deg": self.turn.value(), "tilt_deg": self.tilt.value()},
                "placement": self.position.to_dict()}
        frames = [p or Placement() for _, _, p in self._entries()]
        if any(p.rotation_deg or p.flip_h or p.flip_v for p in frames):
            spec["input_transforms"] = [dict(rotation_deg=p.rotation_deg, flip_h=p.flip_h, flip_v=p.flip_v)
                                        for p in frames]
        return spec

    def _command(self, folder, name, preview):
        pick = self.ctx.picker
        g, cal = pick.geometry(), pick.calibration()
        if not g or not cal:
            raise ValueError("Choose a calibration.")
        job = self.picture_spec()
        if self.key == "classic":
            script = paths.engine_script("classic", "classic_worker.py")
            job["placement"] = self._classic_placement(g.outer_mm)
            if pick.media() == "cd-r":
                script = paths.engine_script("classic", "cd_worker.py")
            else:
                # The requested scale is relative to the GUI's full calibrated diameter.
                job["parameters"]["placement_radius_mm"] = g.outer_mm
        else:
            script = paths.engine_script("dds", "dds_worker.py")
        job.update(geometry=g.to_dict(), calibration=cal.id, media=pick.media(), media_ids=pick.media_ids(),
                   name=name, output_dir=str(folder.resolve()))
        request = folder / (name + ".request.json")
        request.write_text(json.dumps(job, indent=2), encoding="utf-8")
        args = (["--preview"] if preview else []) + ["--job", str(request.resolve())]
        return paths.worker_command(script, args), str(script.parent), paths.worker_environment(script)

    def command(self, out_dir, name):
        return self._command(out_dir, name, False)

    def state_key(self):
        c = self.ctx.picker.calibration()
        rows = [(file, pix.cacheKey() if pix is not None else 0, astuple(p) if p is not None else None)
                for file, pix, p in self._entries()]
        return (self.effect.currentData(), tuple(w.value() for w in self._controls),
                self.linear.isChecked() if self.key == "classic" else None, astuple(self.position), tuple(rows),
                c.id if c else None, self.ctx.picker.media())

    def checked(self):
        return self._previewed is not None and self._previewed == self.state_key()

    def preview(self):
        if self.ctx.tab.busy() or self.problems() or not self.ctx.picker.geometry():
            return
        key = self.state_key()

        def shown(result):
            self._previewed = key
            return self.finished(result)
        try:
            temp = tempfile.TemporaryDirectory(prefix="discholo-picture-")
            cmd = self._command(Path(temp.name), self.key, True)
            task = self.ctx.run_worker(*cmd, on_result=shown, title="Picture preview")
            task.finished.connect(lambda *_: temp.cleanup())
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Preview failed", str(exc))

    def finished(self, result):
        previews = result.get("previews", {})
        self.ctx.sim_view.set_path(previews.get("simulated"))
        self.ctx.show_tab(self.ctx.sim_view)
        return result.get("sidecar")


class ClassicPanel(PicturePanel):
    key, title = "classic", "Classic"
    tip = "A monochrome picture made from bright and dark disc textures."
    media = ("dvd-r", "cd-r")
    effects = [("Classic picture or collage", "picture", 1, None)]


class LenticularPanel(PicturePanel):
    key, title = "lenticular", "Lenticular"
    tip = "Separate monochrome views for the two eyes, a flip, or a sequence revealed by turning the disc."
    effects = [("Stereo pair", "stereo", 2, 2), ("B&W flip", "flip", 2, 2),
               ("B&W animation", "animation", 2, 255)]

    def __init__(self, ctx):
        super().__init__(ctx)
        self.views_btn = QPushButton("Make views...")
        self.views_btn.setToolTip("Make the frames of a multi-view picture from a 3D scene or model (seen in depth, "
                                  "or coming out of the disc), a video or an animated GIF. They replace the list "
                                  "and the effect becomes B&W animation.")
        self.views_btn.clicked.connect(self._make_views)
        self.button_bar.addWidget(self.views_btn)

    def _make_views(self):
        if self.ctx.tab.busy():
            return
        p = self.position
        dialog = MultiViewDialog(self, p.width_mm, (p.x_mm, p.y_mm), self._editor_scene())
        job = dialog.job() if dialog.exec() == QDialog.Accepted else None
        if job is None:
            return
        name = Path(job["source"]).name
        stem = name[:-len(".scene.json")] if name.lower().endswith(".scene.json") else Path(name).stem
        root = paths.default_jobs_dir() / "views"
        out = root / f"{stem}-{job['views']}"
        k = 2
        while out.exists():
            out = root / f"{stem}-{job['views']}-{k}"
            k += 1
        try:
            out.mkdir(parents=True)
            job["output_dir"] = str(out)
            request = out / "views.request.json"
            request.write_text(json.dumps(job, indent=2), encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(self, "Make views", str(exc))
            return
        center = (p.x_mm, p.y_mm)
        script = paths.engine_script("dds", "views_worker.py")
        self.ctx.run_worker(paths.worker_command(script, ["--job", str(request.resolve())]), str(script.parent),
                            paths.worker_environment(script), on_result=lambda r: self.views_made(r, center),
                            title="Making views")

    def _editor_scene(self):
        """None, or a function that writes the Hologram 3D scene editor's models as a scene and returns its XML."""
        editor = getattr(self.ctx.tab.panels.get("hologram"), "editor", None)
        if editor is None or not editor.models:
            return None
        return lambda: editor.export(paths.default_jobs_dir() / "views" / "scene", "editor-scene", "patch",
                                     eye_distance_mm=500.0)

    def views_made(self, result, center):
        """Replace the list with the made frames as one undo step, as a B&W animation at the place they were made
        for (a 3D scene also sets the picture's width)."""
        frames = result.get("frames") or []
        if not frames:
            return
        before = self._base = self._capture()
        self._refreshing = True
        try:
            self.effect.setCurrentIndex(self.effect.findData("animation"))
        finally:
            self._refreshing = False
        width = result.get("width_mm") or self.position.width_mm
        self.position = replace(self.position, x_mm=center[0], y_mm=center[1], width_mm=width,
                                height_mm=width * float(result.get("aspect") or 1.0))
        self.images.blockSignals(True)
        self.images.clear()
        self.images.blockSignals(False)
        if not self._add_files(frames):
            self._load(*before)
        elif result.get("note"):
            QMessageBox.information(self, "Make views", result["note"])


class ColorPanel(PicturePanel):
    key, title = "color", "Color"
    tip = "Diffractive color under a white light source. The preview shows the left and right eye side by side."
    effects = [("Color image or sequence", "color", 1, 6), ("Color flip", "colorflip", 2, 2)]
