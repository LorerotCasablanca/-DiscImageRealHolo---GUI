"""A mixed DVD links the saved hologram list and keeps independent snapshots of the picture editors."""
import copy
import json
import math
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, QTimer
from PySide6.QtGui import QTransform
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QListWidget, QMessageBox, QPushButton,
                               QVBoxLayout)

from ... import paths
from ..compute_tab import ModePanel
from ..disc_canvas import Placement
from ..history import History
from ..photo_tools import thumbnail
from ..widgets import ImageView
from .hologram import POSITIONS, SCRIPT, clock, footprint, overlap, to_disc


class MixedPanel(ModePanel):
    key, title = "mixed", "Mixed"
    tip = "One DVD-R with independent effects. Build each picture in its own mode and press Add to Mixed disc."
    fills_height = True

    def __init__(self, ctx):
        super().__init__(ctx)
        self.active = self.drawing = False
        self.preview_key = None
        self.previews = {}
        self.holo = ctx.tab.panels["hologram"]
        self.pictures = []
        self.include = QCheckBox()
        self.include.setChecked(True)
        self.saved = paths.user_dir() / "mixed-disc.json"
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(250)
        self._save_timer.timeout.connect(self.save)
        self.layout_view = ImageView()
        self.layout_view.note = "Mixed DVD layout: picture first frames and measured hologram positions."
        self.preview_btn = QPushButton("Preview mixed disc")
        self.preview_btn.clicked.connect(lambda: self.preview())
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.include)
        self.holo_note = QLabel()
        self.holo_note.setWordWrap(True)
        lay.addWidget(self.holo_note)
        edit = QPushButton("Edit holograms in Hologram")
        edit.clicked.connect(lambda: self.switch("hologram"))
        lay.addWidget(edit)
        tip = QLabel("Pictures: select one to drag, resize or turn it. Use a clock position to move it without "
                     "turning. Edit the source mode, then Replace to change its contents.")
        tip.setWordWrap(True)
        lay.addWidget(tip)
        self.list = QListWidget()
        self.list.setMinimumHeight(100)
        lay.addWidget(self.list, 1)
        bar = QHBoxLayout()
        self.position = QComboBox()
        self.position.addItem("Move to...")
        for label, angle in POSITIONS:
            self.position.addItem(label, angle)
        self.position.activated.connect(self.move_clock)
        bar.addWidget(self.position)
        self.replace_btn = QPushButton("Replace")
        self.replace_btn.setToolTip("Use the current contents of the selected picture's source mode. Keep its position.")
        self.replace_btn.clicked.connect(self.replace)
        self.remove_btn = QPushButton("Remove")
        self.remove_btn.clicked.connect(self.remove)
        bar.addWidget(self.replace_btn)
        bar.addWidget(self.remove_btn)
        lay.addLayout(bar)
        self.undo = History(self.capture, self.restore, key=lambda s: (s["pictures"], s["include"]))
        if self.saved.exists():
            try:
                self.restore(json.loads(self.saved.read_text(encoding="utf-8")))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                ctx.log.append(f"Cannot load mixed disc: {exc}")
        self.undo.reset()
        self.list.currentRowChanged.connect(self.draw)
        self.include.toggled.connect(self.commit)
        ctx.canvas.placement_changed.connect(self.moved)
        ctx.canvas.selection_changed.connect(self.select)
        ctx.canvas.gesture_started.connect(self.begin)
        ctx.canvas.gesture_finished.connect(self.end)
        ctx.canvas.action_requested.connect(self.action)
        ctx.picker.changed.connect(self.calibration_changed)

    def switch(self, key):
        next(b for b in self.ctx.tab.mode_group.buttons() if b.property("mode") == key).click()

    def entries(self):
        return self.holo.holograms if self.include.isChecked() else []

    def capture(self):
        return {"pictures": copy.deepcopy(self.pictures), "include": self.include.isChecked(),
                "row": self.list.currentRow()}

    def restore(self, state):
        pictures = copy.deepcopy(state["pictures"])
        for item in pictures:
            Placement(**item["placement"])
            if not item["inputs"] or item["mode"] not in ("classic", "lenticular", "color"):
                raise ValueError("Invalid picture on mixed disc.")
        self.pictures = pictures
        with QSignalBlocker(self.include):
            self.include.setChecked(state["include"])
        self.refresh(state["row"])

    def save(self):
        self._save_timer.stop()
        try:
            temp = self.saved.with_suffix(".tmp")
            temp.write_text(json.dumps(self.capture(), indent=2), encoding="utf-8")
            temp.replace(self.saved)
        except OSError as exc:
            QMessageBox.warning(self, "Cannot save mixed disc", str(exc))

    def flush_pending(self):
        if self._save_timer.isActive() or self.undo.busy:
            self.save()

    def commit(self, *_):
        self.refresh(self.list.currentRow())
        if self.undo.commit():
            self.save()

    def history(self, undo):
        if not self.undo.step(undo):
            return False
        self.save()
        return True

    def add_from(self, panel, replace=False):
        problems = panel.problems()
        if problems or self.ctx.picker.media() != "dvd-r":
            QMessageBox.warning(self, "Mixed disc", "\n".join(problems) or "Choose DVD-R for a mixed disc.")
            return
        spec = panel.picture_spec()
        specs = [spec]
        if panel.key == "classic":
            specs = [dict(spec, inputs=[file], placement=p) for file, p in
                     zip(spec["inputs"], spec["placement"]["layers"])]
        if replace:
            row = self.list.currentRow()
            if len(specs) != 1:
                QMessageBox.warning(self, "Replace", "Prepare a single picture in the source mode first.")
                return
            old = self.pictures[row]["placement"]
            p = specs[0]["placement"]
            p.update(x_mm=old["x_mm"], y_mm=old["y_mm"], rotation_deg=old["rotation_deg"])
            p.update(height_mm=old["width_mm"] * p["height_mm"] / p["width_mm"], width_mm=old["width_mm"])
            self.pictures[row] = specs[0]
        else:
            row = len(self.pictures)
            self.pictures.extend(specs)
        self.refresh(row)
        if self.undo.commit():
            self.save()
        if not self.active:
            self.switch(self.key)
        self.ctx.show_tab(self.ctx.canvas)

    def replace(self):
        row = self.list.currentRow()
        if row >= 0:
            self.add_from(self.ctx.tab.panels[self.pictures[row]["mode"]], replace=True)

    def remove(self):
        row = self.list.currentRow()
        if row >= 0:
            del self.pictures[row]
            self.commit()

    def action(self, key):
        if self.active and key == "delete":
            self.remove()

    def activate(self):
        self.active = True
        self.ctx.previews.insertTab(2, self.layout_view, "Mixed layout")
        self.refresh(self.list.currentRow())
        if self.checked():
            self.show_images()
        self.ctx.show_tab(self.ctx.canvas)

    def deactivate(self):
        if self.active:
            self.end()
            self.flush_pending()
            self.active = False
            self.ctx.previews.removeTab(self.ctx.previews.indexOf(self.layout_view))

    def refresh(self, row):
        with QSignalBlocker(self.list):
            self.list.clear()
            for i in range(len(self.pictures)):
                self.list.addItem(self.label(i))
            self.list.setCurrentRow(max(0, min(row, len(self.pictures)-1)) if self.pictures else -1)
        self.draw()

    def label(self, i):
        item = self.pictures[i]
        p = item["placement"]
        where = clock(math.degrees(math.atan2(p["x_mm"], p["y_mm"])))
        return f"{where}   {item['effect']} ({len(item['inputs'])})   {Path(item['inputs'][0]).name}"

    def select(self, rows, row):
        if self.active:
            if row != self.list.currentRow():
                self.list.setCurrentRow(row)
            elif len(rows) != 1:
                self.draw()

    @staticmethod
    def pixmap(item):
        pix = thumbnail(item["inputs"][0])
        if item.get("input_transforms"):
            p = item["input_transforms"][0]
            pix = pix.transformed(QTransform().rotate(p["rotation_deg"]).scale(
                -1 if p["flip_h"] else 1, -1 if p["flip_v"] else 1))
        return pix

    def draw(self, *_):
        if not self.active:
            return
        self.drawing = True
        try:
            self.include.setText(f"Include saved holograms ({len(self.holo.holograms)})")
            self.holo_note.setText(" / ".join(f"{clock(e['angle_deg'])} {e['label']}" for e in self.entries())
                                   or "Only saved rows from Hologram > Add to disc are included, not the draft.")
            row = self.list.currentRow()
            c = self.ctx.canvas
            layers = [(self.pixmap(item), Placement(**item["placement"])) for item in self.pictures]
            c.show_collage(layers, row)
            c.show_content(row >= 0)
            self.ctx.tab.place_box.setVisible(row >= 0)
            for widget in (self.position, self.replace_btn, self.remove_btn):
                widget.setEnabled(row >= 0)
            if row >= 0:
                pix, p = layers[row]
                c.set_pixmap(pix, aspect=p.height_mm / p.width_mm)
                c.set_placement(p, emit=True)
            for e in self.entries():
                if e.get("box"):
                    c.add_overlay_path(footprint(e["box"], e["angle_deg"]), "#9be37a", 0.4, closed=True,
                                       dashed=not e.get("measured"))
                    _, _, y0, y1 = e["box"]
                    self.holo._label(e["label"], *to_disc(0, (y0+y1)/2, e["angle_deg"]), "#9be37a", 2)
        finally:
            self.drawing = False
        self.invalidate()

    def calibration_changed(self):
        if self.active:
            self.invalidate()

    def invalidate(self):
        if not self.checked():
            self.preview_key = None
            for view in (self.layout_view, self.ctx.sim_view, self.ctx.target_view):
                view.set_pixmap(None)
        self.changed.emit()

    def begin(self):
        if self.active:
            self.flush_pending()
            self.undo.begin()

    def end(self):
        if self.active and self.undo.end():
            self.save()

    def moved(self, p):
        row = self.list.currentRow()
        if self.active and not self.drawing and row >= 0:
            self.pictures[row]["placement"] = p.to_dict()
            self.list.item(row).setText(self.label(row))
            if self.undo.commit(("move", row)):
                self._save_timer.start()
            self.invalidate()

    def move_clock(self, index):
        angle = self.position.itemData(index)
        self.position.setCurrentIndex(0)
        if angle is not None and self.list.currentRow() >= 0:
            p = copy.copy(self.ctx.canvas.placement)
            p.x_mm, p.y_mm = to_disc(0, math.hypot(p.x_mm, p.y_mm) or 41, angle)
            self.ctx.canvas.set_placement(p, emit=True)
            self.flush_pending()

    def problems(self):
        if not self.pictures:
            return ["Choose Lenticular, Color or Classic, then press Add to Mixed disc."]
        g = self.ctx.picker.geometry()
        if g and (g.twist_deg_per_mm or (g.usable_sectors and g.usable_sectors < g.total_sectors)):
            return ["Mixed discs need a full DVD-R calibration without radial twist."]
        boxes, tone = [], None
        for i, item in enumerate(self.pictures, 1):
            if item["mode"] == "classic":
                if tone is not None and tone != item["parameters"]:
                    return [f"Picture {i}: use the same Classic tone settings for all photos."]
                tone = item["parameters"]
            if any(not Path(name).is_file() for name in item["inputs"]):
                return [f"Picture {i}: a source is missing. Replace or remove the picture."]
            p = Placement(**item["placement"])
            if g:
                near, far = p.radial_extent()
                if near >= g.outer_mm or far <= g.inner_mm:
                    return [f"Picture {i}: no part lies inside the writable ring."]
            corners = p.corners()
            for j, other in enumerate(boxes, 1):
                if overlap(corners, other):
                    return [f"Pictures {j} and {i} overlap. Move or resize one."]
            boxes.append(corners)
        return self.holo._disc_inputs() if self.entries() else []

    def warnings(self):
        return self.holo._disc_warnings(mixed=True) if self.entries() else []

    def state_key(self):
        g = self.ctx.picker.geometry()
        key = [(e["id"], e["args"], e["angle_deg"], e["label"]) for e in self.entries()]
        files = [name for p in self.pictures for name in p["inputs"]]
        for e in self.entries():
            args = e["args"]
            if "--target" in args:
                target = args[args.index("--target") + 1]
                if target != "cubes":
                    files.append(target)
        stamps = []
        for name in files:
            try:
                stamps.append(Path(name).stat().st_mtime_ns)
            except OSError:
                stamps.append(None)  # missing files block the job in problems()
        return json.dumps([self.pictures, key, self.holo.priority.isChecked(), g.to_dict() if g else None, stamps])

    def checked(self):
        return self.preview_key is not None and self.preview_key == self.state_key()

    def worker(self, folder, name, preview):
        script = paths.engine_script(*SCRIPT)
        req = self.holo.request(folder, name, preview, entries=self.entries(), pictures=self.pictures)
        return paths.worker_command(script, ["--request", req]), str(script.parent), paths.worker_environment(script)

    def prepare_compute(self):
        out = self.ctx.tab.job_dir()
        if any((out / (out.name + suffix)).exists() for suffix in (".iso", ".iso.json")):
            QMessageBox.warning(self, "Mixed disc", "Choose a new job name to keep the previous image intact.")
            return False
        if self.checked():
            return True
        self.preview(compute=True)
        return False

    def command(self, out_dir, name):
        return self.worker(out_dir, name, False)

    def preview(self, compute=False):
        problems = self.problems()
        if problems:
            QMessageBox.warning(self, "Mixed disc", "\n".join(problems))
            return
        key = self.state_key()
        self.preview_key = None
        try:
            folder = paths.user_dir() / "preview" / "mixed"
            folder.mkdir(parents=True, exist_ok=True)
            cmd = self.worker(folder, "mixed", True)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Mixed disc", str(exc))
            return

        def done(result):
            if key != self.state_key():
                QMessageBox.warning(self, "Mixed disc", "The design or input files changed. Preview again.")
                return
            if result["patches"]:
                self.holo.disc_preview = result
                self.holo._learn_disc(result["patches"])
                errors = self.holo._disc_problems()
                if errors:
                    QMessageBox.warning(self, "Mixed disc", "\n".join(errors))
                    return
            self.preview_key = self.state_key()
            self.draw()
            self.finished(result)
            if compute:
                self.ctx.tab.compute()

        self.ctx.run_worker(*cmd, on_result=done, title="Mixed disc preview")

    def finished(self, result):
        self.previews = result["previews"]
        self.show_images()
        self.ctx.show_tab(self.layout_view)
        return result.get("sidecar")

    def show_images(self):
        self.layout_view.set_path(self.previews["layout"])
        self.ctx.target_view.set_path(self.previews.get("target"))
        self.ctx.sim_view.set_path(self.previews.get("simulated"))
