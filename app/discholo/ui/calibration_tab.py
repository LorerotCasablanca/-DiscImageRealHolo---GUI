"""Calibrations: the spiral geometries images are computed with, which discs and burners they belong to."""
import dataclasses
import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .. import calibration as cal

SOURCE_NAMES = {"user": "Yours", "bundled": "Bundled", "disc-probe": "Measured (disc-probe)"}


class CalibrationStore:
    """The calibrations currently known, reloaded whenever the user table changes."""

    def __init__(self):
        self.entries = []
        self.listeners = []
        self.reload()

    def reload(self):
        self.entries = cal.load_all()
        for fn in list(self.listeners):
            fn()

    def get(self, cal_id):
        return next((c for c in self.entries if c.id == cal_id), None)


class CalibrationTab(QWidget):
    def __init__(self, store, parent=None):
        super().__init__(parent)
        self.store = store
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Calibration", "Source", "Disc", "Media", "Disc codes (MID)",
                                              "Proven with", "Preferred"])
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._selected)
        self.table.doubleClicked.connect(lambda _: self.edit())
        self.details = QLabel()
        self.details.setWordWrap(True)
        self.details.setAlignment(Qt.AlignTop)
        self.details.setTextInteractionFlags(Qt.TextSelectableByMouse)

        b_import = QPushButton("Import...")
        b_import.setToolTip("Import calibrations from DiscImageStudio (disc-presets.json or a .discproj project) or a "
                            "disc-probe measurement (.json).")
        b_import.clicked.connect(self.import_files)
        b_dis = QPushButton("Import from DiscImageStudio")
        b_dis.setToolTip("Import the user presets DiscImageStudio keeps in "
                         "%LOCALAPPDATA%\\DiscImageStudio\\disc-presets.json.")
        b_dis.clicked.connect(self.import_dis)
        b_dis.setEnabled(bool(cal.dis_user_presets_path() and cal.dis_user_presets_path().is_file()))
        self.b_new = QPushButton("New...")
        self.b_new.clicked.connect(lambda: self.edit(new=True))
        self.b_edit = QPushButton("Edit...")
        self.b_edit.clicked.connect(self.edit)
        self.b_copy = QPushButton("Duplicate...")
        self.b_copy.setToolTip("Make your own editable copy (for example to add a disc code or a burner).")
        self.b_copy.clicked.connect(self.duplicate)
        self.b_delete = QPushButton("Delete")
        self.b_delete.clicked.connect(self.delete)
        self.b_export = QPushButton("Export preset...")
        self.b_export.setToolTip("Save the geometry as a DiscImageStudio preset (.json).")
        self.b_export.clicked.connect(self.export)

        bar = QHBoxLayout()
        for b in (b_import, b_dis, self.b_new, self.b_edit, self.b_copy, self.b_delete, self.b_export):
            bar.addWidget(b)
        bar.addStretch(1)
        note = QLabel("A calibration is a spiral geometry plus the disc codes (MIDs) and burners it belongs to. "
                      "When a disc is detected, the calibration is chosen from its code; neither the code nor the "
                      "burner proves that the disc comes from the same pack, so check the pack yourself. "
                      f"Your calibrations are saved in {cal.user_table_path()}.")
        note.setWordWrap(True)
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.table)
        box = QGroupBox("Details")
        QVBoxLayout(box).addWidget(self.details)
        split.addWidget(box)
        split.setStretchFactor(0, 3)
        lay = QVBoxLayout(self)
        lay.addWidget(note)
        lay.addLayout(bar)
        lay.addWidget(split, 1)
        store.listeners.append(self.refresh)
        self.refresh()

    def refresh(self):
        keep = self.current().id if self.current() else None
        self.table.setRowCount(0)
        for c in self.store.entries:
            r = self.table.rowCount()
            self.table.insertRow(r)
            who = ", ".join(c.recorders) or (c.measured_with and f"measured with {c.measured_with}") or ""
            vals = [c.id, SOURCE_NAMES.get(c.source, c.source) if not cal.is_user(c) else "Yours", c.disc,
                    c.media.upper(), ", ".join(c.mids), who, "yes" if c.preferred else ""]
            for k, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setData(Qt.UserRole, c.id)
                self.table.setItem(r, k, item)
            if keep == c.id:
                self.table.selectRow(r)
        self._selected()

    def current(self):
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return None
        return self.store.get(self.table.item(rows[0].row(), 0).data(Qt.UserRole))

    def _selected(self):
        c = self.current()
        mine = c is not None and cal.is_user(c)
        self.b_edit.setEnabled(mine)
        self.b_delete.setEnabled(mine)
        self.b_copy.setEnabled(c is not None and c.geometry is not None)
        self.b_export.setEnabled(c is not None and c.geometry is not None)
        self.details.setText(describe(c) if c else "Select a calibration.")

    def import_files(self):
        start = str(cal.dis_user_presets_path().parent) if cal.dis_user_presets_path() else ""
        names, _ = QFileDialog.getOpenFileNames(self, "Import calibrations", start,
                                                "Calibrations (*.json *.discproj);;All files (*)")
        drafts = []
        for n in names:
            try:
                drafts += cal.import_file(n)
            except ValueError as e:
                QMessageBox.warning(self, "Import", str(e))
        self._add(drafts)

    def import_dis(self):
        try:
            self._add(cal.import_file(cal.dis_user_presets_path()))
        except ValueError as e:
            QMessageBox.warning(self, "Import", str(e))

    def _add(self, drafts):
        if not drafts:
            return
        existing = {c.id for c in cal.load_user()}
        added = 0
        for d in drafts:
            if d.geometry is not None:
                problems = d.geometry.problems(d.media)
                if problems:
                    ok = QMessageBox.question(self, "Import", f"{d.id}: " + " ".join(problems) + "\n\nImport anyway?")
                    if ok != QMessageBox.Yes:
                        continue
            if d.id in existing:
                ok = QMessageBox.question(self, "Import", f"You already have a calibration named {d.id}. Replace it?")
                if ok != QMessageBox.Yes:
                    continue
            if d.source != "disc-probe":
                d.source = "user"
            dlg = CalibrationDialog(d, self, title=f"Import {d.id}")
            if dlg.exec() != QDialog.Accepted:
                continue
            cal.upsert_user(dlg.result_calibration())
            added += 1
        if added:
            self.store.reload()

    def edit(self, new=False):
        c = None if new else self.current()
        if not new and (c is None or not cal.is_user(c)):
            return
        dlg = CalibrationDialog(c, self, title="New calibration" if new else f"Edit {c.id}")
        if dlg.exec() == QDialog.Accepted:
            out = dlg.result_calibration()
            if c is not None and out.id != c.id:
                cal.delete_user(c.id)
            cal.upsert_user(out)
            self.store.reload()

    def duplicate(self):
        c = self.current()
        if c is None:
            return
        copy = dataclasses.replace(c, mids=list(c.mids), recorders=list(c.recorders),
                                   measurement=dict(c.measurement))
        copy.source = c.source if c.source == "disc-probe" else "user"
        if cal.is_user(c):
            copy.id = c.id + "-copy"     # a copy of a bundled entry keeps its id and replaces it
        dlg = CalibrationDialog(copy, self, title=f"Your copy of {c.id}")
        if dlg.exec() == QDialog.Accepted:
            cal.upsert_user(dlg.result_calibration())
            self.store.reload()

    def delete(self):
        c = self.current()
        if c is None or not cal.is_user(c):
            return
        if QMessageBox.question(self, "Delete", f"Delete your calibration {c.id}?") == QMessageBox.Yes:
            cal.delete_user(c.id)
            self.store.reload()

    def export(self):
        c = self.current()
        if c is None or c.geometry is None:
            return
        name, _ = QFileDialog.getSaveFileName(self, "Export preset", f"{c.id}.json", "DiscImageStudio preset (*.json)")
        if name:
            Path(name).write_text(json.dumps(c.geometry.to_dis(c.disc), indent=2), encoding="utf-8")


def describe(c):
    rows = [("Calibration", c.id), ("Source", SOURCE_NAMES.get(c.source, c.source) + (f" - {c.origin}" if c.origin else "")),
            ("Disc", c.disc or "-"), ("Media", c.media.upper()), ("Disc codes (MID)", ", ".join(c.mids) or "none"),
            ("Proven with burners", ", ".join(c.recorders) or "none recorded")]
    if c.measurement:
        m = c.measurement
        rows.append(("Measurement", ", ".join(f"{k}: {v}" for k, v in m.items())))
    g = c.geometry
    if g:
        rows += [("Radii", f"{g.inner_mm:.5f} - {g.outer_mm:.5f} mm"), ("Sectors", f"{g.total_sectors:,}"),
                 ("Channel bit", f"{g.channel_bit_nm} nm"),
                 ("Pitch correction", f"linear {g.pitch_linear:g}, quadratic {g.pitch_quadratic:g}, "
                                      f"cubic {g.pitch_cubic:g}")]
        probs = g.problems(c.media)
        if probs:
            rows.append(("Problems", " ".join(probs)))
    else:
        rows.append(("Geometry", "not available in this installation"))
    if c.note:
        rows.append(("Note", c.note))
    return "<table>" + "".join(f"<tr><td valign='top' style='padding-right:10px'><b>{k}</b></td><td>{v}</td></tr>"
                               for k, v in rows) + "</table>"


class CalibrationDialog(QDialog):
    """Edit one of the user's calibrations."""

    def __init__(self, c=None, parent=None, title="Calibration"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.original = c
        g = c.geometry if c and c.geometry else cal.Geometry("", 24.0, 58.0, 2298496)
        self.id = QLineEdit(c.id if c else "")
        self.disc = QLineEdit(c.disc if c else "")
        self.media = QComboBox()
        self.media.addItems(["dvd-r", "cd-r"])
        self.media.setCurrentText(c.media if c else "dvd-r")
        self.mids = QLineEdit(", ".join(c.mids) if c else "")
        self.mids.setToolTip("The manufacturer codes (MIDs) of the discs this calibration was made for, as the "
                             "drive reports them, for example 'MCC 03RG20'. Separate several with commas.")
        self.recorders = QLineEdit(", ".join(c.recorders) if c else "")
        self.recorders.setToolTip("Burners this calibration was proven with, as 'VENDOR PRODUCT' (for example "
                                  "'HL-DT-ST DVDRAM GT50N'). Separate several with commas.")
        self.preferred = QCheckBox("Preferred for these disc codes")
        self.preferred.setChecked(bool(c and c.preferred))
        self.note = QLineEdit(c.note if c else "")

        def dspin(v, lo, hi, dec, step):
            s = QDoubleSpinBox()
            s.setDecimals(dec)
            s.setRange(lo, hi)
            s.setSingleStep(step)
            s.setValue(v)
            return s
        self.inner = dspin(g.inner_mm, 10, 40, 6, 0.01)
        self.outer = dspin(g.outer_mm, 30, 60, 6, 0.01)
        self.sectors = QSpinBox()
        self.sectors.setRange(1000, 5_000_000)
        self.sectors.setValue(g.total_sectors)
        self.cbit = dspin(g.channel_bit_nm, 100, 400, 4, 0.1)
        self.velocity = dspin(g.linear_velocity_mm_s or 1200, 1, 10000, 5, 1)
        self.usable = QSpinBox()
        self.usable.setRange(0, 5_000_000)
        self.usable.setSpecialValueText("Full capacity")
        self.usable.setValue(g.usable_sectors or 0)
        self.pl = dspin(g.pitch_linear, -1e6, 1e6, 10, 0.001)
        self.pq = dspin(g.pitch_quadratic, -1e6, 1e6, 10, 0.001)
        self.pc = dspin(g.pitch_cubic, -1e6, 1e6, 10, 0.001)
        self.problems = QLabel()
        self.problems.setWordWrap(True)
        self.problems.setObjectName("studioProblem")

        form = QFormLayout()
        form.addRow("Name (id)", self.id)
        form.addRow("Disc", self.disc)
        form.addRow("Media", self.media)
        form.addRow("Disc codes (MID)", self.mids)
        form.addRow("Proven with burners", self.recorders)
        form.addRow("", self.preferred)
        form.addRow("Note", self.note)
        geo = QGroupBox("Spiral geometry (DiscImageStudio preset numbers)")
        gf = QFormLayout(geo)
        gf.addRow("Inner radius (mm)", self.inner)
        gf.addRow("Outer radius (mm)", self.outer)
        gf.addRow("Total sectors", self.sectors)
        gf.addRow("Channel bit length (nm)", self.cbit)
        gf.addRow("CD linear velocity (mm/s)", self.velocity)
        gf.addRow("Usable sectors", self.usable)
        def media_rows():
            cd = self.media.currentText() == "cd-r"
            gf.setRowVisible(self.velocity, cd)
            gf.setRowVisible(self.cbit, not cd)
        self.media.currentIndexChanged.connect(media_rows)
        media_rows()
        gf.addRow("Pitch linear", self.pl)
        gf.addRow("Pitch quadratic", self.pq)
        gf.addRow("Pitch cubic", self.pc)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(geo)
        lay.addWidget(self.problems)
        lay.addWidget(self.buttons)
        for w in (self.inner, self.outer, self.cbit, self.velocity, self.usable):
            w.valueChanged.connect(self._check)
        self.sectors.valueChanged.connect(self._check)
        self.media.currentTextChanged.connect(self._check)
        self.id.textChanged.connect(self._check)
        self._check()

    def geometry(self):
        return cal.Geometry(self.id.text().strip(), self.inner.value(), self.outer.value(), self.sectors.value(),
                            self.cbit.value(), self.pl.value(), self.pq.value(), self.pc.value(),
                            twist_deg_per_mm=self.original.geometry.twist_deg_per_mm
                            if self.original and self.original.geometry else 0,
                            linear_velocity_mm_s=self.velocity.value() if self.media.currentText() == "cd-r" else None,
                            usable_sectors=self.usable.value() or None)

    def _check(self):
        probs = self.geometry().problems(self.media.currentText())
        cid = self.id.text().strip()
        if not cid:
            probs.insert(0, "Give the calibration a name.")
        elif not all(ch.isalnum() or ch in "-_." for ch in cid):
            probs.insert(0, "The name may contain letters, digits, '-', '_' and '.' only.")
        self.problems.setText(" ".join(probs))
        self.buttons.button(QDialogButtonBox.Save).setEnabled(bool(cid) and not self.problems.text().startswith(
            ("Give", "The name")))

    def result_calibration(self):
        split = lambda s: [x.strip() for x in s.split(",") if x.strip()]
        o = self.original
        out = cal.Calibration(id=self.id.text().strip(), disc=self.disc.text().strip(), media=self.media.currentText(),
                              mids=split(self.mids.text()), recorders=split(self.recorders.text()),
                              preferred=self.preferred.isChecked(), note=self.note.text().strip(),
                              source=o.source if o and o.source == "disc-probe" else "user",
                              geometry=self.geometry(), measurement=dict(o.measurement) if o else {},
                              origin=o.origin if o else "")
        return out
