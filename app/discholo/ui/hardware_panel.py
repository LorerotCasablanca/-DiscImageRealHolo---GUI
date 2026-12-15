"""The recorders and the disc in them, shared by both workspaces, and the panel that shows them."""
import time

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout)

from .. import hardware
from ..tasks import run_in_thread
from .widgets import StatusDot

PROBE_TIMEOUT_S = 45.0


class HardwareModel(QObject):
    """The last drive report and the selected recorder. Only one probe runs at a time: a drive that hangs blocks
    IMAPI2, and starting more probes would only pile up stuck processes."""
    changed = Signal()
    busy_changed = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.report = None
        self.recorder_id = None
        self.busy = False
        self.probed_at = None

    def refresh(self):
        if self.busy:
            return False
        self.busy = True
        self.busy_changed.emit(True)
        run_in_thread(hardware.probe, PROBE_TIMEOUT_S, on_done=self._got, on_error=self._failed)
        return True

    def _got(self, report):
        self.busy = False
        self.report = report
        self.probed_at = time.time()
        ids = [r.id for r in report.recorders]
        if self.recorder_id not in ids:
            # prefer a recorder with a disc in it
            with_disc = [r.id for r in report.recorders if r.medium and r.medium.present]
            self.recorder_id = (with_disc or ids or [None])[0]
        self.busy_changed.emit(False)
        self.changed.emit()

    def _failed(self, message, _tb):
        self._got(hardware.DriveReport(failed=f"The drive probe failed: {message}"))

    def select(self, recorder_id):
        if recorder_id != self.recorder_id:
            self.recorder_id = recorder_id
            self.changed.emit()

    def recorder(self):
        return self.report.recorder(self.recorder_id) if self.report and self.recorder_id else None

    def machine_state(self):
        return hardware.assess_report(self.report) if self.report else None

    def disc(self):
        """(mid, kind, recorder name) of the disc in the selected recorder, or Nones."""
        rec = self.recorder()
        m = rec.medium if rec else None
        if not m or not m.present:
            return None, None, rec.name if rec else None
        return m.mid, m.kind, rec.name


class DrivePanel(QGroupBox):
    """Recorder choice, refresh, and what the disc in it is."""

    def __init__(self, model, media_hint=None, title="Drive and disc", parent=None):
        super().__init__(title, parent)
        self.model = model
        self.media_hint = media_hint        # callable -> media the current work needs (dvd-r / cd-r) or None
        self.combo = QComboBox()
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(24)
        self.combo.currentIndexChanged.connect(self._picked)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setToolTip("Ask Windows (IMAPI2) for the recorders and the disc in them. Nothing is written. "
                                    f"A drive that does not answer within {PROBE_TIMEOUT_S:.0f} s is reported as a "
                                    "communication error.")
        self.refresh_btn.clicked.connect(self.model.refresh)
        self.status = StatusDot("Drives not inspected yet.")
        self.info = QLabel()
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.info.setWordWrap(True)
        top = QHBoxLayout()
        top.addWidget(self.combo, 1)
        top.addWidget(self.refresh_btn)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.status)
        form = QFormLayout()
        form.addRow(self.info)
        lay.addLayout(form)
        model.changed.connect(self.update_view)
        model.busy_changed.connect(self._busy)
        self.update_view()

    def _busy(self, busy):
        self.refresh_btn.setEnabled(not busy)
        if busy:
            self.status.set("busy", "Inspecting the drives (this can take a few seconds while a disc spins up)...")

    def _picked(self, i):
        rid = self.combo.itemData(i)
        if rid:
            self.model.select(rid)

    def update_view(self):
        m = self.model
        self.combo.blockSignals(True)
        self.combo.clear()
        if m.report:
            for r in m.report.recorders:
                self.combo.addItem(r.display, r.id)
            i = self.combo.findData(m.recorder_id)
            if i >= 0:
                self.combo.setCurrentIndex(i)
        self.combo.setEnabled(self.combo.count() > 1)
        self.combo.blockSignals(False)
        if m.busy:
            return
        if not m.report:
            self.status.set("pending", "Drives not inspected yet. Press Refresh.")
            self.info.setText("")
            return
        machine = m.machine_state()
        if machine.level == "block":
            self.status.set("block", machine.message, machine.detail)
            self.info.setText(machine.detail)
            return
        rec = m.recorder()
        media = self.media_hint() if self.media_hint else None
        state = hardware.assess_medium(rec, media)
        self.status.set(state.level, state.message, state.detail)
        self.info.setText(self._describe(rec))

    def _describe(self, rec):
        if rec is None or rec.medium is None or not rec.medium.present:
            return ""
        med = rec.medium
        rows = [("Disc", med.label), ("Blank", {True: "yes", False: "no", None: "unknown"}[med.blank])]
        if med.free_sectors is not None:
            rows.append(("Free sectors", f"{med.free_sectors:,}"))
        rows.append(("Disc code (MID)", med.mid or f"not readable{' - ' + med.mid_detail if med.mid_detail else ''}"))
        speeds = med.speeds_for()
        if speeds:
            rows.append(("Write speeds", ", ".join(f"{s.times(med.kind):.1f}x" for s in speeds)))
        return "<table>" + "".join(f"<tr><td style='padding-right:10px'><b>{k}</b></td><td>{v}</td></tr>"
                                   for k, v in rows) + "</table>"
