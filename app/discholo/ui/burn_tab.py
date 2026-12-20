"""Burning/Printing: load a computed job, verify it against the drive and the disc, and write it."""
import getpass
import subprocess
import tempfile
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QSplitter,
                               QTabWidget, QVBoxLayout, QWidget)

from .. import burner, hardware, jobs, paths
from ..eta import Eta
from ..tasks import WorkerTask, run_in_thread
from .hardware_panel import DrivePanel
from .steps import StepBar, draw_attention, step_states
from .widgets import Checklist, DropArea, ImageView, LogView, StatusDot

CONFIRM_WORD = "BURN"
HARDWARE_CHECKS = ("Recorder", "Disc", "Disc capacity", "Disc code", "Calibration", "Write speed")


def _rebuild_preview(sidecar):
    script = paths.engine_script("scripts", "mixed_preview.py")
    with tempfile.TemporaryDirectory(prefix="discholo-preview-") as directory:
        output = Path(directory) / "preview.png"
        proc = subprocess.run(paths.worker_command(script, [sidecar, output]), env=paths.worker_environment(script),
                              capture_output=True, stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace",
                              timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if proc.returncode:
            error = proc.stderr.strip().splitlines()
            raise RuntimeError(error[-1] if error else f"The preview worker ended with code {proc.returncode}.")
        return output.read_bytes()


class CombinedPreview(QWidget):
    """Portable on new jobs; reconstruct the diagram on demand for older jobs with sources."""

    def __init__(self, job, log):
        super().__init__()
        self.job = job
        self.log = log
        self.view = ImageView()
        self.note = QLabel("Grayscale photos and the hologram (red). The outline marks the reserved patch. "
                           "This is a layout preview, not an optical simulation.")
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)
        layout = QVBoxLayout(self)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.note)
        saved = job.previews.get("preview")
        pixmap = QPixmap(str(saved)) if saved else QPixmap()
        self.pending = pixmap.isNull()
        if self.pending:
            self.view.setText("Waiting to build the combined preview...")
        else:
            self.view.set_pixmap(pixmap)

    def showEvent(self, event):
        super().showEvent(event)
        if self.pending:
            self.pending = False
            self.view.setText("Building the combined preview from the original photos...")
            run_in_thread(_rebuild_preview, self.job.sidecar, on_done=self._ready, on_error=self._failed)

    @Slot(object)
    def _ready(self, data):
        pixmap = QPixmap()
        if not pixmap.loadFromData(data):
            self._failed("The generated preview image could not be read.")
            return
        self.view.set_pixmap(pixmap)
        self.note.setText(self.note.text() + " Rebuilt from the current source files; edits made after export "
                                             "are not part of the ISO.")

    @Slot(str, str)
    def _failed(self, message, _traceback=None):
        self.view.setText("Combined preview unavailable.")
        self.note.setText(f"{message} This does not affect the ISO or burning.")
        self.log.append(f"Could not build combined preview for {self.job.title}: {message}")


class BurnTab(DropArea):
    burning_changed = Signal(bool)

    STEP_TITLES = ("Job", "Drive and disc", "Verify", "Preflight", "Burn")
    STEP_TIPS = ("Open a computed job: its .iso and .iso.json.",
                 "A recorder with a blank disc of the right kind (and code) in it.",
                 "Check that the image is the one that was computed (SHA-256).",
                 "A dry run of the burner: nothing is written.",
                 "Write the disc. Asks you to type BURN first.")

    def __init__(self, hw_model, store, parent=None):
        super().__init__((".iso", ".iso.json"), parent)
        self.hw = hw_model
        self.store = store
        self.job = None
        self.hashed = None
        self.hash_job = None
        self.hash_cancel = False
        self.hashing = False
        self.preflight_ok_for = None    # (iso, recorder id, speed) a passed preflight was made for
        self.task = None
        self.burning = False
        self.log_dir = None
        self.dropped.connect(lambda ps: self.open_job(ps[0]))

        # left: the job
        open_btn = self.open_btn = QPushButton("Open job...")
        open_btn.setToolTip("Open a computed disc image (.iso) together with its description (.iso.json).")
        open_btn.clicked.connect(self.choose_job)
        self.job_status = StatusDot("No job loaded. Open a computed job or drop its .iso / .iso.json here.")
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.summary.setAlignment(Qt.AlignTop)
        self.previews = QTabWidget()
        job_box = self.job_box = QGroupBox("1 \u00b7 Job")
        jl = QVBoxLayout(job_box)
        row = QHBoxLayout()
        row.addWidget(open_btn)
        row.addStretch(1)
        jl.addLayout(row)
        jl.addWidget(self.job_status)
        jl.addWidget(self.summary)
        jl.addWidget(self.previews, 1)

        # right: drive, checks, actions
        self.drive = DrivePanel(hw_model, media_hint=lambda: self.job.media if self.job else None,
                                title="2 \u00b7 Drive and disc")
        self.speed = QComboBox()
        self.speed.setToolTip("Write speeds the drive offers for this disc. Slower writing usually gives more even "
                              "marks; the calibrations bundled with this application were proven at 4x.")
        self.speed.currentIndexChanged.connect(lambda _: self.update_checks())
        self.checks = Checklist()
        self.verify_btn = QPushButton("Verify image")
        self.verify_btn.setToolTip("Compute the SHA-256 checksum of the image and compare it with the one recorded "
                                   "when it was computed.")
        self.verify_btn.clicked.connect(self.verify)
        self.preflight_btn = QPushButton("Preflight")
        self.preflight_btn.setToolTip("Run the burn backend without writing: it inspects the recorder and the disc, "
                                      "checks the speed and hashes the image again. Required before burning.")
        self.preflight_btn.clicked.connect(lambda: self.run_backend(burn=False))
        self.burn_btn = QPushButton("Burn...")
        self.burn_btn.setToolTip("Write the image to the disc. Asks for confirmation first.")
        self.burn_btn.setObjectName("burn")
        self.burn_btn.clicked.connect(self.confirm_burn)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.cancel)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(True)
        self.progress.setFormat("")
        self.eta = Eta()
        self._bar_text = ""
        self.eta_timer = QTimer(self)
        self.eta_timer.timeout.connect(self._show_bar_text)
        self.stage = QLabel()
        self.outcome = StatusDot("")
        self.outcome.setVisible(False)
        self.log = LogView()

        act = self.act_box = QGroupBox("3\u20135 \u00b7 Verify, preflight and burn")
        al = QVBoxLayout(act)
        form = QFormLayout()
        form.addRow("Write speed", self.speed)
        al.addLayout(form)
        al.addWidget(self.checks, 1)
        btns = QHBoxLayout()
        btns.addWidget(self.verify_btn)
        btns.addWidget(self.preflight_btn)
        btns.addStretch(1)
        btns.addWidget(self.burn_btn)
        btns.addWidget(self.cancel_btn)
        al.addLayout(btns)
        al.addWidget(self.progress)
        al.addWidget(self.stage)
        al.addWidget(self.outcome)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.drive)
        rl.addWidget(act, 1)

        top = QSplitter(Qt.Horizontal)
        top.addWidget(job_box)
        top.addWidget(right)
        top.setStretchFactor(0, 3)
        top.setStretchFactor(1, 2)
        main = QSplitter(Qt.Vertical)
        main.addWidget(top)
        main.addWidget(self.log)
        main.setStretchFactor(0, 4)
        main.setStretchFactor(1, 1)
        self.burned_iso = None          # the image written last, while the job stays open
        self.steps = StepBar(self.STEP_TITLES, self.STEP_TIPS)
        self.steps.step_clicked.connect(self.go_to_step)
        lay = QVBoxLayout(self)
        lay.addWidget(self.steps)
        lay.addWidget(main)

        hw_model.changed.connect(self._hardware_changed)
        hw_model.busy_changed.connect(lambda _: self.update_buttons())
        store.listeners.append(self.update_checks)
        self.update_checks()

    # ---- job ---------------------------------------------------------------------------------------------
    def choose_job(self):
        start = str(paths.default_jobs_dir()) if paths.default_jobs_dir().is_dir() else ""
        name, _ = QFileDialog.getOpenFileName(self, "Open job", start, "Computed jobs (*.iso *.iso.json)")
        if name:
            self.open_job(name)

    def open_job(self, path):
        if self.busy():
            QMessageBox.information(self, "Busy", "Wait until the current operation ends.")
            return
        self.cancel_hash()
        try:
            job = jobs.load(path)
        except jobs.JobError as e:
            self.job = None
            self.job_status.set("block", str(e))
            self.summary.setText("")
            self._clear_previews()
            self.update_checks()
            return
        self.job = job
        self.hashed = None
        self.preflight_ok_for = None
        self.outcome.setVisible(False)
        self.job_status.set("ok", f"{job.title} ({job.mode})")
        self.summary.setText(self._summary(job))
        self._clear_previews()
        mix = job.parameters.get("classic_mix")
        mixed = isinstance(mix, dict) and bool(mix.get("photos"))
        for key, p in job.previews.items():
            if key == "preview" and mixed:
                continue
            view = ImageView()
            view.set_path(p)
            self.previews.addTab(view, key.capitalize())
        if mixed:
            self.previews.addTab(CombinedPreview(job, self.log), "Preview")
        if not self.previews.count():
            self.previews.addTab(ImageView("This job has no preview images."), "Preview")
        self.log.append(f"Opened {job.sidecar}")
        self.update_checks()
        if job.sha256 and job.actual_bytes == job.expected_bytes:
            self.verify()

    def _clear_previews(self):
        while self.previews.count():
            page = self.previews.widget(self.previews.count() - 1)
            self.previews.removeTab(self.previews.count() - 1)
            page.deleteLater()

    def _summary(self, job):
        g = job.geometry
        rows = [("Mode", f"{job.mode.capitalize()}{' / ' + job.effect if job.effect else ''}"),
                ("Engine", job.engine + (" (description from the command-line engine)" if job.legacy else "")),
                ("Created", job.created), ("Disc", hardware.kind_label(job.media)),
                ("Disc codes (MID)", ", ".join(job.media_ids) or "not tied to a disc code"),
                ("Calibration", job.calibration or "?")]
        if g:
            rows.append(("Geometry", f"{g.get('inner_mm', 0):.3f}-{g.get('outer_mm', 0):.3f} mm, "
                                     f"{job.total_sectors:,} sectors"))
        rows.append(("Image", f"{job.iso.name}, {(job.actual_bytes or 0) / 1e9:.3f} GB"
                              + (f", {job.image_sectors:,} sectors from the centre"
                                 if job.image_sectors != job.total_sectors else "")))
        if job.description:
            rows.append(("Content", job.description))
        return "<table>" + "".join(f"<tr><td valign='top' style='padding-right:10px'><b>{k}</b></td><td>{v}</td></tr>"
                                   for k, v in rows) + "</table>"

    # ---- hashing -----------------------------------------------------------------------------------------
    def verify(self):
        if not self.job or self.hashing or self.busy():
            return
        self.hashing = True
        self.hash_cancel = False
        job = self.job
        self.stage.setText("Verifying the image checksum...")
        self._start_bar()
        self.update_buttons()

        def work(progress):
            last = [0.0]

            def tick(done, total):
                now = time.monotonic()
                if now - last[0] > 0.1 or done == total:
                    last[0] = now
                    progress(done / total, f"{done / 1e9:.2f} / {total / 1e9:.2f} GB")
            return jobs.sha256_file(job.iso, tick, lambda: self.hash_cancel)

        def done(value):
            self.hashing = False
            if self.job is job and value is not None:
                self.hashed = value
                self.log.append(f"SHA-256 {value}")
            self.stage.setText("" if value is not None else "Verification cancelled.")
            self._end_bar()
            self.update_checks()
            if self.job is not None and self.job is not job and self.hashed is None:
                self.verify()

        def failed(msg, _tb):
            self.hashing = False
            self._end_bar()
            self.stage.setText(f"The image could not be read: {msg}")
            self.update_checks()

        run_in_thread(work, on_done=done, on_error=failed, with_progress=self._progress)

    def cancel_hash(self):
        self.hash_cancel = True

    def _start_bar(self):
        self.eta.reset()
        self._bar_text = ""
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setFormat("")
        self.eta_timer.start(1000)

    def _end_bar(self, value=0, text=""):
        """Stop the time estimate; value 1000 with a text such as 'Completed' shows a full bar."""
        self.eta_timer.stop()
        self._bar_text = ""
        self.progress.setRange(0, 1000)
        self.progress.setValue(value)
        self.progress.setFormat(f"{text}  %p%" if text else "")

    def _progress(self, fraction, text):
        if fraction >= 0:
            self.progress.setRange(0, 1000)
            self.progress.setValue(int(round(fraction * 1000)))
            self.eta.update(fraction)
        else:
            self.progress.setRange(0, 0)
        self._bar_text = text
        self._show_bar_text()

    def _show_bar_text(self):
        left = self.eta.text() if self.eta_timer.isActive() else ""
        self.progress.setFormat("  ".join(p for p in (self._bar_text, "%p%", "\u00b7 " + left if left else "") if p))

    # ---- checks --------------------------------------------------------------------------------------------
    def _hardware_changed(self):
        self.preflight_ok_for = None if not self.burning else self.preflight_ok_for
        self._fill_speeds()
        self.update_checks()

    def _fill_speeds(self):
        rec = self.hw.recorder()
        keep = self.speed.currentData()
        self.speed.blockSignals(True)
        self.speed.clear()
        m = rec.medium if rec else None
        if m and m.present:
            for s in m.speeds_for():
                self.speed.addItem(s.label(m.kind), s.sectors_per_second)
            i = self.speed.findData(keep)
            if i < 0:
                # 4x when offered (what the bundled calibrations were proven at), else the slowest
                fours = [j for j in range(self.speed.count())
                         if abs(hardware.Speed(self.speed.itemData(j)).times(m.kind) - 4.0) < 0.1]
                i = fours[0] if fours else 0
            self.speed.setCurrentIndex(i)
        self.speed.blockSignals(False)

    def current_checks(self):
        if not self.job:
            return []
        out = jobs.check_job(self.job, self.hashed)
        cal = self.store.get(self.job.calibration)
        out += jobs.check_hardware(self.job, self.hw.report, self.hw.recorder(), self.speed.currentData(), cal)
        if self.job.media not in burner.BURN_MEDIA:
            out.append(jobs.Check("Burn backend", jobs.BLOCK, f"Writing {hardware.kind_label(self.job.media)} is not "
                                                              "available in this version."))
        if self.preflight_ok_for == self._preflight_key():
            out.append(jobs.Check("Preflight", jobs.OK, "Passed for this recorder, disc and speed."))
        else:
            out.append(jobs.Check("Preflight", "pending", "Run the preflight before burning."))
        return out

    def _preflight_key(self):
        rec = self.hw.recorder()
        return (str(self.job.iso) if self.job else None, rec.id if rec else None, self.speed.currentData(),
                self.hw.probed_at)

    def update_checks(self):
        self.checks.show_checks(self.current_checks())
        self.update_buttons()

    def busy(self):
        return self.task is not None and self.task.running

    def update_buttons(self):
        idle = not self.busy() and not self.hashing and not self.hw.busy
        checks = self.current_checks()
        before_preflight = [c for c in checks if c.name != "Preflight"]
        self.verify_btn.setEnabled(idle and self.job is not None and self.hashed is None)
        self.preflight_btn.setEnabled(idle and self.job is not None and jobs.verdict(before_preflight) != jobs.BLOCK)
        self.burn_btn.setEnabled(idle and self.job is not None and jobs.verdict(checks) != jobs.BLOCK)
        self.cancel_btn.setEnabled((self.hashing or self.busy()) and not self.burning)
        self.cancel_btn.setToolTip("A write cannot be cancelled: stopping it ruins the disc." if self.burning else
                                   "Stop the verification or the preflight. Nothing has been written.")
        self._refresh_steps(checks)

    # ---- the step bar --------------------------------------------------------------------------------------
    def flow(self, checks=None):
        """(done flags of the five steps, the sentence that says what to do next)."""
        job = self.job
        checks = self.current_checks() if checks is None else checks
        hw = [c for c in checks if c.name in HARDWARE_CHECKS]
        file_blocks = [c for c in checks if c.name not in HARDWARE_CHECKS and c.level == jobs.BLOCK]
        hw_block = next((c for c in hw if c.level == jobs.BLOCK), None)
        drive_ok = job is not None and self.hw.report is not None and bool(hw) and hw_block is None
        verified = any(c.name == "Image checksum" and c.level == jobs.OK for c in checks)
        preflight = job is not None and self.preflight_ok_for == self._preflight_key()
        burned = job is not None and self.burned_iso == str(job.iso)
        done = [job is not None, drive_ok, verified, preflight, burned]
        if self.burning:
            hint = "Writing the disc: do not interrupt it, remove the disc or let the computer sleep."
        elif self.busy():
            hint = "Preflight running: nothing is written."
        elif self.hashing:
            hint = "Verifying the image checksum..."
        elif self.hw.busy:
            hint = "Inspecting the drives..."
        elif job is None:
            hint = ("Next: press Open job... (or drop the .iso here). A computation that has just finished opens "
                    "from Computation with step 6 Burn.")
        elif file_blocks:
            hint = f"Problem with the job: {file_blocks[0].name}: {file_blocks[0].message}"
        elif burned and not drive_ok:
            done = [True] * len(done)       # the disc in the drive is the one just written
            hint = ("Done: the disc is written. Look at it under the intended light. For another copy, insert a new "
                    "blank disc and press F5.")
        elif self.hw.report is None:
            hint = ("Next: insert a blank disc and press F5 (Drive > Refresh drives), or Refresh under "
                    "2 \u00b7 Drive and disc.")
        elif hw_block is not None:
            hint = f"Next: {hw_block.name}: {hw_block.message}"
        elif not verified:
            hint = "Next: press Verify image."
        elif not preflight:
            hint = "Next: press Preflight. It checks the drive, the disc and the speed without writing."
        else:
            hint = f"Next: press Burn... and type {CONFIRM_WORD} to confirm. Writing cannot be stopped once started."
        return done, hint

    def _refresh_steps(self, checks=None):
        if hasattr(self, "steps"):
            done, hint = self.flow(checks)
            self.steps.set_states(step_states(done), hint)

    def go_to_step(self, index):
        """Outline where a step is done. Never starts any work."""
        target = [self.open_btn, self.drive, self.verify_btn, self.preflight_btn, self.burn_btn][index]
        if isinstance(target, QPushButton):
            target.setFocus()
        draw_attention(target)

    def cancel(self):
        if self.hashing:
            self.cancel_hash()
        elif self.task is not None and self.task.running and not self.burning:
            self.task.cancel()

    # ---- the backend --------------------------------------------------------------------------------------
    def confirm_burn(self):
        checks = self.current_checks()
        if jobs.verdict(checks) == jobs.BLOCK:
            return
        dlg = ConfirmBurnDialog(self.job, self.hw.recorder(), self.speed.currentText(),
                                [c for c in checks if c.level == jobs.WARN], self)
        if dlg.exec() == QDialog.Accepted:
            self.run_backend(burn=True)

    def run_backend(self, burn):
        job, rec = self.job, self.hw.recorder()
        if not job or not rec or self.busy():
            return
        self.log_dir = burner.new_log_dir(job.iso)
        auth = ""
        if burn:
            auth = (f"{getpass.getuser()} confirmed in DiscImageRealHolo on {time.strftime('%Y-%m-%d %H:%M:%S')} "
                    f"(typed '{CONFIRM_WORD}')")
        try:
            cmd = burner.command(job.iso, job.sha256, job.media, self.log_dir, rec.id, self.speed.currentData(),
                                 burn=burn, authorization=auth)
        except ValueError as e:
            QMessageBox.warning(self, "Cannot start", str(e))
            return
        self.burning = burn
        self.burning_changed.emit(burn)
        self.outcome.setVisible(False)
        self._start_bar()
        self.stage.setText("Writing: do not remove the disc, disconnect the drive or turn off the computer."
                           if burn else "Preflight: inspecting the drive and hashing the image (nothing is written)...")
        key = self._preflight_key()
        self.task = WorkerTask(cmd, cwd=paths.engine_dir(), line_hook=self._burn_line)
        self.task.log.connect(self.log.append)
        self.task.progress.connect(self._progress)
        self.task.finished.connect(lambda status, msg: self._backend_done(status, msg, burn, key))
        self.task.start()
        self.update_buttons()

    def _burn_line(self, line):
        row = burner.parse_row(line)
        if row is None:
            if line.startswith("hashing"):
                return (-1, "Hashing the image")
            return None
        self.stage.setText(row.stage if row.action is not None else row.message.split("\t")[0])
        fraction = row.burn_fraction
        if fraction is None:
            return None
        if row.action == 4:
            return (fraction, f"Writing: {row.written:,} / {row.total:,} sectors")
        if row.action is None:
            return (fraction, "Completed")
        return (fraction, row.stage)

    def _backend_done(self, status, message, burn, key):
        self.burning = False
        self.burning_changed.emit(False)
        self.task = None
        if status == "cancelled":
            self._end_bar()
            self.stage.setText("Preflight cancelled. Nothing was written.")
            self.update_checks()
            return
        out = burner.outcome(self.log_dir, 0 if status == "done" else 1, burn)
        if out.state in ("burned", "preflight-ok"):
            self._end_bar(1000, "Completed" if burn else "Preflight passed")
        else:
            self._end_bar(self.progress.value() if self.progress.maximum() else 0, "Stopped at")
        level = {"preflight-ok": "ok", "burned": "ok", "preflight-failed": "block", "failed": "block"}.get(out.state,
                                                                                                         "warn")
        self.outcome.set(level, out.message, str(self.log_dir))
        self.outcome.setVisible(True)
        self.stage.setText(f"Log folder: {self.log_dir}")
        self.log.append(f"{out.state}: {out.message}")
        if not burn and out.state == "preflight-ok":
            self.preflight_ok_for = key
        if burn and out.state == "burned" and self.job is not None:
            self.burned_iso = str(self.job.iso)
        if burn:
            self.preflight_ok_for = None
            # the disc is no longer blank: look again
            self.hw.refresh()
        self.update_checks()


class ConfirmBurnDialog(QDialog):
    def __init__(self, job, recorder, speed_text, warnings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Burn the disc")
        self.setModal(True)
        lay = QVBoxLayout(self)
        msg = (f"<p>Write <b>{job.title}</b> ({job.mode}) to the {hardware.kind_label(job.media)} in "
               f"<b>{recorder.display if recorder else '?'}</b> at <b>{speed_text}</b>.</p>"
               "<p>The disc is write-once: this cannot be undone. Writing a whole disc takes about 15-30 minutes. "
               "<b>Once writing starts it cannot be stopped</b>; interrupting it (closing the application, "
               "disconnecting the drive, sleep, power loss) ruins the disc.</p>"
               "<p>A successful write means the drive accepted the data. The visual result is not verified: look "
               "at the disc under the intended light.</p>")
        if warnings:
            msg += "<p><b>Warnings:</b></p><ul>" + "".join(f"<li>{w.name}: {w.message}</li>" for w in warnings) + "</ul>"
        text = QLabel(msg)
        text.setWordWrap(True)
        lay.addWidget(text)
        self.ack = QCheckBox("I understand that the disc cannot be reused and that interrupting the write ruins it.")
        lay.addWidget(self.ack)
        lay.addWidget(QLabel(f"Type <b>{CONFIRM_WORD}</b> to confirm:"))
        self.word = QLineEdit()
        lay.addWidget(self.word)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Burn")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        self.ack.toggled.connect(self._update)
        self.word.textChanged.connect(self._update)
        self.buttons.button(QDialogButtonBox.Cancel).setDefault(True)
        self._update()
        self.resize(560, self.sizeHint().height())

    def _update(self):
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(self.ack.isChecked() and
                                                            self.word.text().strip() == CONFIRM_WORD)
