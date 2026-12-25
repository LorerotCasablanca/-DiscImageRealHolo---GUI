"""Running work without freezing the window: engine workers in their own processes, short Python calls in threads.

Worker processes follow docs/JOB_FORMAT.md section 4: `@progress <0..1> <text>`, `@result <json>`, `@error <text>`,
anything else is log text. Cancelling ends the whole process tree; "finish now" creates the worker's stop file.
"""
import json
import os
import re
import subprocess
import tempfile
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QRunnable, QThreadPool, QTimer, Signal

_PROGRESS = re.compile(r"^@progress\s+([-+0-9.eE]+)\s*(.*)$")
_LINE_BREAK = re.compile(rb"\r\n|\r|\n")


def kill_tree(pid):
    if not pid:
        return
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, creationflags=flags)


class WorkerTask(QObject):
    """One external process. Signals carry everything the UI needs; `status` is done / failed / cancelled."""
    progress = Signal(float, str)      # fraction in 0..1, or -1 when unknown
    log = Signal(str)
    result = Signal(dict)
    finished = Signal(str, str)        # status, message

    def __init__(self, command, cwd=None, env=None, line_hook=None, stop_file=False, split_cr=False, parent=None):
        """stop_file: the worker supports "finish now"; `--stop-file <path>` is appended to its command.
        split_cr: a lone carriage return also ends a line, for tools that redraw their progress bar in place."""
        super().__init__(parent)
        self.split_cr = split_cr
        self.command = [str(c) for c in command]
        self.cwd = str(cwd) if cwd else None
        self.env = env
        self.line_hook = line_hook       # line -> (fraction, text) or None, for engines with their own progress lines
        self.stop_path = None
        if stop_file:
            fd, name = tempfile.mkstemp(prefix="discholo-stop-", suffix=".flag")
            os.close(fd)
            os.unlink(name)
            self.stop_path = Path(name)
            self.command += ["--stop-file", str(self.stop_path)]
        self.error_text = ""
        self.result_data = None
        self.exit_code = None
        self._cancelled = False
        self._tail = []
        self._buf = {"out": b"", "err": b""}
        self.proc = QProcess(self)
        self.proc.setProgram(self.command[0])
        self.proc.setArguments(self.command[1:])
        if self.cwd:
            self.proc.setWorkingDirectory(self.cwd)
        if env is not None:
            qenv = QProcessEnvironment()
            for k, v in env.items():
                qenv.insert(k, str(v))
            self.proc.setProcessEnvironment(qenv)
        # The lambdas keep a running task alive even when its caller drops it; _release frees it when it ends.
        self.proc.readyReadStandardOutput.connect(lambda: self._read("out"))
        self.proc.readyReadStandardError.connect(lambda: self._read("err"))
        self.proc.finished.connect(self._done)
        self.proc.errorOccurred.connect(self._error)
        # Every outcome emits finished once. Qt deletes the task and its process after the handlers return.
        self.finished.connect(self._release)

    @property
    def running(self):
        return self.proc.state() != QProcess.NotRunning

    def start(self):
        self.log.emit("> " + subprocess.list2cmdline(self.command))
        self.proc.start()

    def cancel(self):
        if self.running:
            self._cancelled = True
            kill_tree(self.proc.processId())

    def finish_now(self):
        """Ask the worker to stop iterating and write the best result so far."""
        if self.stop_path is not None and self.running:
            self.stop_path.write_text("stop", encoding="utf-8")
            self.log.emit("Finish requested: the worker completes the current step, then writes and checks the result.")

    # -- internals
    def _release(self, *_):
        # Deleting the task drops its handlers. If one of them held the last reference to the parent, the parent
        # is deleted too and must not delete the task a second time.
        self.setParent(None)
        self.deleteLater()

    def _read(self, which):
        data = self.proc.readAllStandardOutput() if which == "out" else self.proc.readAllStandardError()
        buf = self._buf[which] + bytes(data)
        *lines, rest = _LINE_BREAK.split(buf) if self.split_cr else buf.split(b"\n")
        self._buf[which] = rest
        for raw in lines:
            self._line(raw.decode("utf-8", "replace").rstrip("\r"), which)

    def _line(self, line, which):
        if which == "out" and line.startswith("@"):
            m = _PROGRESS.match(line)
            if m:
                try:
                    v = float(m.group(1))
                    self.progress.emit(-1.0 if v < 0 else min(1.0, v), m.group(2).strip())
                except ValueError:
                    pass
                return
            if line.startswith("@result "):
                try:
                    self.result_data = json.loads(line[8:])
                    self.result.emit(self.result_data)
                except ValueError as e:
                    self.log.emit(f"(unreadable result: {e})")
                return
            if line.startswith("@error "):
                self.error_text = line[7:].strip()
                self.log.emit("ERROR: " + self.error_text)
                return
        if not line.strip():
            return
        self._tail = (self._tail + [line])[-12:]
        self.log.emit(line)
        if self.line_hook:
            try:
                hooked = self.line_hook(line)
            except Exception:
                hooked = None
            if hooked:
                self.progress.emit(*hooked)

    def _flush(self):
        for which in ("out", "err"):
            if self._buf[which]:
                rest, self._buf[which] = self._buf[which], b""
                self._line(rest.decode("utf-8", "replace").rstrip("\r"), which)

    def _error(self, err):
        if err == QProcess.FailedToStart:
            self.error_text = f"Could not start {self.command[0]}: {self.proc.errorString()}"
            self._cleanup()
            self.finished.emit("failed", self.error_text)

    def _done(self, code, _status):
        self._read("out")
        self._read("err")
        self._flush()
        self.exit_code = code
        self._cleanup()
        if self._cancelled:
            self.finished.emit("cancelled", "Cancelled.")
        elif code == 0 and not self.error_text:
            self.finished.emit("done", "")
        else:
            msg = self.error_text or ("\n".join(self._tail[-4:]) or f"The process ended with code {code}.")
            self.finished.emit("failed", msg)

    def _cleanup(self):
        if self.stop_path is not None:
            try:
                self.stop_path.unlink()
            except OSError:
                pass


class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str, str)
    progress = Signal(float, str)


class _Call(QRunnable):
    def __init__(self, fn, args, kwargs, signals):
        super().__init__()
        self.fn, self.args, self.kwargs, self.signals = fn, args, kwargs, signals
        self.setAutoDelete(True)

    def run(self):
        try:
            value = self.fn(*self.args, **self.kwargs)
        except Exception as e:
            self.signals.failed.emit(str(e) or e.__class__.__name__, traceback.format_exc())
            return
        self.signals.done.emit(value)


_alive = set()


def run_in_thread(fn, *args, on_done=None, on_error=None, with_progress=None, **kwargs):
    """Call fn(*args, **kwargs) in the thread pool. on_done(value) / on_error(message, traceback) run in the GUI
    thread. with_progress(fraction, text) also runs in the GUI thread; fn then gets a `progress` keyword argument."""
    sig = _Signals()
    _alive.add(sig)

    def release(*_):
        sig.deleteLater()
        QTimer.singleShot(0, lambda: _alive.discard(sig))

    if on_done:
        sig.done.connect(on_done)
    if on_error:
        sig.failed.connect(on_error)
    if with_progress:
        sig.progress.connect(with_progress)
        kwargs["progress"] = sig.progress.emit
    sig.done.connect(release)
    sig.failed.connect(release)
    QThreadPool.globalInstance().start(_Call(fn, args, kwargs, sig))
    return sig
