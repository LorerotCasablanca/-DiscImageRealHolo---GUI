import os
import subprocess
import sys
from pathlib import Path


def test_application_window_inherits_icon():
    app_dir = Path(__file__).resolve().parents[1]
    script = """
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QWidget
from discholo import app
from discholo.ui import main_window

class TestWindow(QWidget):
    def __init__(self, probe_on_start):
        super().__init__()
        assert not self.windowIcon().isNull()
        QTimer.singleShot(0, QApplication.quit)

main_window.MainWindow = TestWindow
assert app.run(["test", "--no-probe"]) == 0
"""
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["PYTHONPATH"] = str(app_dir)
    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=30)
