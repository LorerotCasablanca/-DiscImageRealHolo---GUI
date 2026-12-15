"""The main window: the Computation and Burning/Printing workspaces, calibrations, and the drive status."""
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QTabWidget, QWidget)

from .. import APP_NAME, APP_VERSION, hardware, paths
from .assistant_docks import ChatDock, ImageDock
from .burn_tab import BurnTab
from .calibration_tab import CalibrationStore, CalibrationTab
from .hardware_panel import HardwareModel


class MainWindow(QMainWindow):
    def __init__(self, probe_on_start=True):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {APP_VERSION}")
        self.hw = HardwareModel(self)
        self.store = CalibrationStore()
        self.tabs = QTabWidget()
        self.tabs.setObjectName("workspaces")
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setObjectName("workspaceNav")
        self.tabs.tabBar().setExpanding(False)
        self.tabs.tabBar().setDrawBase(False)
        brand = QWidget()
        banner = QHBoxLayout(brand)
        banner.setContentsMargins(12, 0, 20, 0)
        logo = QLabel()
        logo.setPixmap(self.windowIcon().pixmap(26, 26))
        title = QLabel(APP_NAME)
        title.setObjectName("studioBrand")
        banner.addWidget(logo)
        banner.addWidget(title)
        self.tabs.setCornerWidget(brand, Qt.TopLeftCorner)
        # On Windows, inserting the first QOpenGLWidget after show() recreates the native top-level window.
        from PySide6.QtOpenGLWidgets import QOpenGLWidget
        self._gl_surface = QOpenGLWidget(self)
        self._gl_surface.hide()
        from .compute_tab import ComputeTab
        self.compute = ComputeTab(self.hw, self.store)
        self.burn = BurnTab(self.hw, self.store)
        self.calib = CalibrationTab(self.store)
        self.tabs.addTab(self.compute, "Computation")
        self.tabs.addTab(self.burn, "Burning/Printing")
        self.tabs.addTab(self.calib, "Calibrations")
        self.setCentralWidget(self.tabs)
        self.compute.job_ready.connect(self._job_ready)
        self._build_assistant_docks()

        self.drive_label = QLabel("Drives not inspected yet")
        self.statusBar().addPermanentWidget(self.drive_label)
        self.hw.changed.connect(self._drive_status)
        self.hw.busy_changed.connect(self._drive_status)

        m = self.menuBar().addMenu("&File")
        a = QAction("Open job for burning...", self)
        a.triggered.connect(lambda: (self.tabs.setCurrentWidget(self.burn), self.burn.choose_job()))
        m.addAction(a)
        a = QAction("Open jobs folder", self)
        a.triggered.connect(lambda: self._open_folder(paths.default_jobs_dir()))
        m.addAction(a)
        a = QAction("Open logs folder", self)
        a.triggered.connect(lambda: self._open_folder(paths.logs_dir()))
        m.addAction(a)
        m.addSeparator()
        a = QAction("Quit", self)
        a.triggered.connect(self.close)
        m.addAction(a)
        m = self.menuBar().addMenu("&Drive")
        a = QAction("Refresh drives", self)
        a.setShortcut("F5")
        a.triggered.connect(self.hw.refresh)
        m.addAction(a)
        m = self.menuBar().addMenu("&View")
        for dock, keys in ((self.chat_dock, "Ctrl+Shift+H"), (self.image_dock, "Ctrl+Shift+I")):
            a = dock.toggleViewAction()
            a.setShortcut(keys)
            m.addAction(a)
        m = self.menuBar().addMenu("&Help")
        for title, rel in (("User guide", "docs/USER_GUIDE.md"), ("Job file format", "docs/JOB_FORMAT.md"),
                           ("Third-party notices", "THIRD_PARTY_NOTICES.md")):
            a = QAction(title, self)
            a.triggered.connect(lambda _=False, r=rel: self._open_doc(r))
            m.addAction(a)
        a = QAction("About", self)
        a.triggered.connect(self._about)
        m.addAction(a)
        self.resize(1400, 900)
        if probe_on_start:
            QTimer.singleShot(300, self.hw.refresh)

    def _build_assistant_docks(self):
        """Two optional panels on the right, hidden until asked for. Dragging their edges resizes them."""
        self.chat_dock = ChatDock(self._chat_context, parent=self)
        self.image_dock = ImageDock(is_busy=self.compute.busy, add_to_compute=self._use_picture,
                                    ring=lambda: (self.compute.canvas.inner_mm, self.compute.canvas.outer_mm),
                                    parent=self)
        self.addDockWidget(Qt.RightDockWidgetArea, self.chat_dock)
        self.addDockWidget(Qt.RightDockWidgetArea, self.image_dock)
        self.splitDockWidget(self.chat_dock, self.image_dock, Qt.Vertical)
        self.chat_dock.hide()
        self.image_dock.hide()
        self._docks_balanced = False
        for dock in (self.chat_dock, self.image_dock):
            dock.visibilityChanged.connect(self._balance_docks)
        # The GPU is shared: a computation, or a picture being made, takes it over.
        self.compute.work_started.connect(self.chat_dock.release_gpu)
        self.compute.work_started.connect(self.image_dock.release_gpu)
        self.image_dock.started.connect(self.chat_dock.release_gpu)
        corner = QWidget(self.menuBar())     # PySide does not keep the corner widget alive by itself
        corner.setObjectName("aiCorner")
        bar = QHBoxLayout(corner)
        bar.setContentsMargins(8, 3, 10, 3)
        bar.setSpacing(6)
        self.ai_buttons = {}
        for dock, label, tip in ((self.chat_dock, "AI: Help chat", "Ask questions about the app (Ctrl+Shift+H)"),
                                 (self.image_dock, "AI: Image generator", "Make a picture from a description "
                                                                          "(Ctrl+Shift+I)")):
            button = QPushButton(label)
            button.setObjectName("aiToggle")
            button.setCheckable(True)
            button.setToolTip(tip)
            button.toggled.connect(dock.setVisible)
            dock.visibilityChanged.connect(lambda visible, b=button: (b.blockSignals(True), b.setChecked(visible),
                                                                      b.blockSignals(False)))
            bar.addWidget(button)
            self.ai_buttons[label] = button
        self.menuBar().setCornerWidget(corner, Qt.TopRightCorner)

    def _balance_docks(self, *_):
        """The first time both panels are open, give them equal heights; after that the user's sizes are kept."""
        if self._docks_balanced or not (self.chat_dock.isVisible() and self.image_dock.isVisible()):
            return
        self._docks_balanced = True

        def balance():
            total = self.chat_dock.height() + self.image_dock.height()
            self.resizeDocks([self.chat_dock, self.image_dock], [total * 40 // 100, total * 60 // 100], Qt.Vertical)

        QTimer.singleShot(0, balance)

    def _chat_context(self):
        tab = self.tabs.tabText(self.tabs.currentIndex())
        where = f'the "{tab}" tab'
        if self.tabs.currentWidget() is self.compute:
            mode = getattr(self.compute.panel(), "title", "")
            if mode:
                where += f', "{mode}" mode'
        return where

    def _use_picture(self, files, placements=None, bottom=False):
        self.tabs.setCurrentWidget(self.compute)
        return self.compute.add_pictures(files, placements, bottom)

    def _drive_status(self, *_):
        if self.hw.busy:
            self.drive_label.setText("Inspecting the drives...")
            return
        machine = self.hw.machine_state()
        if machine is None:
            self.drive_label.setText("Drives not inspected yet")
        elif machine.level == "block":
            self.drive_label.setText(machine.message)
        else:
            rec = self.hw.recorder()
            self.drive_label.setText(f"{rec.name}: {hardware.assess_medium(rec).message}" if rec else machine.message)

    def _job_ready(self, sidecar):
        box = QMessageBox(self)
        box.setWindowTitle("Computation finished")
        box.setText("The disc image is ready.")
        go = box.addButton("Open in Burning/Printing", QMessageBox.AcceptRole)
        box.addButton("Stay here", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is go:
            self.tabs.setCurrentWidget(self.burn)
            self.burn.open_job(sidecar)

    def _open_folder(self, path):
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _open_doc(self, rel):
        p = paths.app_root() / rel
        if p.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))
        else:
            QMessageBox.information(self, "Not found", f"{p} is missing from this installation.")

    def _about(self):
        QMessageBox.about(self, f"About {APP_NAME}",
                          f"<b>{APP_NAME} {APP_VERSION}</b><p>Computes disc images and holograms and writes them to "
                          "DVD-R (and CD-R for classic images) with Windows IMAPI2.</p><p>Includes code derived from "
                          "DiscImageStudio (GPL-3.0-or-later), DiscDiffractStudio and the realholo engine. See "
                          "Help > Third-party notices.</p>")

    def closeEvent(self, e):
        if self.burn.burning:
            QMessageBox.warning(self, "Writing in progress", "A disc is being written. Closing now would ruin it. "
                                                             "Wait until the write ends.")
            e.ignore()
            return
        if self.compute.busy() or self.burn.busy():
            ok = QMessageBox.question(self, "Quit", "A computation or check is running. Stop it and quit?")
            if ok != QMessageBox.Yes:
                e.ignore()
                return
            self.compute.cancel()
            self.burn.cancel()
        self.chat_dock.shutdown()
        self.image_dock.shutdown()
        e.accept()
