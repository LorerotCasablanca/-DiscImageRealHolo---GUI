"""The main window: the Computation and Burning/Printing workspaces, calibrations, and the drive status."""
from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QPushButton, QTabWidget, QToolBar, QWidget)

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
        a = self.open_job_action = QAction("Open job for burning...", self)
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
        m = self.menuBar().addMenu("&Edit")
        self.undo_action = QAction("Undo", self)
        self.undo_action.setShortcut(QKeySequence.Undo)
        self.undo_action.triggered.connect(lambda: self._history(True))
        m.addAction(self.undo_action)
        self.redo_action = QAction("Redo", self)
        self.redo_action.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        self.redo_action.triggered.connect(lambda: self._history(False))
        m.addAction(self.redo_action)
        m = self.menuBar().addMenu("&Drive")
        a = self.refresh_action = QAction("Refresh drives", self)
        a.setShortcut("F5")
        a.triggered.connect(self.hw.refresh)
        m.addAction(a)
        m = self.view_menu = self.menuBar().addMenu("&View")
        self.zoom_actions = []
        for title, keys, how in (("Zoom in on the disc", ["Ctrl++", "Ctrl+="], "zoom_in"),
                                 ("Zoom out", ["Ctrl+-"], "zoom_out"),
                                 ("Whole disc", ["Ctrl+0"], "fit_disc")):
            a = QAction(title, self)
            a.setShortcuts([QKeySequence(k) for k in keys])
            a.triggered.connect(lambda _=False, h=how: self._zoom(h))
            m.addAction(a)
            self.zoom_actions.append(a)
        m.addSeparator()
        self.toolbar_separator = m.addSeparator()
        for dock, keys in ((self.chat_dock, "Ctrl+Shift+H"), (self.image_dock, "Ctrl+Shift+I")):
            a = dock.toggleViewAction()
            a.setShortcut(keys)
            m.addAction(a)
        m = self.menuBar().addMenu("&Help")
        a = self.shortcuts_action = QAction("Keyboard and mouse shortcuts", self)
        a.setShortcut("F1")
        a.triggered.connect(self.show_shortcuts)
        m.addAction(a)
        m.addSeparator()
        for title, rel in (("User guide", "docs/USER_GUIDE.md"), ("Job file format", "docs/JOB_FORMAT.md"),
                           ("Third-party notices", "THIRD_PARTY_NOTICES.md")):
            a = QAction(title, self)
            a.triggered.connect(lambda _=False, r=rel: self._open_doc(r))
            m.addAction(a)
        a = QAction("About", self)
        a.triggered.connect(self._about)
        m.addAction(a)
        self._build_toolbar()
        self.compute.burn_requested.connect(self._go_burn)
        QApplication.instance().installEventFilter(self)
        self.resize(1400, 900)
        if probe_on_start:
            QTimer.singleShot(300, self.hw.refresh)

    def eventFilter(self, obj, event):
        """Spin boxes keep Ctrl+Z / Ctrl+Y for their own text: give them to Edit > Undo / Redo instead, so a value
        typed in a box is undone like any other edit. Plain text fields keep their own text undo."""
        if (event.type() == QEvent.ShortcutOverride and isinstance(obj, QWidget)
                and (event.matches(QKeySequence.Undo) or event.matches(QKeySequence.Redo)
                     or event.keyCombination() == QKeySequence("Ctrl+Y")[0])
                and (isinstance(obj, QAbstractSpinBox) or isinstance(obj.parentWidget(), QAbstractSpinBox))):
            event.ignore()
            return True
        return super().eventFilter(obj, event)

    def _build_toolbar(self):
        """The commands used most, one click away; each is also in a menu, with its shortcut."""
        bar = self.toolbar = QToolBar("Toolbar", self)
        bar.setObjectName("mainTools")
        bar.setMovable(False)
        bar.setToolButtonStyle(Qt.ToolButtonTextOnly)
        groups = [[(self.undo_action, "\u21b6 Undo", "Ctrl+Z"), (self.redo_action, "\u21b7 Redo", "Ctrl+Y")],
                  [(self.zoom_actions[0], "+ Zoom", "Ctrl++"), (self.zoom_actions[1], "\u2212 Zoom", "Ctrl+-"),
                   (self.zoom_actions[2], "\u25ef Whole disc", "Ctrl+0")],
                  [(self.open_job_action, "Open job...", ""), (self.refresh_action, "\u27f3 Drives", "F5")],
                  [(self.shortcuts_action, "? Shortcuts", "F1")]]
        for i, group in enumerate(groups):
            if i:
                bar.addSeparator()
            for action, label, keys in group:
                action.setIconText(label)
                action.setToolTip(action.text().rstrip(".") + (f" ({keys})" if keys else ""))
                bar.addAction(action)
        self.addToolBar(Qt.TopToolBarArea, bar)
        self.view_menu.insertAction(self.toolbar_separator, bar.toggleViewAction())
        self.tabs.currentChanged.connect(self._tab_changed)
        self._tab_changed()

    def _tab_changed(self, *_):
        """Undo, redo and zoom act on Computation only."""
        on = self.tabs.currentWidget() is self.compute
        for action in [self.undo_action, self.redo_action] + self.zoom_actions:
            action.setEnabled(on)

    def _go_burn(self, sidecar):
        """The Burn step of Computation: show Burning/Printing with the job computed last."""
        self.tabs.setCurrentWidget(self.burn)
        if sidecar and not self.burn.busy() and (self.burn.job is None
                                                 or Path(self.burn.job.sidecar) != Path(sidecar)):
            self.burn.open_job(sidecar)

    def _zoom(self, how):
        """View > Zoom in / Zoom out / Whole disc: the disc preview of Computation."""
        if self.tabs.currentWidget() is self.compute:
            self.compute.previews.setCurrentWidget(self.compute.canvas)
            getattr(self.compute.canvas, how)()

    def _history(self, undo):
        if self.tabs.currentWidget() is not self.compute:
            return
        if not self.compute.history(undo):
            self.statusBar().showMessage("Nothing to undo." if undo else "Nothing to redo.", 2500)

    SHORTCUTS = (
        ("Everywhere", [
            ("Ctrl+Z", "Undo the last change (settings, pictures, holograms, 3D models)"),
            ("Ctrl+Y or Ctrl+Shift+Z", "Redo"),
            ("F1", "This list"),
            ("F5", "Look at the drives again"),
            ("Ctrl+Shift+H / Ctrl+Shift+I", "AI help chat / AI image generator")]),
        ("Disc preview (Computation)", [
            ("Ctrl + wheel, or wheel off the pictures", "Zoom where the mouse is"),
            ("Ctrl++ / Ctrl+- / Ctrl+0", "Zoom in / out / whole disc"),
            ("Middle button drag", "Pan"),
            ("Drag the picture or the dashed frame", "Move it"),
            ("Drag a corner", "Resize, keeping the proportions"),
            ("Drag the round handle", "Rotate (snaps to 45\u00b0; Shift 15\u00b0; Alt no snapping)"),
            ("Wheel over the picture or frame", "Scale it; Shift + wheel rotates (one-picture modes)")]),
        ("Classic pictures", [
            ("Shift + drag", "Move only horizontally or vertically"),
            ("Arrow keys", "Nudge 0.2 mm (Shift 2 mm, Ctrl 0.05 mm)"),
            ("Ctrl+D / Del / Ctrl+A", "Duplicate / remove / select all"),
            ("Ctrl+click, Shift+click", "Add to the selection, select a range"),
            ("Right click", "More tools")]),
        ("Holograms on this disc", [
            ("Del", "Remove the selected hologram from the list"),
            ("Drag a yellow corner", "Resize that hologram, keeping its proportions")]),
        ("3D scene editor", [
            ("Left drag", "Move the model or photo selected in the lists, or orbit on empty space"),
            ("Photo corner / blue dot", "Resize / rotate the selected photo. Shift: 15 degree steps. Alt: no snapping"),
            ("Shift + drag / Ctrl + drag", "Depth of the model / turn it"),
            ("Right drag / wheel", "Pan / zoom the view"),
            ("Shift + wheel", "Resize the selected model or photo, keeping its proportions"),
            ("Del", "Remove the selected model or photo in the view"),
            ("Ctrl+D, arrow keys", "Duplicate, nudge the selected Classic photo in the view")]),
    )

    def shortcuts_html(self):
        rows = []
        for group, items in self.SHORTCUTS:
            rows.append(f"<tr><td colspan='2' style='padding-top:10px'><b>{group}</b></td></tr>")
            rows += [f"<tr><td style='padding-right:18px; color:#d9c8ff'>{k}</td><td>{v}</td></tr>" for k, v in items]
        return "<table>" + "".join(rows) + "</table>"

    def show_shortcuts(self):
        box = QMessageBox(self)
        box.setWindowTitle("Keyboard and mouse shortcuts")
        box.setTextFormat(Qt.RichText)
        box.setText(self.shortcuts_html())
        box.exec()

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
        panel = self.compute.panel()
        if panel is not None:
            panel.flush_pending()
        self.chat_dock.shutdown()
        self.image_dock.shutdown()
        e.accept()
