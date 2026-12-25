"""Small widgets shared by the workspaces."""
from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPixmap
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QLabel, QMessageBox,
                               QPlainTextEdit, QPushButton, QSizePolicy, QTextBrowser, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

from .. import paths

COLORS = {"ok": "#85e0b0", "warn": "#f0bf65", "block": "#ff9a93", "pending": "#bcb3cc", "busy": "#83c6fa"}
SYMBOLS = {"ok": "\u2714", "warn": "\u26a0", "block": "\u2716", "pending": "\u2026", "busy": "\u21bb"}


def show_tutorial(parent, topic, title):
    path = paths.app_root() / "docs" / "tutorials" / (topic + ".md")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        QMessageBox.warning(parent, "Tutorial unavailable", str(exc))
        return
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    reader = QTextBrowser()
    reader.setAccessibleName(title)
    reader.document().setDocumentMargin(18)
    reader.setMarkdown(text)
    buttons = QDialogButtonBox(QDialogButtonBox.Close)
    buttons.rejected.connect(dialog.reject)
    layout = QVBoxLayout(dialog)
    layout.addWidget(reader)
    layout.addWidget(buttons)
    dialog.resize(660, 540)
    dialog.exec()
    dialog.deleteLater()


class StatusDot(QWidget):
    """A coloured dot and a sentence: the state of something at a glance."""

    def __init__(self, text="", level="pending", parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.dot = QLabel()
        self.dot.setFixedWidth(18)
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.dot, 0, Qt.AlignTop)
        lay.addWidget(self.label, 1)
        self.set(level, text)

    def set(self, level, text, tooltip=""):
        color = COLORS.get(level, COLORS["pending"])
        self.dot.setText(f"<span style='color:{color}; font-size:14pt'>\u25cf</span>")
        self.label.setText(text)
        self.setToolTip(tooltip)


class LogView(QWidget):
    def __init__(self, parent=None, max_lines=20000):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setMaximumBlockCount(max_lines)
        self.text.setFont(QFont("Consolas", 9))
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        bar = QHBoxLayout()
        save = QPushButton("Save log...")
        save.clicked.connect(self.save)
        clear = QPushButton("Clear")
        clear.clicked.connect(self.text.clear)
        bar.addStretch(1)
        bar.addWidget(save)
        bar.addWidget(clear)
        lay.addWidget(self.text, 1)
        lay.addLayout(bar)

    def append(self, line):
        self.text.appendPlainText(line)

    def save(self):
        name, _ = QFileDialog.getSaveFileName(self, "Save log", "log.txt", "Text files (*.txt)")
        if name:
            Path(name).write_text(self.text.toPlainText(), encoding="utf-8")


class ImageView(QLabel):
    """A picture scaled to fit, keeping its proportions."""

    def __init__(self, placeholder="No image", parent=None):
        super().__init__(parent)
        self._pix = None
        self.placeholder = placeholder
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(160, 120)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setObjectName("imageView")
        self.setText(placeholder)

    def set_pixmap(self, pix):
        pix = pix if pix is not None and not pix.isNull() else None
        if pix is None and self._pix is None and self.text() == self.placeholder:
            return
        if pix is not None and self._pix is not None and pix.cacheKey() == self._pix.cacheKey():
            return
        self._pix = pix
        if self._pix is None:
            self.clear()
            self.setText(self.placeholder)
        self._rescale()

    def set_path(self, path):
        self.set_pixmap(QPixmap(str(path)) if path and Path(path).is_file() else None)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._rescale()

    def _rescale(self):
        if self._pix is not None:
            super().setPixmap(self._pix.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def sizeHint(self):
        return QSize(320, 320)


class Checklist(QTreeWidget):
    """Checks with a verdict each (ok / warn / block / pending)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setColumnCount(2)
        self.setHeaderLabels(["Check", "Result"])
        self.setRootIsDecorated(False)
        self.setWordWrap(True)
        self.setColumnWidth(0, 170)
        self.setUniformRowHeights(False)

    def show_checks(self, checks):
        self.clear()
        for c in checks:
            item = QTreeWidgetItem([f"{SYMBOLS.get(c.level, '?')}  {c.name}", c.message])
            item.setForeground(0, QColor(COLORS.get(c.level, COLORS["pending"])))
            item.setToolTip(1, c.message)
            self.addTopLevelItem(item)


def help_label(text, tip):
    """A label with a (?) that explains it."""
    lab = QLabel(f"{text} <span style='color:#3b7dd8'>(?)</span>")
    lab.setToolTip(tip)
    return lab


def hline():
    from PySide6.QtWidgets import QFrame
    f = QFrame()
    f.setFrameShape(QFrame.HLine)
    f.setFrameShadow(QFrame.Sunken)
    return f


class DropArea(QWidget):
    """Forwards files dropped on it."""
    dropped = Signal(list)

    def __init__(self, suffixes, parent=None):
        super().__init__(parent)
        self.suffixes = tuple(s.lower() for s in suffixes)
        self.setAcceptDrops(True)

    def _paths(self, e):
        if not e.mimeData().hasUrls():
            return []
        out = [Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()]
        return [p for p in out if p.name.lower().endswith(self.suffixes)]

    def dragEnterEvent(self, e):
        if self._paths(e):
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = self._paths(e)
        if paths:
            e.acceptProposedAction()
            self.dropped.emit(paths)


def checkerboard(size=16):
    pix = QPixmap(size * 2, size * 2)
    pix.fill(QColor("#2a2a2a"))
    p = QPainter(pix)
    p.fillRect(0, 0, size, size, QColor("#333"))
    p.fillRect(size, size, size, size, QColor("#333"))
    p.end()
    return pix
