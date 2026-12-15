"""Start the Qt application."""
import sys
from pathlib import Path


def apply_dark_theme(app):
    from PySide6.QtGui import QColor, QPalette

    palette = QPalette()
    for role, color in ((QPalette.Window, "#0d0b12"), (QPalette.WindowText, "#f1eef7"),
                        (QPalette.Base, "#14111b"), (QPalette.AlternateBase, "#1e1a28"),
                        (QPalette.Text, "#f1eef7"), (QPalette.Button, "#251f33"),
                        (QPalette.ButtonText, "#f1eef7"), (QPalette.Highlight, "#a77bf3"),
                        (QPalette.HighlightedText, "#12061f"), (QPalette.ToolTipBase, "#251f33"),
                        (QPalette.ToolTipText, "#f1eef7"), (QPalette.Link, "#cdb6ff")):
        palette.setColor(role, QColor(color))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        palette.setColor(QPalette.Disabled, role, QColor("#9a92a8"))
    app.setPalette(palette)
    app.setStyleSheet((Path(__file__).parent / "assets" / "studio.qss").read_text(encoding="utf-8"))


def ignore_wheel_on_fields(app):
    """Stop the mouse wheel from changing numbers and choices; scroll the surrounding page instead."""
    from PySide6.QtCore import QEvent, QObject
    from PySide6.QtWidgets import QAbstractScrollArea, QAbstractSpinBox, QApplication, QComboBox, QLineEdit

    class WheelGuard(QObject):
        def eventFilter(self, obj, event):
            if event.type() != QEvent.Wheel:
                return False
            field = obj.parentWidget() if isinstance(obj, QLineEdit) else obj
            if not isinstance(field, (QAbstractSpinBox, QComboBox)):
                return False
            parent = field.parentWidget()
            while parent is not None and not isinstance(parent, QAbstractScrollArea):
                parent = parent.parentWidget()
            if parent is not None:
                QApplication.sendEvent(parent.viewport(), event)
            return True

    guard = WheelGuard(app)
    app.installEventFilter(guard)
    return guard


def run(argv):
    from PySide6.QtCore import QLocale, Qt
    from PySide6.QtGui import QGuiApplication, QIcon
    from PySide6.QtWidgets import QApplication

    from . import APP_NAME
    from .ui.main_window import MainWindow

    # numbers in the interface use the same decimal point as the documentation and the job files
    QLocale.setDefault(QLocale(QLocale.English, QLocale.UnitedStates))
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_NAME)
    icon_path = Path(__file__).resolve().parent / "assets" / "app.ico"
    icon = QIcon(str(icon_path))
    if icon.isNull():
        raise RuntimeError(f"Unable to load application icon: {icon_path}")
    app.setWindowIcon(icon)
    app.setStyle("Fusion")
    apply_dark_theme(app)
    ignore_wheel_on_fields(app)
    win = MainWindow(probe_on_start="--no-probe" not in argv)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(run(sys.argv))
