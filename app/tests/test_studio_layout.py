from types import SimpleNamespace

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication, QScrollArea

from discholo.ui.main_window import MainWindow


def test_preview_stays_in_footer_and_follows_mode_and_task():
    app = QApplication.instance() or QApplication([])
    window = MainWindow(probe_on_start=False)
    window.setAttribute(Qt.WA_DontShowOnScreen)
    window.show()
    tab = window.compute
    try:
        settings = tab.findChild(QScrollArea)
        for button in tab.mode_group.buttons():
            button.click()
            app.processEvents()
            settings.verticalScrollBar().setValue(settings.verticalScrollBar().maximum())
            preview = tab.panel().preview_btn
            assert [p.preview_btn for p in tab.panels.values() if p.preview_btn.isVisible()] == [preview]
            assert preview.mapTo(tab, QPoint()).y() >= settings.mapTo(tab, QPoint()).y() + settings.height()

        tab.mode_group.buttons()[0].click()
        tab.task = SimpleNamespace(running=True)
        tab.update_state()
        assert tab.finish_btn.isVisible() and tab.finish_btn.isEnabled()
        assert tab.cancel_btn.isVisible() and not tab.panel().preview_btn.isEnabled()
        tab.task = None
        tab.update_state()
        assert not tab.finish_btn.isVisible() and not tab.cancel_btn.isVisible()
        assert tab.panel().preview_btn.isEnabled()
    finally:
        tab.task = None
        window.close()
