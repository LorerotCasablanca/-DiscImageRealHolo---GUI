import time
from pathlib import Path
from types import SimpleNamespace

from conftest import drive_json
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication
from test_jobs_burner import SECTORS, make_job

from discholo import calibration, hardware
from discholo.ui.main_window import MainWindow
from discholo.ui.steps import CURRENT, DONE, OPTIONAL, TODO, step_states


def wait_for(app, condition, seconds=10):
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    assert condition()


def window():
    app = QApplication.instance() or QApplication([])
    w = MainWindow(probe_on_start=False)
    w.setAttribute(Qt.WA_DontShowOnScreen)
    w.show()
    app.processEvents()
    return app, w


def test_step_states_skip_optional_steps():
    assert step_states([True, False, False]) == [DONE, CURRENT, TODO]
    assert step_states([True, True, True, False, False, False], optional={3}) == [DONE, DONE, DONE, OPTIONAL,
                                                                                   CURRENT, TODO]
    assert step_states([True, True, True, True, False], optional={3}) == [DONE] * 4 + [CURRENT]


def test_computation_steps_follow_the_settings(tmp_path):
    app, w = window()
    tab = w.compute
    try:
        tab.mode_group.buttons()[0].click()
        tab.picker.geometry = lambda: None
        tab.update_state()
        assert tab.steps.current() == 0 and "F5" in tab.steps.hint.text()
        y = [x.mapTo(tab, QPoint()).y() for x in (tab.picker, tab.mode_box, tab.content_title)]
        assert y == sorted(y)                       # disc, then mode, then what goes on the disc
        tab.go_to_step(1)
        assert tab.mode_box.property("attention") is True

        iso, _ = make_job(tmp_path, geometry={"id": "c", "total_sectors": 2297888}, image_sectors=SECTORS)
        panel = tab.panel()
        tab.computed = (panel, tab._job_key(panel), str(iso) + ".json")
        assert tab.computed_current() == str(iso) + ".json"
        tab.go_to_step(5)
        assert w.tabs.currentWidget() is w.burn and Path(w.burn.job.sidecar) == Path(str(iso) + ".json")
        wait_for(app, lambda: not w.burn.hashing)

        tab.name.setText(tab.name.text() + " 2")    # another job folder: the image on disc is not for this one
        assert tab.computed_current() is None
    finally:
        w.close()


def test_burning_steps_lead_to_the_burn(tmp_path):
    app, w = window()
    burn = w.burn
    try:
        assert burn.steps.current() == 0 and "Open job" in burn.steps.hint.text()
        cal = calibration.Calibration(id="c", mids=["MCC 03RG20"], recorders=["HL-DT-ST DVDRAM GT50N"])
        burn.store = SimpleNamespace(get=lambda _id: cal)
        iso, _ = make_job(tmp_path, geometry={"id": "c", "total_sectors": 2297888}, image_sectors=SECTORS)
        burn.open_job(str(iso))
        wait_for(app, lambda: not burn.hashing)
        assert burn.steps.current() == 1 and "F5" in burn.steps.hint.text()

        w.hw._got(hardware.parse_report(drive_json()))
        assert burn.steps.current() == 3 and "Preflight" in burn.steps.hint.text()
        burn.preflight_ok_for = burn._preflight_key()
        burn.update_checks()
        assert burn.steps.current() == 4 and "BURN" in burn.steps.hint.text()

        burn.burned_iso, burn.preflight_ok_for = str(iso), None
        w.hw._got(hardware.parse_report(drive_json(PhysicallyBlank=False, FreeSectors=0, Status=3)))
        assert burn.steps.current() is None and burn.steps.hint.text().startswith("Done")
        w.hw._got(hardware.parse_report(drive_json()))       # another blank disc: on to a second copy
        assert burn.steps.current() == 3 and "Preflight" in burn.steps.hint.text()
    finally:
        w.close()
