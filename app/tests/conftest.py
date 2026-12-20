import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True, scope="session")
def delete_widgets_before_exit():
    """Qt widgets must go before the QApplication. Tests leave windows and parentless widgets behind (their signal
    connections keep them alive): delete them while the application exists, or the interpreter's shutdown may destroy
    them after it and crash the process (0xC0000005 / 0xC0000409) once every test has passed."""
    yield
    widgets = sys.modules.get("PySide6.QtWidgets")
    if widgets is None or widgets.QApplication.instance() is None:
        return
    from PySide6.QtCore import QCoreApplication, QEvent
    for w in widgets.QApplication.topLevelWidgets():
        w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture(autouse=True)
def user_dir(tmp_path, monkeypatch):
    d = tmp_path / "user"
    monkeypatch.setenv("DISCHOLO_USER_DIR", str(d))
    return d


def drive_json(**medium):
    m = {"Present": True, "Profiles": [17], "PhysicalMediaType": 9, "Status": 2, "PhysicallyBlank": True,
         "FreeSectors": 2297888, "TotalSectors": 2297888, "NextWritable": 0, "Supported": True,
         "Speeds": [{"SectorsPerSecond": 2705, "PureCav": False}, {"SectorsPerSecond": 5410, "PureCav": False}],
         "Mid": "MCC 03RG20", "MidDetail": "DVD-R manufacturer ID"}
    m.update(medium)
    return {"Time": "2026-12-03T10:00:00+01:00", "SupportedEnvironment": True, "Error": None,
            "Recorders": [{"Id": "{rec-1}", "Vendor": "HL-DT-ST", "Product": "DVDRAM GT50N   ", "Revision": "SK04",
                           "Volumes": ["E:\\"], "SupportedProfiles": [8, 9, 16, 17, 19, 27], "Medium": m,
                           "Error": None, "Errors": []}]}
