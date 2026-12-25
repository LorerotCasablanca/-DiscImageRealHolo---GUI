import io
import sys
import types
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from discholo import burner
from discholo.assistant import ollama_client
from discholo.eta import Eta, format_duration
from discholo.ui.main_window import MainWindow

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine" / "scripts"))
import holo_job  # noqa: E402

# the end of a real 4x DVD-R burn (progress.log): IMAPI2 stops one sector short of the image
END_OF_A_BURN = """\
2026-12-15T23:19:14+01:00\t899.3\taction=4\twritten=2287295/2297888\t99.5%
2026-12-15T23:19:18+01:00\t903.3\taction=5\twritten=2297887/2297888\t100.0%
2026-12-15T23:20:03+01:00\t948.9\taction=7\twritten=2297887/2297888\t100.0%
2026-12-15T23:20:04+01:00\t949.2\taction=6\twritten=2297887/2297888\t100.0%
2026-12-15T23:20:04+01:00\t949.2\tWRITE RETURNED SUCCESS
"""


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_time_left_counts_down_and_starts_over():
    clock = Clock()
    eta = Eta(clock=clock, min_seconds=20)
    eta.update(0.0)
    clock.t = 10
    eta.update(0.1)
    assert eta.text() == "estimating the time left"
    clock.t = 30
    eta.update(0.3)
    assert eta.seconds_left() == pytest.approx(70) and eta.text() == "about 2 min left"
    clock.t = 60
    assert eta.text() == "about 40 s left"
    clock.t = 101
    assert eta.seconds_left() is None and eta.text() == "estimating the time left"
    eta.update(0.05)
    assert eta.samples == [(101, 0.05)] and eta.seconds_left() is None
    eta.update(1.0)
    assert eta.text() == ""


def test_time_left_follows_the_recent_rate():
    clock = Clock()
    eta = Eta(clock=clock, min_seconds=20)
    for t, f in ((0, 0.0), (10, 0.5), (60, 0.55), (110, 0.6)):
        clock.t = t
        eta.update(f)
    # the slow second stage counts, not the average of the whole run (73 s)
    assert eta.seconds_left() == pytest.approx(400)
    assert [format_duration(s) for s in (3, 41, 3600, 4800)] == ["10 s", "50 s", "1 h", "1 h 20 min"]


def test_burn_progress_reaches_the_end():
    rows = [burner.parse_row(line) for line in END_OF_A_BURN.splitlines()]
    parts = [r.burn_fraction for r in rows]
    assert parts[0] == pytest.approx(0.95 * 2287295 / 2297888)
    assert parts[1:] == [0.96, 0.98, 0.99, 1.0]
    assert all(a < b for a, b in zip(parts, parts[1:]))
    assert burner.parse_row("2026-12-15T23:04:10+01:00\t0.4\tstarting the write").burn_fraction is None


def test_burn_bar_shows_100_percent_when_the_burn_succeeds(app, tmp_path, monkeypatch):
    monkeypatch.setattr(ollama_client.OllamaClient, "list_models", lambda self: None)
    window = MainWindow(probe_on_start=False)
    window.setAttribute(Qt.WA_DontShowOnScreen)
    try:
        tab = window.burn
        tab.hw.refresh = lambda *a, **k: None
        tab.log_dir = tmp_path
        tab._start_bar()
        for line in END_OF_A_BURN.splitlines():
            tab._progress(*tab._burn_line(line))
        assert tab.progress.value() == 1000
        monkeypatch.setattr(burner, "outcome", lambda *a: types.SimpleNamespace(state="burned", message="Burned."))
        tab._backend_done("done", "", True, None)
        assert tab.progress.value() == tab.progress.maximum() == 1000
        assert tab.progress.text() == "Completed  100%" and not tab.eta_timer.isActive()
    finally:
        window.close()


def test_sgd_groups_follow_the_initial_and_amplitude_passes(monkeypatch):
    shown = []
    monkeypatch.setattr(holo_job, "progress", lambda f, text: shown.append((f, text)))
    t = holo_job.Tracker(holo_job.STAGES["patch-scene"], 4)
    t.configure_passes(["--amp-iters", "4"], 4)
    assert t.passes == 5
    t.span = (0.25, 0.5)
    for i in range(3):
        t.group_progress(i, 2)
    assert 0.25 < shown[0][0] < shown[1][0] < shown[2][0] < 0.5
    assert "2 of 2 frame groups" in shown[-1][1]
    t.configure_passes(["--iterations", "5"], 6)
    assert t.passes == 6 and not t.group_work


def test_simulation_progress(monkeypatch):
    shown = []
    monkeypatch.setattr(holo_job, "progress", lambda f, text: shown.append((round(f, 3), text)))
    track = holo_job.SimProgress("-32.5,0,32.5", led=False)

    def render(engine, levels, eye_dx=(0.0,), focus=(None,), progress=None, **kw):
        kw["chunk_progress"](0.5)
        for k in range(len(eye_dx)):
            progress(k + 1, len(eye_dx))
        return {}, None
    tracked = track.wrap(render)
    tracked(None, None, [-32.5, 0.0, 32.5], (None,), turn_stride=1)
    assert shown[0] == (round(1.5 / 4.75, 3), "Simulating what the eyes see: still views, 50%")
    assert [f for f, _ in shown] == sorted(f for f, _ in shown)
    assert shown[-1] == (round(3 / 4.75, 3), "Simulating what the eyes see: still views, 3 of 3")
    tracked(None, None, [float(v) for v in range(7)], (None,), turn_stride=4)
    assert shown[-1][0] == 1.0 and "head movement, 7 of 7" in shown[-1][1]

    shown.clear()
    track.begin(0.5, 0.5, "Hologram 2 of 2: ")
    out = io.StringIO()
    watch = holo_job.LineWatch(out, track.line)
    print("image 400 x 300, 12 tiles, eyes [-32.5, 0.0]", file=watch)
    print("  eye -32.5 mm: 50 %, 10 s (about 10 s to go)", file=watch)
    print("  eye -32.5 mm: 12 tiles, 3000 sync frames, correlation with the target 0.8, 20 s", file=watch)
    watch.write("  eye +0.0 mm: 50 %")
    assert [f for f, _ in shown] == [0.625, 0.75]
    watch.write(", 10 s\n")
    assert shown[-1] == (0.875, "Hologram 2 of 2: Simulating what the eyes see: eye 2 of 2, 50%")
    assert out.getvalue().count("\n") == 4

    track.begin(0.5, 0.5, "Window: ")
    track.line("image 400 x 300, 12 tiles, eyes [-32.5, 0.0]")
    track.line("  all eyes: 50 %, 10 s (about 10 s to go)")
    assert shown[-1] == (0.75, "Window: Simulating what the eyes see: all eyes, 50%")


def test_simulation_progress_names_the_white_led(monkeypatch):
    shown = []
    monkeypatch.setattr(holo_job, "progress", lambda f, text: shown.append((round(f, 3), text)))
    track = holo_job.SimProgress("0", led=False, white=True)

    def render(engine, levels, eye_dx=(0.0,), focus=(None,), progress=None, **kw):
        progress(1, 1)
        return {}, None
    tracked = track.wrap(render)
    tracked(None, None, [0.0], (None,))
    tracked(None, None, [0.0], (None,))
    tracked(None, None, [0.0], (None,))
    assert shown[-1][0] == 1.0 and "white LED, 1 of 1" in shown[-1][1]
