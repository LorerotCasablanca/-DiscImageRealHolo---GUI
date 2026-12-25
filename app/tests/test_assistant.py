import base64
import gc
import json
import sys
import threading
import time
import urllib.error
import weakref
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QObject, Qt, Signal
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication, QDockWidget, QMessageBox, QPushButton

from discholo.assistant import docs_context, imagegen, ollama_client
from discholo.tasks import WorkerTask, run_in_thread
from discholo.ui.assistant_docks import ChatDock, ImageDock, SetupDialog
from discholo.ui.main_window import MainWindow

ROOT = Path(__file__).resolve().parents[2]
PNG_1X1 = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def pump(app, done, timeout=20):
    end = time.monotonic() + timeout
    while not done() and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    assert done(), "timed out"


@pytest.fixture
def dialogs(monkeypatch):
    """Records the setup dialogs instead of blocking on them."""
    shown = []
    monkeypatch.setattr(SetupDialog, "exec", lambda self: shown.append(self) or 0)
    return shown


class FakeOllama(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        body = json.dumps({"models": [{"name": "qwen3.5:4b"}, {"name": "llama3:latest"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.seen.append((self.path, body))
        self.send_response(200)
        self.end_headers()
        if body["model"] == "missing":
            return
        for piece in ("Ciao", " mondo"):
            self.wfile.write(json.dumps({"message": {"role": "assistant", "content": piece}, "done": False}).encode() + b"\n")
        self.wfile.write(json.dumps({"message": {"role": "assistant", "content": ""}, "done": True}).encode() + b"\n")


@pytest.fixture
def server():
    FakeOllama.seen = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_client_lists_models_and_streams_a_reply(app, server):
    client = ollama_client.OllamaClient(server)
    listed, chunks, done = [], [], []
    client.models_ready.connect(lambda names, err: listed.append((names, err)))
    client.chunk.connect(chunks.append)
    client.reply_done.connect(done.append)

    client.list_models()
    pump(app, lambda: listed)
    assert listed == [(["llama3:latest", "qwen3.5:4b"], "")]

    client.chat("qwen3.5:4b", [{"role": "system", "content": "docs"}, {"role": "user", "content": "Ciao?"}])
    pump(app, lambda: done)
    assert "".join(chunks) == "Ciao mondo" and done == [""]
    path, body = FakeOllama.seen[-1]
    assert path == "/api/chat" and body["stream"] is True and body["think"] is False
    assert body["options"]["num_ctx"] == docs_context.CONTEXT_TOKENS
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_client_error_messages_are_plain(monkeypatch):
    refused = urllib.error.URLError(ConnectionRefusedError())
    assert ollama_client._friendly(refused) == "Ollama is not running."
    gone = urllib.error.HTTPError("u", 404, "Not Found", {}, None)
    assert ollama_client._friendly(gone, "qwen3.5:4b") == "The model qwen3.5:4b is not installed in Ollama."
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0")
    assert ollama_client.base_url() == "http://127.0.0.1:11434"
    monkeypatch.setenv("OLLAMA_HOST", "box.local:5000")
    assert ollama_client.base_url() == "http://box.local:5000"
    monkeypatch.delenv("OLLAMA_HOST")
    assert ollama_client.base_url() == "http://127.0.0.1:11434"


def test_model_choice_prefers_tested_models_and_flags_old_llama3():
    installed = ["llama3:latest", "llama3.1:8b", "qwen3.5:4b"]
    assert ollama_client.pick_model(installed) == "qwen3.5:4b"
    assert ollama_client.pick_model(installed, saved="llama3.1:8b") == "llama3.1:8b"
    assert ollama_client.pick_model(["llama3:latest", "llama3.1:8b"]) == "llama3.1:8b"
    assert ollama_client.pick_model(["mystery:1b"]) == "mystery:1b" and ollama_client.pick_model([]) is None
    assert ollama_client.is_weak("llama3:latest") and not ollama_client.is_weak("llama3.1:8b")


def test_docs_context_picks_pages_in_both_languages_and_stays_in_budget():
    assert "docs/tutorials/lenticular.md" in docs_context.pick_topics("Come funziona la modalità lenticolare?")
    for question, page in (("oggetto in rilievo", "hologram"), ("GIF e parallasse verticale", "multiview")):
        prompt = docs_context.system_prompt(question, 'the "Computation" tab')
        assert f"docs/tutorials/{page}.md" in prompt and len(prompt) <= docs_context.TOTAL_CHARS
    assert docs_context.pick_topics("Where is the sidecar JSON?")[0] == "docs/JOB_FORMAT.md"
    assert docs_context.pick_topics("Qual è il colore del cielo?") == ["docs/tutorials/color.md"]
    prompt = docs_context.system_prompt("job hologram lenticular color 3d model preview", 'the "Computation" tab')
    assert 'the "Computation" tab' in prompt and "# User guide" in prompt
    assert len(prompt) <= docs_context.TOTAL_CHARS
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": "x" * 900} for i in range(10)]
    kept = docs_context.trim_history(history)
    assert kept[0]["role"] == "user" and kept[-1] is history[-1] and len(kept) < 10


def test_user_guide_carries_the_same_install_steps_as_the_dialog(monkeypatch):
    monkeypatch.delenv("DISCHOLO_USER_DIR")
    monkeypatch.delenv("DISCHOLO_IMAGEGEN_DIR", raising=False)
    guide = (ROOT / "docs" / "USER_GUIDE.md").read_text(encoding="utf-8")
    for line in imagegen.install_commands().splitlines():
        assert line in guide
    assert ollama_client.PULL_COMMAND in guide and ollama_client.OLLAMA_DOWNLOAD_URL in guide
    for name, url, _ in imagegen.MODEL_FILES:
        assert name in guide and url in guide
    assert "Ollama cannot generate images" in guide


def test_imagegen_files_command_and_progress(tmp_path, monkeypatch):
    monkeypatch.setenv("DISCHOLO_IMAGEGEN_DIR", str(tmp_path / "gen"))
    monkeypatch.setattr(imagegen.shutil, "which", lambda name: None)
    assert imagegen.missing()[0].startswith("sd-cli.exe") and len(imagegen.missing()) == 4
    (tmp_path / "gen" / "bin").mkdir(parents=True)
    (tmp_path / "gen" / "models").mkdir()
    (tmp_path / "gen" / "bin" / "sd-cli.exe").write_bytes(b"")
    for name, _, _ in imagegen.MODEL_FILES:
        (tmp_path / "gen" / "models" / name).write_bytes(b"")
    assert imagegen.missing() == []
    command = imagegen.build_command("a fox", (768, 512), 4, 7, tmp_path / "out.png")
    assert command[0].endswith("sd-cli.exe") and command[command.index("-p") + 1] == "a fox"
    assert command[command.index("-W") + 1:command.index("-W") + 4] == ["768", "-H", "512"]
    assert command[command.index("--seed") + 1] == "7" and command[-1].endswith("out.png")
    assert all(w % 16 == 0 and h % 16 == 0 for w, h in imagegen.SIZES)

    step = imagegen.parse_progress("  |==============>                   | 2/4 - 1.77it/s")
    assert step == (pytest.approx(0.3 + 0.6 * 0.5), "Drawing, step 2 of 4")
    assert imagegen.parse_progress("  |#####   | 149/298 - 3.30GB/s")[1] == "Loading the model"
    assert imagegen.parse_progress("[INFO ] encode_prompt completed in 1.2s")[1] == "Reading the prompt"
    assert imagegen.parse_progress("[INFO ] 1/1 images saved")[0] == 1.0
    assert imagegen.parse_progress("[DEBUG] something else") is None


def test_worker_task_can_split_progress_bars_redrawn_with_carriage_returns(app):
    script = "import sys; sys.stdout.write('one\\rtwo\\r\\nthree\\n'); sys.stdout.flush()"
    for split, expected in ((True, ["one", "two", "three"]), (False, ["one\rtwo", "three"])):
        lines, finished = [], []
        task = WorkerTask([sys.executable, "-c", script], split_cr=split)
        task.log.connect(lines.append)
        task.finished.connect(lambda status, msg: finished.append(status))
        task.start()
        pump(app, lambda: finished)
        assert [ln for ln in lines if not ln.startswith("> ")] == expected


def test_finished_tasks_and_thread_calls_are_released(app, tmp_path):
    """Each outcome frees the task and its process; a task its caller dropped still runs to the end, and a parent
    that only the task's handler keeps alive is freed with it."""
    commands = {"done": [sys.executable, "-c", "pass"], "failed": [sys.executable, "-c", "raise SystemExit(3)"],
                "cancelled": [sys.executable, "-c", "import time; time.sleep(30)"],
                "not started": [str(tmp_path / "missing.exe")],
                "dropped": [sys.executable, "-c", "import time; time.sleep(0.5)"],
                "owned": [sys.executable, "-c", "pass"]}
    outcome, refs = {}, []
    for name, command in commands.items():
        owner = QObject() if name == "owned" else None
        task = WorkerTask(command, parent=owner)
        task.finished.connect(lambda status, msg, name=name, owner=owner: outcome.__setitem__(name, status))
        refs += [weakref.ref(o) for o in (task, task.proc, owner) if o is not None]
        task.start()
        if name == "cancelled":
            assert task.proc.waitForStarted(5000)
            task.cancel()
        del task, owner
    gc.collect()
    got = []
    for fn in (lambda: 7, lambda: 1 / 0):
        refs.append(weakref.ref(run_in_thread(fn, on_done=got.append, on_error=lambda msg, tb: got.append(msg))))
    pump(app, lambda: len(outcome) == len(commands) and len(got) == 2)
    assert outcome == {"done": "done", "failed": "failed", "cancelled": "cancelled", "not started": "failed",
                       "dropped": "done", "owned": "done"}
    assert sorted(got, key=str) == [7, "division by zero"]
    for _ in range(3):
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        gc.collect()
    assert [r for r in refs if r() is not None] == []


class FakeClient(QObject):
    models_ready = Signal(list, str)
    chunk = Signal(str)
    reply_done = Signal(str)

    def __init__(self):
        super().__init__()
        self.calls = []

    def list_models(self):
        self.calls.append("list")

    def chat(self, model, messages):
        self.calls.append(("chat", model, messages))

    def cancel(self):
        self.calls.append("cancel")

    def unload(self, model):
        self.calls.append(("unload", model))

    def start_server(self):
        self.calls.append("start")
        return ""


def test_chat_dock_answers_with_the_guide_and_the_current_tab(app, dialogs):
    fake = FakeClient()
    dock = ChatDock(lambda: 'the "Computation" tab, "Classic" mode', fake)
    fake.models_ready.emit(["llama3:latest", "qwen3.5:4b"], "")
    assert dock.ready and dock.model_box.currentText() == "qwen3.5:4b" and not dock.hint.isVisibleTo(dock)

    dock.input.setPlainText("What does *Classic* mode do?")
    dock.send()
    (_, model, messages), = [c for c in fake.calls if isinstance(c, tuple) and c[0] == "chat"]
    assert model == "qwen3.5:4b" and messages[0]["role"] == "system"
    assert '"Classic" mode' in messages[0]["content"] and "# User guide" in messages[0]["content"]
    assert messages[-1] == {"role": "user", "content": "What does *Classic* mode do?"}
    assert dock.streaming and dock.send_button.text() == "Stop" and dock.input.toPlainText() == ""

    fake.chunk.emit("It makes ")
    fake.chunk.emit("collages.")
    fake.reply_done.emit("")
    text = dock.view.toPlainText()
    assert "What does *Classic* mode do?" in text and "It makes collages." in text
    assert not dock.streaming and dock.messages[-1] == {"role": "assistant", "content": "It makes collages."}

    dock.input.setPlainText("And Lenticular?")
    dock.send()
    sent = [c for c in fake.calls if isinstance(c, tuple) and c[0] == "chat"][-1][2]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]
    assert "docs/tutorials/lenticular.md" in sent[0]["content"]

    dock.release_gpu()
    assert not dock.streaming and ("unload", "qwen3.5:4b") in fake.calls and "cancel" in fake.calls
    assert dock.input.toPlainText() == "And Lenticular?"        # unanswered question is put back
    assert not dialogs


def test_chat_dock_reports_problems_and_explains_installation(app, dialogs, monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(ollama_client, "find_ollama", lambda: None)
    dock = ChatDock(client=fake)
    fake.models_ready.emit([], "Ollama is not running.")
    assert dock.state == "missing" and dock.setup_button.isVisibleTo(dock)
    dock.input.setPlainText("hi")
    dock.send()
    app.processEvents()
    assert [d.kind for d in dialogs] == ["chat", "chat"]       # offered once on opening, again when sending
    assert ollama_client.PULL_COMMAND in dialogs[0].commands

    monkeypatch.setattr(ollama_client, "find_ollama", lambda: "C:\\ollama.exe")
    fake.models_ready.emit([], "Ollama is not running.")
    assert dock.state == "stopped" and dock.start_button.isVisibleTo(dock)
    dock.send()
    assert len(dialogs) == 2 and "Start Ollama" in dock.problem.text()
    dock.start_ollama()
    assert "start" in fake.calls
    dock.shutdown()

    fake.models_ready.emit(["qwen3.5:4b"], "")
    dock.send()                                               # empty question: nothing happens
    dock.input.setPlainText("hello")
    dock.send()
    fake.reply_done.emit("The model qwen3.5:4b is not installed in Ollama.")
    assert dock.input.toPlainText() == "hello" and dock.messages == []
    assert "not installed" in dock.problem.text() and not dock.problem.isHidden()


def test_chat_dock_warns_about_old_llama3(app):
    fake = FakeClient()
    dock = ChatDock(client=fake)
    fake.models_ready.emit(["llama3:latest"], "")
    assert not dock.hint.isHidden() and ollama_client.RECOMMENDED_MODEL in dock.hint.text()


def test_chat_history_can_be_reopened_and_pinned_chats_persist(app, user_dir):
    fake = FakeClient()
    dock = ChatDock(client=fake)
    fake.models_ready.emit(["qwen3.5:4b"], "")
    assert dock.input.palette().color(QPalette.PlaceholderText).name() == "#bcb3cc"

    dock.input.setPlainText("First question")
    dock.send()
    fake.chunk.emit("First answer")
    fake.reply_done.emit("")
    first_id = dock.current_chat_id
    dock.new_chat()

    dock.input.setPlainText("Temporary question")
    dock.send()
    fake.chunk.emit("Temporary answer")
    fake.reply_done.emit("")
    assert dock.history_list.count() == 2
    first_item = next(dock.history_list.item(i) for i in range(dock.history_list.count())
                      if dock.history_list.item(i).data(Qt.UserRole) == first_id)
    dock.history_list.itemClicked.emit(first_item)
    assert dock.messages == [{"role": "user", "content": "First question"},
                             {"role": "assistant", "content": "First answer"}]

    dock.pin_button.click()
    stored = json.loads((user_dir / "assistant.json").read_text(encoding="utf-8"))["pinned_chats"]
    assert len(stored) == 1 and stored[0]["id"] == first_id

    reopened = ChatDock(client=FakeClient())
    assert reopened.history_list.count() == 1
    reopened.history_list.itemClicked.emit(reopened.history_list.item(0))
    assert reopened.messages == dock.messages
    assert reopened.pin_button.isChecked()
    reopened.pin_button.click()
    assert json.loads((user_dir / "assistant.json").read_text(encoding="utf-8"))["pinned_chats"] == []


def test_image_dock_makes_a_picture_and_adds_it_to_computation(app, dialogs, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QDialog, QSpinBox

    gen = tmp_path / "gen"
    monkeypatch.setenv("DISCHOLO_IMAGEGEN_DIR", str(gen))
    monkeypatch.setattr(imagegen.shutil, "which", lambda name: None)
    added, busy, runs, informed = [], [], [], []
    dock = ImageDock(is_busy=lambda: bool(busy), add_to_compute=lambda f, p=None, b=False: added.append((f, p, b))
                     or True, ring=lambda: (20.0, 50.0))
    started = []
    dock.started.connect(lambda: started.append(True))

    dock.prompt.setPlainText("a red fox")
    dock.generate()
    assert len(dialogs) == 1 and dialogs[0].kind == "image" and imagegen.MODEL_FILES[0][0] in dialogs[0].commands
    assert dock.task is None and not started

    (gen / "bin").mkdir(parents=True)
    (gen / "models").mkdir()
    (gen / "bin" / "sd-cli.exe").write_bytes(b"")
    for name, _, _ in imagegen.MODEL_FILES:
        (gen / "models" / name).write_bytes(b"")
    script = ("import sys, time\n"
              "for i in range(1, 5):\n"
              "    sys.stdout.write('  |====>   | %d/4 - 9.00it/s\\r' % i); sys.stdout.flush(); time.sleep(0.02)\n"
              "open(sys.argv[1], 'wb').write(" + repr(PNG_1X1) + ")\n"
              "print('1/1 images saved')\n")

    def stub(prompt, size, steps, seed, output, reference):
        if reference is not None:
            assert reference.is_file()
        runs.append((prompt, size, steps, seed, reference))
        return [sys.executable, "-c", script, str(output)]

    monkeypatch.setattr(imagegen, "build_command", stub)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: informed.append(a))
    dock.generate()
    assert dock.task is not None and started and not dock.generate_button.isEnabled()
    pump(app, lambda: dock.task is None)
    assert runs[0][:3] == ("a red fox", (512, 512), 4) and runs[0][3] >= 0
    assert dock.current is not None and dock.current.is_file() and dock.current.parent == imagegen.generated_dir()
    assert dock.progress.value() == 1000 and "Done" in dock.stage.text()
    assert dock.use_button.isEnabled() and not dock.preview.pixmap().isNull()
    assert runs[0][4] is None and not dock.adjust_button.isEnabled()

    dock.use_in_computation()
    assert added == [([str(dock.current)], None, False)]

    # A quarter is generated square, cut to the ring and placed in its quarter of the disc.
    dock.shape_box.setCurrentIndex(dock.shape_box.findData("top_right"))
    dock.generate()
    pump(app, lambda: dock.task is None)
    assert imagegen.GUIDE_HINT in runs[-1][0] and "a red fox" in runs[-1][0] and runs[-1][1] == (512, 512)
    reference = runs[-1][4]
    assert reference is not None and not reference.exists()
    assert dock.adjust_button.isEnabled()
    assert dock.current.is_file() and not list(imagegen.generated_dir().glob("*-raw.png"))

    def apply_framing(dialog):
        next(spin for spin in dialog.findChildren(QSpinBox) if spin.accessibleName() == "Scale").setValue(75)
        return QDialog.Accepted

    first_version = dock.current
    monkeypatch.setattr(QDialog, "exec", apply_framing)
    dock.adjust_button.click()
    assert first_version.is_file() and dock.current != first_version and dock.current.is_file()
    dock.use_in_computation()
    assert added[-1] == ([str(dock.current)], [imagegen.placement("top_right", 50.0)], False)
    dock.fill_box.setChecked(True)
    assert dock.shape_box.currentData() == "disc" and not dock.shape_box.isEnabled()
    dock.generate()
    pump(app, lambda: dock.task is None)
    assert imagegen.BACKGROUND_HINT in runs[-1][0] and runs[-1][4] is None
    assert not dock.adjust_button.isEnabled()
    dock.use_in_computation()
    assert added[-1][1:] == ([imagegen.placement("disc", 50.0)], True)
    dock.fill_box.setChecked(False)
    dock.shape_box.setCurrentIndex(0)
    del runs[1:]

    busy.append(True)                     # a computation is using the GPU
    dock.generate()
    assert dock.task is None and len(informed) == 1 and len(runs) == 1
    busy.clear()
    dock.seed.setValue(5)
    dock.generate()
    pump(app, lambda: dock.task is None)
    assert len(runs) == 2 and runs[1][3] == 5 and dock.current.name.endswith("-5.png")


def test_image_dock_failure_and_cancel(app, tmp_path, monkeypatch):
    monkeypatch.setenv("DISCHOLO_IMAGEGEN_DIR", str(tmp_path / "gen"))
    monkeypatch.setattr(imagegen, "missing", lambda: [])
    dock = ImageDock()
    fail = "import sys; print('[ERROR] out of memory'); sys.exit(3)"
    monkeypatch.setattr(imagegen, "build_command", lambda *a: [sys.executable, "-c", fail])
    dock.prompt.setPlainText("anything")
    dock.generate()
    pump(app, lambda: dock.task is None)
    assert "out of memory" in dock.stage.text() and dock.current is None and not dock.save_button.isEnabled()

    slow = "import time; time.sleep(30)"
    monkeypatch.setattr(imagegen, "build_command", lambda *a: [sys.executable, "-c", slow])
    dock.generate()
    assert dock.cancel_button.isEnabled()
    dock.release_gpu()                    # what starting a computation does
    pump(app, lambda: dock.task is None)
    assert dock.stage.text() == "Cancelled." and dock.generate_button.isEnabled()


def test_main_window_docks_start_hidden_and_toggle(app, dialogs, tmp_path, monkeypatch):
    monkeypatch.setenv("DISCHOLO_IMAGEGEN_DIR", str(tmp_path / "empty"))
    monkeypatch.setattr(ollama_client.OllamaClient, "list_models", lambda self: None)
    window = MainWindow(probe_on_start=False)
    window.setAttribute(Qt.WA_DontShowOnScreen)
    window.show()
    try:
        assert window.chat_dock.isHidden() and window.image_dock.isHidden()
        view = [a.menu() for a in window.menuBar().actions() if a.text() == "&View"][0]
        assert [a.text() for a in view.actions() if not a.isSeparator()][-2:] == ["Help chat", "Image generator"]
        wanted = QDockWidget.DockWidgetClosable | QDockWidget.DockWidgetFloatable | QDockWidget.DockWidgetMovable
        assert all(d.features() & wanted == wanted for d in (window.chat_dock, window.image_dock))

        window.image_dock.toggleViewAction().trigger()
        app.processEvents()
        assert window.image_dock.isVisible() and window.chat_dock.isHidden()
        assert [d.kind for d in dialogs] == ["image"]          # nothing installed: the window explains it
        buttons = window.ai_buttons
        assert window.menuBar().cornerWidget(Qt.TopRightCorner).findChildren(QPushButton) == list(buttons.values())
        assert set(buttons) == {"AI: Help chat", "AI: Image generator"} and buttons["AI: Image generator"].isChecked()
        buttons["AI: Help chat"].click()
        app.processEvents()
        assert window.chat_dock.isVisible()
        window.image_dock.close()
        app.processEvents()
        assert window.image_dock.isHidden() and not buttons["AI: Image generator"].isChecked()
        assert window.chat_dock.toggleViewAction().isChecked() and not window.image_dock.toggleViewAction().isChecked()
        title = window.compute.panel().title
        assert window._chat_context() == f'the "Computation" tab, "{title}" mode'
        window.tabs.setCurrentWidget(window.burn)
        assert window._chat_context() == 'the "Burning/Printing" tab'
    finally:
        window.close()


def test_computation_start_releases_the_gpu_and_pictures_can_be_added(app, tmp_path, monkeypatch):
    monkeypatch.setattr(ollama_client.OllamaClient, "list_models", lambda self: None)
    window = MainWindow(probe_on_start=False)
    window.setAttribute(Qt.WA_DontShowOnScreen)
    window.show()
    try:
        released = []
        window.chat_dock.release_gpu = lambda: released.append("chat")
        window.compute.work_started.disconnect()
        window.compute.work_started.connect(lambda: released.append("work"))
        window.compute.work_started.emit()
        assert released == ["work"]

        picture = tmp_path / "fox.png"
        picture.write_bytes(PNG_1X1)
        tab = window.compute
        next(b for b in tab.mode_group.buttons() if b.property("mode") == "classic").click()
        assert window._use_picture([str(picture)]) is True
        assert tab.panel().key == "classic" and window.tabs.currentWidget() is tab

        # a whole-disc background goes under the pictures already there, in the place it was made for
        place = imagegen.placement("disc", 58.0)
        assert window._use_picture([str(picture)], [place], True) is True
        images = tab.panel().images
        assert images.count() == 2 and images.item(1).data(Qt.UserRole + 1) != images.item(0).data(Qt.UserRole + 1)
        bottom = images.item(0).data(Qt.UserRole + 1)
        assert (bottom.x_mm, bottom.y_mm, bottom.width_mm, bottom.height_mm) == (0.0, 0.0, 116.0, 116.0)
    finally:
        window.close()


def test_generated_picture_uses_selected_editor(app, tmp_path, monkeypatch):
    notices = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args: notices.append(args[-1]))
    window = MainWindow(probe_on_start=False)
    try:
        picture = tmp_path / "generated.png"
        picture.write_bytes(PNG_1X1)
        tab = window.compute
        buttons = {b.property("mode"): b for b in tab.mode_group.buttons()}
        buttons["hologram"].click()
        panel = tab.panel()
        panel.effect.setCurrentIndex(panel.effect.findData("scene"))
        panel.scene_source.setCurrentIndex(panel.scene_source.findData("editor"))
        tab.previews.setCurrentWidget(panel.editor)

        assert window._use_picture([str(picture)])
        place = imagegen.placement("disc", 58.0)
        assert window._use_picture([str(picture)], [place], True)
        assert tab.panel() is panel and tab.previews.currentWidget() is panel.editor
        assert len(panel.editor.layers.photos) == 2 and panel.editor.layers.priority.isChecked()
        background = panel.editor.layers.photos[0][2]
        assert {key: getattr(background, key) for key in place} == place

        panel.effect.setCurrentIndex(panel.effect.findData("window"))
        assert not window._use_picture([str(picture)])
        assert notices and tab.panel() is panel and len(panel.editor.layers.photos) == 2

        buttons["color"].click()
        assert window._use_picture([str(picture)], [place])
        assert tab.panel().key == "color" and tab.panel()._files() == [str(picture)]
        assert tab.panels["classic"].images.count() == 0
    finally:
        window.close()


def test_shapes_cut_the_picture_to_the_disc_ring(app, tmp_path):
    from PySide6.QtGui import QColor, QImage

    assert imagegen.shaped_size("top", (768, 512)) == (768, 384)
    assert imagegen.shaped_size("left", (512, 512)) == (256, 512)
    assert imagegen.shaped_size("bottom_right", (512, 768)) == (768, 768)
    assert imagegen.shaped_size("rect", (512, 768)) == (512, 768)
    assert imagegen.placement("top", 50.0) == {"x_mm": 0.0, "y_mm": 25.0, "width_mm": 100.0, "height_mm": 50.0,
                                                "rotation_deg": 0.0}
    image = QImage(200, 100, QImage.Format_RGB32)
    image.fill(QColor("#ff0000"))
    cut = imagegen.render_shape(image, "top", 0.4)
    alpha = lambda x, y: cut.pixelColor(x, y).alpha()
    # the disc centre is the middle of the bottom edge; radius 100 px, hole 40 px
    assert alpha(100, 30) == 255 and alpha(30, 90) == 255          # in the ring
    assert alpha(100, 90) == 0 and alpha(3, 3) == 0 and alpha(196, 3) == 0   # hole and corners
    guide_path = tmp_path / "guide.png"
    assert imagegen.write_guide(guide_path, (200, 100), "top", 0.4)
    guide = QImage(str(guide_path))
    assert guide.pixelColor(100, 30).lightness() > 200
    assert all(100 < guide.pixelColor(x, 50).lightness() < 160 for x in (50, 150))
    for x, y in ((100, 90), (3, 3), (196, 3)):
        assert guide.pixelColor(x, y).lightness() < 50
    assert imagegen.build_command("a whale", (200, 100), 4, 7, tmp_path / "out.png", guide_path)[-2:] == [
        "--ref-image", str(guide_path)]

    image.setPixelColor(100, 80, QColor("#00ff00"))
    preview = imagegen.render_shape(image, "top", 0.4, preview=True)
    assert 0 < preview.pixelColor(100, 80).green() < 255
    moved = imagegen.render_shape(image, "top", 0.4, (0, -50, 100))
    assert moved.pixelColor(100, 30) == QColor("#00ff00")
    assert moved.pixelColor(100, 80).alpha() == 0
