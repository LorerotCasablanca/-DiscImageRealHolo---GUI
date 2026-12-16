"""The two optional side panels, a help chat (Ollama) and a text-to-image generator (stable-diffusion.cpp), and the
dialog that explains how to install what they need. Both panels are dock widgets: they can be resized, moved, floated
and hidden."""
import os
import random
import re
import shutil
import time
import uuid

from PySide6.QtCore import QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QGuiApplication, QImage, QPalette, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDockWidget, QFileDialog,
                               QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox,
                               QPlainTextEdit, QProgressBar,
                               QPushButton, QSpinBox, QTextBrowser, QVBoxLayout, QWidget)

from ..assistant import docs_context, imagegen, load_settings, ollama_client, save_settings
from ..eta import Eta
from ..tasks import WorkerTask
from .widgets import ImageView, StatusDot


class SetupDialog(QDialog):
    """Explains what has to be installed for a panel to work, with commands that can be copied."""

    def __init__(self, kind, missing=(), parent=None):
        super().__init__(parent)
        chat = kind == "chat"
        self.kind = kind
        self.commands = ollama_client.PULL_COMMAND if chat else imagegen.install_commands()
        self.page = ollama_client.OLLAMA_DOWNLOAD_URL if chat else imagegen.RELEASE_PAGE
        self.setWindowTitle("Install the help chat model" if chat else "Install the image generator")
        if chat:
            text = (f"<p><b>The help chat needs Ollama and a chat model.</b></p>"
                    "<p>It runs on this computer: your questions are not sent anywhere. These programs are not "
                    "included in the app because of their size.</p>"
                    f"<ol><li>Install Ollama from <a href='{ollama_client.OLLAMA_DOWNLOAD_URL}'>ollama.com/download</a> "
                    "and leave it running.</li>"
                    f"<li>Download the recommended model ({ollama_client.RECOMMENDED_MODEL}, 3.3 GB) by pasting this "
                    "in PowerShell:</li></ol>")
            after = (f"<p>{ollama_client.RECOMMENDED_MODEL} was tested with English and Italian questions about this "
                     "app. You can pick another installed model in the chat panel, but older ones such as llama3 "
                     "often answer in the wrong language or miss things the user guide says.</p>")
        else:
            text = ("<p><b>The image generator needs a program and three model files (about 5 GB).</b></p>"
                    "<p>Ollama cannot draw pictures on Windows, so this uses stable-diffusion.cpp with the "
                    "FLUX.2 klein 4B model. It runs on this computer, in English. Neither is included in the app "
                    "because of their size.</p>"
                    "<p>Paste this in PowerShell. It downloads everything into "
                    f"<code>{imagegen.imagegen_dir()}</code>:</p>")
            after = ("<p>On a 6 GB graphics card a 512 x 512 picture takes about 10 to 30 seconds. The generator "
                     "uses the same GPU as the computation, so generate pictures before computing, not during.</p>")
        layout = QVBoxLayout(self)
        intro = QLabel(text)
        intro.setWordWrap(True)
        intro.setTextFormat(Qt.RichText)
        intro.setOpenExternalLinks(True)
        layout.addWidget(intro)
        box = QPlainTextEdit(self.commands)
        box.setReadOnly(True)
        box.setFont(QFont("Consolas", 9))
        box.setLineWrapMode(QPlainTextEdit.NoWrap)
        box.setFixedHeight(32 if chat else 150)
        box.setAccessibleName("Install commands")
        layout.addWidget(box)
        note = QLabel(after)
        note.setWordWrap(True)
        layout.addWidget(note)
        if missing:
            todo = QLabel("Still missing: " + "; ".join(missing))
            todo.setObjectName("studioWarning")
            todo.setWordWrap(True)
            layout.addWidget(todo)
        row = QHBoxLayout()
        copy = QPushButton("Copy commands")
        copy.clicked.connect(self.copy)
        page = QPushButton("Open download page")
        page.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(self.page)))
        row.addWidget(copy)
        row.addWidget(page)
        if not chat:
            folder = QPushButton("Open install folder")
            folder.clicked.connect(self._open_folder)
            row.addWidget(folder)
        row.addStretch(1)
        close = QPushButton("Close")
        close.setDefault(True)
        close.clicked.connect(self.accept)
        row.addWidget(close)
        layout.addLayout(row)
        self.resize(640, 0)

    def copy(self):
        QGuiApplication.clipboard().setText(self.commands)

    def _open_folder(self):
        folder = imagegen.imagegen_dir()
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


class _Input(QPlainTextEdit):
    submitted = Signal()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter) and not e.modifiers() & Qt.ShiftModifier:
            self.submitted.emit()
            return
        super().keyPressEvent(e)


_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]<>()#+\-.!|~])")


def _plain_markdown(text):
    """The user's own text, shown as typed: no markdown formatting, line breaks kept."""
    return _MD_SPECIAL.sub(r"\\\1", text).replace("\n", "  \n")


def _set_placeholder_color(widget):
    palette = widget.palette()
    palette.setColor(QPalette.PlaceholderText, QColor("#bcb3cc"))
    widget.setPalette(palette)


class ChatDock(QDockWidget):
    """Questions about the app, answered by a local Ollama model from the user guide."""

    def __init__(self, context=None, client=None, parent=None):
        super().__init__("Help chat", parent)
        self.setObjectName("chatDock")
        self.context = context or (lambda: "")
        self.client = client or ollama_client.OllamaClient(parent=self)
        self.client.models_ready.connect(self._models)
        self.client.chunk.connect(self._chunk)
        self.client.reply_done.connect(self._reply_done)
        self.chats = self._load_pinned_chats()
        self.messages = []
        self.current_chat_id = None
        self.models = []
        self.ready = False
        self.state = "checking"
        self.streaming = False
        self._reply = ""
        self._model_used = None
        self._offer = True            # explain the installation once, the first time the panel opens without it
        self._start_tries = 0
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(80)
        self._render_timer.timeout.connect(self._render)
        self._start_timer = QTimer(self)
        self._start_timer.timeout.connect(self._poll_start)

        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(8, 6, 8, 8)
        self.status = StatusDot("Checking Ollama...", "pending")
        lay.addWidget(self.status)
        row = QHBoxLayout()
        row.addWidget(QLabel("Model"))
        self.model_box = QComboBox()
        self.model_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.model_box.setMinimumContentsLength(10)
        self.model_box.setAccessibleName("Chat model")
        self.model_box.activated.connect(self._model_chosen)
        row.addWidget(self.model_box, 1)
        self.refresh_button = QPushButton("Check again")
        self.refresh_button.clicked.connect(self.refresh)
        row.addWidget(self.refresh_button)
        lay.addLayout(row)
        row = QHBoxLayout()
        self.history_label = QLabel("Recent chats")
        row.addWidget(self.history_label)
        row.addStretch(1)
        self.pin_button = QPushButton("\U0001f4cc")
        self.pin_button.setCheckable(True)
        self.pin_button.setFixedWidth(40)
        self.pin_button.setAccessibleName("Pin chat")
        self.pin_button.setToolTip("Keep this chat after closing the app")
        self.pin_button.clicked.connect(self._toggle_pin)
        row.addWidget(self.pin_button)
        lay.addLayout(row)
        self.history_list = QListWidget()
        self.history_list.setAccessibleName("Chat history")
        self.history_list.setMaximumHeight(104)
        self.history_list.itemClicked.connect(self._select_chat)
        lay.addWidget(self.history_list)
        row = QHBoxLayout()
        self.start_button = QPushButton("Start Ollama")
        self.start_button.clicked.connect(self.start_ollama)
        self.setup_button = QPushButton("How to install...")
        self.setup_button.clicked.connect(self._show_setup)
        row.addWidget(self.start_button)
        row.addWidget(self.setup_button)
        row.addStretch(1)
        lay.addLayout(row)
        self.hint = QLabel()
        self.hint.setObjectName("studioWarning")
        self.hint.setWordWrap(True)
        self.hint.hide()
        lay.addWidget(self.hint)
        self.view = QTextBrowser()
        self.view.setOpenExternalLinks(True)
        self.view.setAccessibleName("Conversation")
        self.view.document().setDocumentMargin(8)
        _set_placeholder_color(self.view)
        self.view.setPlaceholderText(
            "Ask how the app works, in English or Italian.\n\n"
            "How do I burn a hologram to a DVD-R?\n"
            "Posso usare una GPU AMD per il calcolo?\n"
            "What does the Classic mode do?")
        lay.addWidget(self.view, 1)
        self.note = QLabel("Answers come from the user guide. A small local model can still be wrong: check "
                           "important steps there.")
        self.note.setObjectName("studioHint")
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        self.problem = QLabel()
        self.problem.setObjectName("studioProblem")
        self.problem.setWordWrap(True)
        self.problem.hide()
        lay.addWidget(self.problem)
        self.input = _Input()
        self.input.setFixedHeight(64)
        self.input.setAccessibleName("Your question")
        _set_placeholder_color(self.input)
        self.input.setPlaceholderText("Type your question. Enter sends, Shift+Enter starts a new line.")
        self.input.submitted.connect(self.send)
        lay.addWidget(self.input)
        row = QHBoxLayout()
        self.send_button = QPushButton("Send")
        self.send_button.clicked.connect(self._send_or_stop)
        self.clear_button = QPushButton("New chat")
        self.clear_button.clicked.connect(self.new_chat)
        row.addWidget(self.send_button)
        row.addWidget(self.clear_button)
        row.addStretch(1)
        lay.addLayout(row)
        self.setWidget(body)
        self.setMinimumWidth(300)
        self._refresh_history()
        self._show_state("pending", "Checking Ollama...", start=False, install=False)
        self.visibilityChanged.connect(self._visibility)

    # -- readiness
    def _visibility(self, visible):
        if visible:
            self.refresh()

    def refresh(self):
        self.client.list_models()

    def _show_state(self, level, text, start, install):
        self.status.set(level, text)
        self.start_button.setVisible(start)
        self.setup_button.setVisible(install)

    def _models(self, names, error):
        names = [n for n in names if "embed" not in n.lower()]
        if error and self._start_timer.isActive() and self._start_tries < 20:
            return                      # Ollama was just launched and is still starting
        self._start_timer.stop()
        self.models = names
        self.ready = False
        if error:
            installed = ollama_client.find_ollama() is not None
            remote = bool(os.environ.get("OLLAMA_HOST"))
            if not installed and not remote:
                self.state = "missing"
                self._show_state("block", "Ollama is not installed on this computer.", False, True)
            else:
                self.state = "stopped"
                self._show_state("warn", error if "Ollama" in error else f"Ollama: {error}", installed, True)
        elif not names:
            self.state = "no_model"
            self._show_state("warn", "Ollama is running but has no chat model yet.", False, True)
        else:
            self.state = "ready"
            self.ready = True
            self._fill_models()
            self._show_state("ok", "Ready. Answers are generated on this computer.", False, False)
        self.model_box.setEnabled(self.ready)
        if not self.ready:
            self.model_box.clear()
            self.hint.hide()
        if self._offer and self.state in ("missing", "no_model"):
            self._offer = False
            QTimer.singleShot(0, self._show_setup)

    def _fill_models(self):
        saved = load_settings().get("chat_model")
        choice = ollama_client.pick_model(self.models, saved if saved else self.model_box.currentText())
        self.model_box.blockSignals(True)
        self.model_box.clear()
        self.model_box.addItems(self.models)
        self.model_box.setCurrentText(choice)
        self.model_box.blockSignals(False)
        self._update_hint()

    def _model_chosen(self, _index):
        error = save_settings(chat_model=self.model_box.currentText())
        if error:
            self._say_problem(f"Could not save settings: {error}")
        self._update_hint()

    def _update_hint(self):
        name = self.model_box.currentText()
        better = ollama_client.RECOMMENDED_MODEL in self.models
        if ollama_client.is_weak(name) and not better:
            self.hint.setText(f"{name} often answers in the wrong language and misses things in the guide. "
                              f"Installing {ollama_client.RECOMMENDED_MODEL} gives much better answers.")
            self.hint.show()
        else:
            self.hint.hide()

    def start_ollama(self):
        error = self.client.start_server()
        if error:
            self.status.set("block", error)
            return
        self.status.set("busy", "Starting Ollama...")
        self.start_button.hide()
        self._start_tries = 0
        self._start_timer.start(1500)

    def _poll_start(self):
        self._start_tries += 1
        self.client.list_models()

    def _show_setup(self):
        problems = [self.status.label.text()] if not self.ready else []
        SetupDialog("chat", problems, self).exec()
        self.refresh()

    # -- conversation
    def _send_or_stop(self):
        self.stop() if self.streaming else self.send()

    def _load_pinned_chats(self):
        stored = load_settings().get("pinned_chats", [])
        chats = []
        if not isinstance(stored, list):
            return chats
        for entry in stored:
            if not isinstance(entry, dict) or not isinstance(entry.get("messages"), list):
                continue
            messages = [m for m in entry["messages"]
                        if isinstance(m, dict) and m.get("role") in ("user", "assistant")
                        and isinstance(m.get("content"), str)]
            if not messages:
                continue
            title = entry.get("title")
            first = next((m["content"] for m in messages if m["role"] == "user"), "Pinned chat")
            chats.append({"id": str(entry.get("id") or uuid.uuid4().hex),
                          "title": str(title or self._chat_title(first)),
                          "messages": messages, "pinned": True})
        return chats

    @staticmethod
    def _chat_title(text):
        title = " ".join(text.split())
        return title if len(title) <= 64 else title[:61] + "..."

    def _current_chat(self):
        return next((chat for chat in self.chats if chat["id"] == self.current_chat_id), None)

    def _refresh_history(self):
        self.history_list.blockSignals(True)
        self.history_list.clear()
        selected = None
        for chat in self.chats:
            prefix = "\U0001f4cc " if chat["pinned"] else ""
            item = QListWidgetItem(prefix + chat["title"])
            item.setData(Qt.UserRole, chat["id"])
            item.setToolTip(chat["title"])
            self.history_list.addItem(item)
            if chat["id"] == self.current_chat_id:
                selected = item
        if selected:
            self.history_list.setCurrentItem(selected)
        self.history_list.blockSignals(False)
        visible = bool(self.chats)
        self.history_label.setVisible(visible)
        self.history_list.setVisible(visible)
        self.pin_button.setVisible(visible)
        chat = self._current_chat()
        self.pin_button.blockSignals(True)
        self.pin_button.setEnabled(chat is not None)
        self.pin_button.setChecked(bool(chat and chat["pinned"]))
        self.pin_button.blockSignals(False)

    def _select_chat(self, item):
        if self.streaming:
            self._refresh_history()
            return
        chat_id = item.data(Qt.UserRole)
        chat = next((entry for entry in self.chats if entry["id"] == chat_id), None)
        if chat is None:
            return
        self.current_chat_id = chat["id"]
        self.messages = chat["messages"]
        self.problem.hide()
        self._refresh_history()
        self._render(force=True)

    def _toggle_pin(self, pinned):
        chat = self._current_chat()
        if chat is None:
            self._refresh_history()
            return
        previous = chat["pinned"]
        chat["pinned"] = bool(pinned)
        if not self._save_pinned_chats():
            chat["pinned"] = previous
        self._refresh_history()

    def _save_pinned_chats(self):
        pinned = [{"id": c["id"], "title": c["title"], "messages": c["messages"]}
                  for c in self.chats if c["pinned"]]
        error = save_settings(pinned_chats=pinned)
        if error:
            self._say_problem(f"Could not save pinned chats: {error}")
            return False
        return True

    def new_chat(self):
        if self.streaming:
            return
        self.current_chat_id = None
        self.messages = []
        self.input.clear()
        self.problem.hide()
        self._refresh_history()
        self._render(force=True)

    def clear(self):
        self.new_chat()

    def send(self):
        if self.streaming:
            return
        if not self.ready:
            if self.state == "checking":
                self._say_problem("Still checking Ollama. Try again in a moment.")
            elif self.state == "stopped" and self.start_button.isVisibleTo(self):
                self._say_problem("Ollama is installed but not running. Press \"Start Ollama\" first.")
            else:
                self._show_setup()
            return
        text = self.input.toPlainText().strip()
        if not text:
            return
        self.problem.hide()
        self.input.clear()
        if self.current_chat_id is None:
            chat = {"id": uuid.uuid4().hex, "title": self._chat_title(text),
                    "messages": self.messages, "pinned": False}
            self.chats.insert(0, chat)
            self.current_chat_id = chat["id"]
        else:
            chat = self._current_chat()
            if chat is not None:
                self.chats.remove(chat)
                self.chats.insert(0, chat)
        self.messages.append({"role": "user", "content": text})
        self._refresh_history()
        self._save_pinned_chats()
        asked = [m["content"] for m in self.messages if m["role"] == "user"][-2:]
        system = docs_context.system_prompt(" ".join(asked), self.context())
        self._model_used = self.model_box.currentText()
        self._reply = ""
        self._set_streaming(True)
        self._render(force=True)
        self.client.chat(self._model_used,
                         [{"role": "system", "content": system}] + docs_context.trim_history(self.messages))

    def _set_streaming(self, on):
        self.streaming = on
        self.send_button.setText("Stop" if on else "Send")
        self.clear_button.setEnabled(not on)

    def _chunk(self, text):
        if not self.streaming:
            return
        self._reply += text
        if not self._render_timer.isActive():
            self._render_timer.start()

    def _reply_done(self, error):
        if not self.streaming:
            return
        self._set_streaming(False)
        self._render_timer.stop()
        reply = self._reply.strip()
        if error:
            if reply:
                self.messages.append({"role": "assistant", "content": reply + "\n\n*(the answer was interrupted)*"})
            else:
                self._take_back_question()
            self._say_problem(error)
            self.refresh()
        else:
            self.messages.append({"role": "assistant", "content": reply or "*(no answer; try rephrasing)*"})
        self._save_pinned_chats()
        self._reply = ""
        self._render(force=True)

    def _take_back_question(self):
        """The question got no answer: put it back in the box so it can be sent again."""
        if self.messages and self.messages[-1]["role"] == "user":
            if not self.input.toPlainText():
                self.input.setPlainText(self.messages[-1]["content"])
            self.messages.pop()
            self._save_pinned_chats()

    def _say_problem(self, text):
        self.problem.setText(text)
        self.problem.show()

    def stop(self):
        if not self.streaming:
            return
        self.client.cancel()
        self._set_streaming(False)
        self._render_timer.stop()
        reply = self._reply.strip()
        if reply:
            self.messages.append({"role": "assistant", "content": reply + "\n\n*(stopped)*"})
        else:
            self._take_back_question()
        self._save_pinned_chats()
        self._reply = ""
        self._render(force=True)

    def _markdown(self):
        blocks = [f"**You**  \n{_plain_markdown(m['content'])}" if m["role"] == "user"
                  else f"**Assistant**  \n{m['content']}" for m in self.messages]
        if self.streaming:
            blocks.append(f"**Assistant**  \n{self._reply or '*thinking...*'}")
        return "\n\n".join(blocks)

    def _render(self, force=False):
        bar = self.view.verticalScrollBar()
        follow = force or bar.value() >= bar.maximum() - 8
        self.view.setMarkdown(self._markdown())
        if follow:
            bar.setValue(bar.maximum())

    # -- GPU and shutdown
    def release_gpu(self):
        """A computation or a picture is about to need the GPU: stop answering and unload the chat model."""
        if self.streaming:
            self.stop()
        if self._model_used:
            self.client.unload(self._model_used)
            self._model_used = None

    def shutdown(self):
        self._start_timer.stop()
        self.release_gpu()
        self.client.cancel()


class ImageDock(QDockWidget):
    """Turns an English description into a picture with the local text-to-image model."""
    started = Signal()                # the generator is about to use the GPU

    def __init__(self, is_busy=None, add_to_compute=None, ring=None, parent=None):
        super().__init__("Image generator", parent)
        self.setObjectName("imageDock")
        self.is_busy = is_busy or (lambda: False)
        self.add_to_compute = add_to_compute
        self.ring = ring or (lambda: (24.0, 58.0))
        self.task = None
        self.current = None
        self.current_layout = ("rect", False)
        self.original = None
        self.inner_ratio = 0
        self.framing = (0, 0, 100)
        self._errors = []
        self._clock = None
        self._offer = True

        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(8, 6, 8, 8)
        row = QHBoxLayout()
        self.status = StatusDot("Checking the generator...", "pending")
        row.addWidget(self.status, 1)
        self.setup_button = QPushButton("How to install...")
        self.setup_button.clicked.connect(self._show_setup)
        row.addWidget(self.setup_button, 0, Qt.AlignTop)
        lay.addLayout(row)
        self.prompt = QPlainTextEdit()
        self.prompt.setFixedHeight(72)
        self.prompt.setAccessibleName("Picture description")
        _set_placeholder_color(self.prompt)
        self.prompt.setPlaceholderText("Describe the picture in English, for example: a red fox in the snow, "
                                       "soft morning light, detailed photo")
        lay.addWidget(self.prompt)
        row = QGridLayout()
        row.addWidget(QLabel("Size"), 0, 0)
        self.size_box = QComboBox()
        labels = {(512, 512): "512 x 512 (fastest)", (768, 512): "768 x 512 wide", (512, 768): "512 x 768 tall",
                  (768, 768): "768 x 768", (1024, 1024): "1024 x 1024 (slow)"}
        for size in imagegen.SIZES:
            self.size_box.addItem(labels[size], size)
        self.size_box.setAccessibleName("Picture size")
        row.addWidget(self.size_box, 0, 1, 1, 3)
        row.addWidget(QLabel("Steps"), 1, 0)
        self.steps = QSpinBox()
        self.steps.setRange(1, 20)
        self.steps.setValue(imagegen.DEFAULT_STEPS)
        self.steps.setToolTip("More steps rarely help this model: 4 is its normal setting.")
        row.addWidget(self.steps, 1, 1)
        row.addWidget(QLabel("Seed"), 1, 2)
        self.seed = QSpinBox()
        self.seed.setRange(-1, 2147483647)
        self.seed.setValue(-1)
        self.seed.setSpecialValueText("Random")
        self.seed.setToolTip("The same seed and description give the same picture.")
        row.addWidget(self.seed, 1, 3)
        row.setColumnStretch(1, 1)
        row.setColumnStretch(3, 1)
        row.addWidget(QLabel("Shape"), 2, 0)
        self.shape_box = QComboBox()
        for key, (label, _) in imagegen.SHAPES.items():
            self.shape_box.addItem(label, key)
        self.shape_box.setAccessibleName("Shape on the disc")
        self.shape_box.setToolTip("Guide generation with the writable ring, then make the hole and outer corners "
                                  "transparent. Use Adjust framing if the model puts details across the edge.")
        row.addWidget(self.shape_box, 2, 1, 1, 3)
        self.fill_box = QCheckBox("Fill empty spaces")
        self.fill_box.setToolTip("Make a background for the whole disc. Use in Computation puts it under every other "
                                 "picture, so it shows only where nothing else is drawn; in a mixed hologram it also "
                                 "turns on 'Give hologram priority'.")
        self.fill_box.toggled.connect(self._fill_toggled)
        row.addWidget(self.fill_box, 3, 0, 1, 4)
        lay.addLayout(row)
        row = QHBoxLayout()
        self.generate_button = QPushButton("Generate")
        self.generate_button.setObjectName("compute")
        self.generate_button.clicked.connect(self.generate)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel)
        self.cancel_button.setEnabled(False)
        row.addWidget(self.generate_button)
        row.addWidget(self.cancel_button)
        row.addStretch(1)
        lay.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.eta = Eta(min_seconds=6.0)
        self._eta_timer = QTimer(self)
        self._eta_timer.timeout.connect(self._show_eta)
        lay.addWidget(self.progress)
        self.stage = QLabel("Describe a picture and press Generate.")
        self.stage.setWordWrap(True)
        self.stage.setObjectName("studioHint")
        lay.addWidget(self.stage)
        self.preview = ImageView("The picture appears here")
        self.preview.setMinimumSize(160, 160)
        lay.addWidget(self.preview, 1)
        row = QGridLayout()
        self.save_button = QPushButton("Save as...")
        self.save_button.clicked.connect(self.save_as)
        self.copy_button = QPushButton("Copy")
        self.copy_button.clicked.connect(self.copy)
        self.use_button = QPushButton("Use in Computation")
        self.use_button.setToolTip("Adds the picture to the selected editor in the Computation tab.")
        self.use_button.clicked.connect(self.use_in_computation)
        self.folder_button = QPushButton("Folder")
        self.folder_button.clicked.connect(self.open_folder)
        self.adjust_button = QPushButton("Adjust framing...")
        self.adjust_button.clicked.connect(self.adjust_framing)
        for i, b in enumerate((self.save_button, self.copy_button, self.use_button, self.folder_button,
                               self.adjust_button)):
            row.addWidget(b, i // 2, i % 2)
        lay.addLayout(row)
        note = QLabel("Uses the GPU: generate pictures before a computation, not during one.")
        note.setObjectName("studioHint")
        note.setWordWrap(True)
        lay.addWidget(note)
        self.setWidget(body)
        self.setMinimumWidth(300)
        self._set_picture(None)
        self.visibilityChanged.connect(self._visibility)

    # -- readiness
    def _visibility(self, visible):
        if visible:
            self.check()

    def check(self):
        """Look for the installed files; the first time something is missing, explain how to install it."""
        missing = imagegen.missing()
        if missing:
            self.status.set("warn", "Not installed yet: " + ", ".join(missing))
            self.setup_button.show()
            if self._offer:
                self._offer = False
                QTimer.singleShot(0, self._show_setup)
        else:
            self.status.set("ok", "Ready. FLUX.2 klein 4B runs on this computer.")
            self.setup_button.hide()
        return not missing

    def _show_setup(self):
        SetupDialog("image", imagegen.missing(), self).exec()
        self.check()

    # -- generating
    def generate(self):
        if self.task is not None:
            return
        if imagegen.missing():
            self._show_setup()
            return
        prompt = " ".join(self.prompt.toPlainText().split())
        if not prompt:
            self.stage.setText("Describe the picture first.")
            self.prompt.setFocus()
            return
        if self.is_busy():
            QMessageBox.information(self, "Computation running",
                                    "A computation is using the GPU. Generate pictures when it has finished.")
            return
        seed = self.seed.value()
        if seed < 0:
            seed = random.randrange(2 ** 31)
        out = imagegen.new_output(seed)
        background = self.fill_box.isChecked()
        shape = self.shape_box.currentData()
        layout = (shape, background, self.ring())
        raw = out if shape == "rect" else out.with_name(out.stem + "-raw.png")
        size = imagegen.shaped_size(shape, self.size_box.currentData())
        guide = None
        if shape != "rect" and not background:
            inner, outer = layout[2]
            guide = out.with_name(out.stem + "-guide.png")
            if not imagegen.write_guide(guide, size, shape, inner / outer):
                self.stage.setText("The disc layout guide could not be saved.")
                return
        command = imagegen.build_command(imagegen.shaped_prompt(prompt, shape, background),
                                         size, self.steps.value(), seed, raw, guide)
        self._errors = []
        self.started.emit()
        task = WorkerTask(command, cwd=out.parent, line_hook=imagegen.parse_progress, split_cr=True, parent=self)
        task.progress.connect(self._progress)
        task.log.connect(self._log)
        task.finished.connect(lambda status, msg: self._done(status, msg, out, raw, layout, guide))
        self.task = task
        self._clock = time.monotonic()
        self.progress.setValue(0)
        self.progress.setFormat("%p%")
        self.eta.reset()
        self._eta_timer.start(1000)
        self.stage.setText("Starting...")
        self.generate_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.adjust_button.setEnabled(False)
        task.start()

    def _progress(self, fraction, text):
        self.progress.setValue(int(max(0.0, fraction) * 1000))
        self.eta.update(fraction)
        self._show_eta()
        if text:
            self.stage.setText(text)

    def _show_eta(self):
        left = self.eta.text() if self.task is not None else ""
        self.progress.setFormat(f"%p%  \u00b7  {left}" if left else "%p%")

    def _log(self, line):
        if "|" not in line and not line.startswith("> "):
            self._errors = (self._errors + [line.strip()])[-4:]

    def _done(self, status, message, out, raw, layout, guide):
        self.task = None
        self._eta_timer.stop()
        self.progress.setFormat("%p%")
        self.generate_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        shape, background, (inner, outer) = layout
        original = None
        clip_error = False
        if status == "done" and raw != out:
            original = QImage(str(raw))
            if original.isNull() or not imagegen.render_shape(original, shape, inner / outer).save(str(out), "PNG"):
                clip_error = True
                status, message = "error", "The picture could not be cut to the disc shape."
        if raw != out:
            raw.unlink(missing_ok=True)
        if guide is not None:
            guide.unlink(missing_ok=True)
        if status == "done" and out.is_file():
            self.progress.setValue(1000)
            self.current_layout = (shape, background)
            self.original = None if background else original
            self.inner_ratio = inner / outer
            self.framing = (0, 0, 100)
            self._set_picture(out)
            self.stage.setText(f"Done in {time.monotonic() - self._clock:.0f} s. Saved as {out.name} in the "
                               "generated pictures folder.")
        elif status == "cancelled":
            self.progress.setValue(0)
            self.stage.setText("Cancelled.")
        else:
            self.progress.setValue(0)
            detail = message if clip_error else "\n".join(self._errors[-3:]) or message
            self.stage.setText(f"The picture could not be made. {detail}\nIf the GPU memory is full, close other "
                               "programs that use it, or choose 512 x 512.")
        self.adjust_button.setEnabled(self.original is not None)

    def cancel(self):
        if self.task is not None:
            self.task.cancel()

    def release_gpu(self):
        """A computation is starting: give it the GPU."""
        if self.task is not None:
            self.task.cancel()

    def shutdown(self):
        self.cancel()

    # -- the result
    def adjust_framing(self):
        if self.original is None or self.task is not None:
            return
        shape, _ = self.current_layout
        dialog = QDialog(self)
        dialog.setWindowTitle("Adjust disc framing")
        dialog.resize(560, 440)
        lay = QVBoxLayout(dialog)
        note = QLabel("Move or scale the original behind the disc shape. Dimmed areas will be cut away.")
        note.setWordWrap(True)
        lay.addWidget(note)
        preview = ImageView("Disc framing")
        preview.setMinimumSize(320, 220)
        lay.addWidget(preview, 1)
        row = QHBoxLayout()
        controls = []
        for label, limits, value in zip(("Horizontal", "Vertical", "Scale"), ((-100, 100), (-100, 100), (25, 200)),
                                        self.framing):
            spin = QSpinBox()
            spin.setRange(*limits)
            spin.setSuffix("%")
            spin.setValue(value)
            spin.setAccessibleName(label)
            row.addWidget(QLabel(label))
            row.addWidget(spin)
            controls.append(spin)
        lay.addLayout(row)

        def framing():
            return tuple(spin.value() for spin in controls)

        def refresh():
            image = imagegen.render_shape(self.original, shape, self.inner_ratio, framing(), preview=True)
            preview.set_pixmap(QPixmap.fromImage(image))

        for spin in controls:
            spin.valueChanged.connect(refresh)
        refresh()
        buttons = QDialogButtonBox(QDialogButtonBox.Apply | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Apply).clicked.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        lay.addWidget(buttons)
        if dialog.exec() != QDialog.Accepted or framing() == self.framing:
            return
        out = self.current.with_name(f"adjusted-{uuid.uuid4().hex[:8]}.png")
        if not imagegen.render_shape(self.original, shape, self.inner_ratio, framing()).save(str(out), "PNG"):
            self.stage.setText("The adjusted picture could not be saved.")
            return
        self.framing = framing()
        self._set_picture(out)
        self.stage.setText(f"Framing applied. Saved as {out.name}.")

    def _set_picture(self, path):
        self.current = path
        self.preview.set_path(path)
        for b in (self.save_button, self.copy_button, self.use_button, self.folder_button):
            b.setEnabled(path is not None)
        self.folder_button.setEnabled(True)

    def save_as(self):
        if self.current is None:
            return
        name, _ = QFileDialog.getSaveFileName(self, "Save picture", self.current.name, "PNG picture (*.png)")
        if name:
            shutil.copyfile(self.current, name)

    def copy(self):
        if self.current is not None:
            QGuiApplication.clipboard().setPixmap(QPixmap(str(self.current)))

    def use_in_computation(self):
        if self.current is None or self.add_to_compute is None:
            return
        shape, background = self.current_layout
        placements = None if shape == "rect" else [imagegen.placement(shape, self.ring()[1])]
        if self.add_to_compute([str(self.current)], placements, background):
            self.stage.setText("Added to the selected Computation editor.")
        else:
            self.stage.setText("The picture was not added to the selected editor.")

    def _fill_toggled(self, on):
        if on:
            self.shape_box.setCurrentIndex(self.shape_box.findData("disc"))
        self.shape_box.setEnabled(not on)

    def open_folder(self):
        folder = imagegen.generated_dir()
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
