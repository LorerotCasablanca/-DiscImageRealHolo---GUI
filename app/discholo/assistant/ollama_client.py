"""A small client for the local Ollama server: plain HTTP to this computer, streamed in a background thread."""
import json
import os
import shutil
import socket
import subprocess
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from .docs_context import CONTEXT_TOKENS

RECOMMENDED_MODEL = "qwen3.5:4b"
PULL_COMMAND = f"ollama pull {RECOMMENDED_MODEL}"
OLLAMA_DOWNLOAD_URL = "https://ollama.com/download"
# Best first. Older Llama 3 answers Italian questions in English and often claims the documentation is silent.
PREFERRED = ("qwen3.5:4b", "qwen3.5", "gemma4", "qwen3", "llama3.1", "gemma3", "llama3.2", "mistral")
WEAK = ("llama3", "llama2")


def base_url():
    """The server address from OLLAMA_HOST (as the Ollama tools read it), else http://127.0.0.1:11434."""
    host = os.environ.get("OLLAMA_HOST", "").strip() or "127.0.0.1:11434"
    if "://" not in host:
        host = "http://" + host
    parts = urllib.parse.urlsplit(host)
    name = parts.hostname or "127.0.0.1"
    if name in ("0.0.0.0", "::"):
        name = "127.0.0.1"
    return f"{parts.scheme}://{name}:{parts.port or 11434}"


def find_ollama():
    """Path of ollama.exe, or None when Ollama is not installed."""
    found = shutil.which("ollama")
    if found:
        return found
    for var, sub in (("LOCALAPPDATA", r"Programs\Ollama"), ("ProgramFiles", "Ollama")):
        base = os.environ.get(var)
        if base and (Path(base) / sub / "ollama.exe").is_file():
            return str(Path(base) / sub / "ollama.exe")
    return None


def pick_model(installed, saved=None):
    """The model to select: the saved choice if still installed, else the best installed by PREFERRED."""
    if saved in installed:
        return saved
    for wanted in PREFERRED:
        for name in installed:
            if name == wanted or name.startswith(wanted + ":") or (":" in wanted and name.startswith(wanted)):
                return name
    return installed[0] if installed else None


def is_weak(model):
    name = (model or "").lower()
    return any(name == w or name.startswith(w + ":") for w in WEAK)


def _friendly(error, model=""):
    if isinstance(error, urllib.error.HTTPError):
        try:
            detail = json.loads(error.read().decode("utf-8", "replace")).get("error", "")
        except (ValueError, OSError, AttributeError):
            detail = ""
        if error.code == 404 and model:
            return f"The model {model} is not installed in Ollama."
        return detail or f"Ollama answered HTTP {error.code}."
    reason = getattr(error, "reason", error)
    if isinstance(reason, (socket.timeout, TimeoutError)):
        return "Ollama did not answer in time. Try again in a moment."
    if isinstance(reason, (ConnectionError, OSError)):
        return "Ollama is not running."
    return str(error) or error.__class__.__name__


class OllamaClient(QObject):
    models_ready = Signal(list, str)    # installed model names, error text ("" when the server answered)
    chunk = Signal(str)                 # a piece of the reply
    reply_done = Signal(str)            # "" when the reply is complete, else the error

    def __init__(self, url=None, parent=None):
        super().__init__(parent)
        self.url = url or base_url()
        self._generation = 0
        self._response = None
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never through a proxy

    # -- helpers
    def _emit(self, signal, *args):
        try:
            signal.emit(*args)
        except RuntimeError:       # the window closed while a thread was still running
            pass

    def _request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        return urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})

    def _spawn(self, target, *args):
        threading.Thread(target=target, args=args, daemon=True).start()

    # -- installed models
    def list_models(self):
        self._spawn(self._list)

    def _list(self):
        try:
            with self._opener.open(self._request("/api/tags"), timeout=4) as resp:
                names = [m.get("name", "") for m in json.load(resp).get("models", []) if m.get("name")]
        except Exception as e:
            self._emit(self.models_ready, [], _friendly(e))
            return
        self._emit(self.models_ready, sorted(names), "")

    # -- chat
    def chat(self, model, messages, keep_alive="3m"):
        """Stream the reply to `messages` ([{role, content}]) through `chunk`, then `reply_done`."""
        self._generation += 1
        body = {"model": model, "messages": messages, "stream": True, "think": False, "keep_alive": keep_alive,
                "options": {"num_ctx": CONTEXT_TOKENS, "temperature": 0.2}}
        self._spawn(self._stream, self._generation, model, body)

    def _stream(self, generation, model, body):
        try:
            with self._opener.open(self._request("/api/chat", body), timeout=300) as resp:
                self._response = resp
                for raw in resp:
                    if generation != self._generation:
                        return
                    if not raw.strip():
                        continue
                    obj = json.loads(raw)
                    if obj.get("error"):
                        self._emit(self.reply_done, str(obj["error"]))
                        return
                    text = obj.get("message", {}).get("content", "")
                    if text:
                        self._emit(self.chunk, text)
                    if obj.get("done"):
                        break
        except Exception as e:
            if generation == self._generation:
                self._emit(self.reply_done, _friendly(e, model))
            return
        finally:
            self._response = None
        if generation == self._generation:
            self._emit(self.reply_done, "")

    def cancel(self):
        """Stop listening to the current reply; nothing more is emitted for it."""
        self._generation += 1
        response = self._response
        if response is not None:
            try:
                response.close()
            except Exception:
                pass

    # -- memory
    def unload(self, model):
        """Ask Ollama to drop the model from GPU memory now (the next question reloads it)."""
        if model:
            self._spawn(self._unload, model)

    def _unload(self, model):
        try:
            with self._opener.open(self._request("/api/generate", {"model": model, "keep_alive": 0}), timeout=5):
                pass
        except Exception:
            pass

    def start_server(self):
        """Start `ollama serve` in the background. Returns an error text, "" when it was launched."""
        exe = find_ollama()
        if not exe:
            return "Ollama is not installed."
        flags = (getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
                 | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        try:
            subprocess.Popen([exe, "serve"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, creationflags=flags, close_fds=True)
        except OSError as e:
            return f"Could not start Ollama: {e}"
        return ""
