"""The optional local AI helpers: a documentation chat (Ollama) and a text-to-image generator (stable-diffusion.cpp).

Neither is bundled. Both are used only when the user has installed them; see docs/USER_GUIDE.md.
"""
import json

from .. import paths


def settings_path():
    return paths.user_dir() / "assistant.json"


def load_settings():
    try:
        data = json.loads(settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(**values):
    data = load_settings()
    data.update(values)
    try:
        settings_path().write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError as exc:
        return str(exc)
    return ""
