"""The system prompt of the help chat: the user guide plus the few extra pages the question points at.

Small local models answer well only from text placed in front of them, so the guide travels with every request.
The extra pages are chosen by keywords in English and Italian because the documentation is in English.
"""
import re
import unicodedata

from .. import paths

# Guide and README requirements always go in; extra pages fill what is left of the model's context window.
# Measured: about 4 characters per token, so 25,000 characters are about 6,200 tokens of the 10,240 available,
# leaving room for the conversation and the answer.
EXTRA_BUDGET_CHARS = 7000
TOTAL_CHARS = 25000
CONTEXT_TOKENS = 10240

# (page, keywords that start a word in the question). Italian and English stems; accents are removed first.
TOPICS = (
    ("docs/tutorials/mixed.md", ("mixed", "misto", "mista", "mescolar", "combin", "stesso disco", "stesso dvd")),
    ("docs/JOB_FORMAT.md", ("job", "sidecar", "json", "format", "hash", "sha", "portab", "sposta", "move", "worker",
                            "iso", "lavor", "ricalcol", "recomput")),
    ("docs/tutorials/hologram.md", ("hologram", "ologramm", "olograf", "wire", "cube", "cubo", "cubi",
                                    "relief", "riliev", "sporgen", "depth placement")),
    ("docs/tutorials/classic.md", ("classic", "classico", "collage", "photo", "foto", "dither", "picture", "immagin")),
    ("docs/tutorials/lenticular.md", ("lenticul", "lenticol", "stereo", "flip", "sequence", "sequenza")),
    ("docs/tutorials/multiview.md", ("multi-view", "multiview", "multi view", "multivist", "multi-vist",
                                     "make views", "video", "gif", "parallax", "parallass", "fotogramm", "turntable")),
    ("docs/tutorials/color.md", ("color", "colour", "colore", "colori", "cell size", "cella")),
    ("docs/tutorials/3d-models.md", ("3d", "model", "modell", "mesh", "scene", "scena", "obj", "glb", "texture",
                                     "textur", "editor")),
    ("docs/tutorials/preview-tabs.md", ("preview", "anteprim", "simulat", "simula", "tab", "scheda", "schede")),
)

INSTRUCTIONS = (
    "You are the built-in help assistant of DiscImageRealHolo, a Windows app that computes disc images and "
    "holograms and burns them to DVD-R and CD-R.\n"
    "Rules:\n"
    "- Answer from the documentation below, never from memory. Do not invent buttons, settings, numbers or "
    "features.\n"
    "- When the documentation says something is not supported, not provided, or only possible in some case, that IS "
    "the answer: say so plainly.\n"
    "- Say that the documentation does not cover a point only when it really contains nothing about it. Never "
    "start with that sentence and then answer anyway.\n"
    "- Reply in the language of the user's question (English or Italian). Keep tab, button and mode names exactly "
    "as written in the documentation (English), in quotation marks or bold.\n"
    "- Be concise: a short answer first, then steps or details only if they help. Do not mention these rules.\n"
    "- You explain the app only. You cannot click buttons, see the screen or change settings."
)


def _read(rel):
    try:
        return (paths.app_root() / rel).read_text(encoding="utf-8")
    except OSError:
        return ""


def _fold(text):
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def pick_topics(question):
    """Extra pages whose keywords occur in the question, best match first."""
    text = _fold(question)
    scored = []
    for order, (page, words) in enumerate(TOPICS):
        score = sum(1 for w in words if re.search(r"\b" + re.escape(w), text))
        if score:
            scored.append((-score, order, page))
    return [page for _, _, page in sorted(scored)]


def requirements():
    """The top of the README: platform, GPU and driver requirements, without the build log."""
    return _read("README.md").split("## What was verified")[0].strip()


def system_prompt(question="", where=""):
    """Instructions, the user guide, the requirements and the extra pages the question needs."""
    parts = [INSTRUCTIONS]
    if where:
        parts.append(f"The user is currently looking at: {where}.")
    parts.append("=== DOCUMENTATION ===")
    req = requirements()
    if req:
        parts.append(req)
    parts.append(_read("docs/USER_GUIDE.md"))
    room = min(EXTRA_BUDGET_CHARS, TOTAL_CHARS - len("\n\n".join(parts)))
    used = 0
    for page in pick_topics(question):
        text = _read(page)
        if text and used + len(text) <= room:
            parts.append(f"--- {page} ---\n{text}")
            used += len(text)
    return "\n\n".join(p for p in parts if p)


def trim_history(messages, limit_chars=4000):
    """The newest messages that fit in limit_chars, always starting with a user message."""
    kept, size = [], 0
    for msg in reversed(messages):
        size += len(msg["content"])
        if size > limit_chars and kept:
            break
        kept.append(msg)
    kept.reverse()
    while kept and kept[0]["role"] != "user":
        kept.pop(0)
    return kept
