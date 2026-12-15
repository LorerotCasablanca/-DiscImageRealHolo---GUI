"""The language of the engine's reports.

Upstream Disc Diffraction Studio writes its texts in Chinese and translates the reports into English at run time
with a catalogue (data/lang_en.json) when HOLO_LANG=en. In this vendored build the texts in the code are already
English (translated once from the upstream originals), so nothing is translated at run time: english() is always
True (where a text has an English variant written whole, such as presets._view_note_en, that one is used), and t()
and lines() return what they are given.
"""


def english():
    return True


def t(s):
    """A text in the report language (unchanged: the texts are English already)."""
    return s


def lines(text_lines):
    """A report's lines in the report language (unchanged)."""
    return list(text_lines)