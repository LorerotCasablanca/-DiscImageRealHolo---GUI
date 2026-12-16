"""The numbered steps at the top of a workspace: what is done, what to do now, and the next action in words."""
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

DONE, CURRENT, TODO, OPTIONAL = "done", "current", "todo", "optional"
MARKS = {DONE: "\u2714", CURRENT: "\u25b6", TODO: "", OPTIONAL: ""}
ATTENTION_MS = 1600


def step_states(done, optional=()):
    """Done steps stay done; the first step still to do is the current one; an optional step that is not done does
    not hold up the ones after it."""
    states, current = [], False
    for i, d in enumerate(done):
        if d:
            states.append(DONE)
        elif i in optional:
            states.append(OPTIONAL)
        elif not current:
            states.append(CURRENT)
            current = True
        else:
            states.append(TODO)
    return states


def _repolish(widget):
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


def draw_attention(widget):
    """Outline a widget for a moment (a group box or a button the user is sent to)."""
    if widget is None:
        return
    widget.setProperty("attention", True)
    _repolish(widget)

    def clear():
        try:
            widget.setProperty("attention", False)
            _repolish(widget)
        except RuntimeError:            # deleted meanwhile
            pass
    QTimer.singleShot(ATTENTION_MS, clear)


class StepBar(QFrame):
    """One button per step (clicking it shows where that step is done) and a line that says what to do next."""
    step_clicked = Signal(int)

    def __init__(self, titles, tips=(), parent=None):
        super().__init__(parent)
        self.setObjectName("stepBar")
        self.titles = list(titles)
        self.states = [TODO] * len(self.titles)
        self.buttons = []
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        for i, title in enumerate(self.titles):
            if i:
                arrow = QLabel("\u203a")
                arrow.setObjectName("stepArrow")
                row.addWidget(arrow)
            b = QPushButton()
            b.setObjectName("step")
            b.setFlat(True)
            if i < len(tips) and tips[i]:
                b.setToolTip(tips[i])
            b.clicked.connect(lambda _=False, k=i: self.step_clicked.emit(k))
            row.addWidget(b)
            self.buttons.append(b)
        row.addStretch(1)
        self.hint = QLabel()
        self.hint.setObjectName("stepHint")
        self.hint.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(3)
        lay.addLayout(row)
        lay.addWidget(self.hint)
        self.set_states(self.states, "")

    def set_states(self, states, hint):
        self.states = list(states)
        for i, (b, state) in enumerate(zip(self.buttons, self.states)):
            mark = MARKS.get(state, "")
            text = f"{i + 1}  {self.titles[i]}" + ("  (optional)" if state == OPTIONAL else "")
            b.setText(f"{mark} {text}" if mark else text)
            if b.property("state") != state:
                b.setProperty("state", state)
                _repolish(b)
        self.hint.setText(hint)

    def current(self):
        """Index of the current step, or None when every required step is done."""
        return next((i for i, s in enumerate(self.states) if s == CURRENT), None)


def collapsible(title, content, summary=None, expanded=False):
    """A header button that shows or hides `content` (which stays alive, with its values, while hidden) and an
    optional one-line summary shown while it is hidden."""
    box = QWidget()
    lay = QVBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(4)
    head = QPushButton()
    head.setObjectName("disclosure")
    head.setCheckable(True)
    head.setFlat(True)
    note = QLabel()
    note.setObjectName("studioHint")
    note.setWordWrap(True)
    lay.addWidget(head)
    lay.addWidget(note)
    lay.addWidget(content)

    def show(on):
        head.setText(("\u25be " if on else "\u25b8 ") + title)
        content.setVisible(on)
        text = summary() if summary and not on else ""
        note.setText(text)
        note.setVisible(bool(text))
    head.toggled.connect(show)
    head.setChecked(expanded)
    show(expanded)
    box.toggle, box.refresh = head, lambda: show(head.isChecked())
    return box
