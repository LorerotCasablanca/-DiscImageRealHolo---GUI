"""Undo and redo by snapshots of a panel's state.

capture() returns the state as it is now, restore(state) puts a captured state back and key(state) is what tells
two states apart (by default the state itself). After every user edit the owner calls commit(): when the state
differs from the last one recorded, the last one becomes an undo step. Edits with the same `merge` label that follow
each other within MERGE_SECONDS (mouse wheel, arrow keys, spin boxes) make one step, and everything done between
begin() and end(), or inside `with hold():`, makes one step too (a drag, a list being loaded)."""
import time
from contextlib import contextmanager

DEPTH = 100
MERGE_SECONDS = 0.7


class History:
    def __init__(self, capture, restore, key=None, depth=DEPTH, merge_seconds=MERGE_SECONDS):
        self.capture, self._restore = capture, restore
        self.key = key or (lambda state: state)
        self.depth, self.merge_seconds = depth, merge_seconds
        self.undo_steps, self.redo_steps = [], []
        self.base = None           # (key, state) recorded last
        self._held = 0
        self._merge = (None, 0.0)

    def _now(self):
        state = self.capture()
        return self.key(state), state

    def reset(self):
        """Forget every step and start from the state as it is now."""
        self.undo_steps.clear()
        self.redo_steps.clear()
        self.base = self._now()
        self._merge = (None, 0.0)

    def rebase(self):
        """Take the state as it is now without making a step (results of a computation, not edits)."""
        if not self._held and self.base is not None:
            self.base = self._now()

    def commit(self, merge=None):
        """Record the state as it is now; True when it made or extended an undo step. `merge` is a label, or a
        function of the recorded and the current state that returns one."""
        if self._held or self.base is None:
            return False
        now = self._now()
        t = time.monotonic()
        if now[0] == self.base[0]:
            self.base = now
            return False
        if callable(merge):
            merge = merge(self.base[1], now[1])
        if merge is None or merge != self._merge[0] or t - self._merge[1] > self.merge_seconds:
            self.undo_steps.append(self.base)
            del self.undo_steps[:-self.depth]
        self.redo_steps.clear()
        self.base = now
        self._merge = (merge, t)
        return True

    def begin(self):
        self._held += 1

    def end(self, merge=None):
        if self._held:
            self._held -= 1
            if not self._held:
                return self.commit(merge)
        return False

    @contextmanager
    def hold(self, commit=True):
        self._held += 1
        try:
            yield
        finally:
            self._held -= 1
            if commit and not self._held:
                self.commit()

    @property
    def busy(self):
        return self._held > 0

    def can_undo(self):
        return bool(self.undo_steps) or (self.base is not None and not self._held and self._now()[0] != self.base[0])

    def can_redo(self):
        return bool(self.redo_steps)

    def step(self, undo=True):
        """Undo (or redo) one step; False when there is none or an edit is in progress."""
        if self._held or self.base is None:
            return False
        self.commit()                   # an edit not recorded yet is the first one to undo
        source, target = (self.undo_steps, self.redo_steps) if undo else (self.redo_steps, self.undo_steps)
        if not source:
            return False
        _, state = source.pop()
        target.append(self.base)
        with self.hold(commit=False):
            self._restore(state)
        self.base = self._now()
        self._merge = (None, 0.0)
        return True
