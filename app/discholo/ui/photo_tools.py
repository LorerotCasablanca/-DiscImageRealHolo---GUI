"""Editing commands shared by disc photo layers and ordered image inputs."""
import math
from dataclasses import replace

from PySide6.QtWidgets import QMenu


def flipped(horizontal):
    field = "flip_h" if horizontal else "flip_v"
    return lambda p: replace(p, **{field: not getattr(p, field)}, rotation_deg=(-p.rotation_deg) % 360)


def fit_ring(p, outer):
    aspect = p.height_mm / max(1e-9, p.width_mm)
    width = 2 * outer / math.hypot(1, aspect)
    return replace(p, x_mm=0.0, y_mm=0.0, width_mm=width, height_mm=width * aspect, rotation_deg=0.0)


def ring_slot(index, count, size, ring, radial=False):
    inner, outer = ring
    radius = (inner + outer) / 2
    edge = min((outer - inner) * 0.68, 1.35 * radius * math.sin(math.pi / max(2, count)))
    scale = (92 if count == 1 else edge) / max(size)
    angle = 2 * math.pi * index / count
    x, y = (0, 0) if count == 1 else (radius * math.sin(angle), radius * math.cos(angle))
    return x, y, size[0] * scale, size[1] * scale, math.degrees(angle) % 360 if radial and count > 1 else 0.0


def photo_menu(parent, rows, count, reorder, edit, duplicate, remove, *, fit=None, arrange=None, sequence=False):
    menu = QMenu(parent)

    def add(text, slot, enabled=True):
        action = menu.addAction(text)
        action.setEnabled(enabled)
        action.triggered.connect(lambda _checked=False: slot())

    can_front = rows != list(range(count - len(rows), count))
    can_back = rows != list(range(len(rows)))
    labels = ("Move to last", "Move later", "Move earlier", "Move to first") if sequence else (
        "Bring to front", "Bring forward", "Send backward", "Send to back")
    for label, how, enabled in zip(labels, ("front", "forward", "backward", "back"),
                                   (can_front, can_front, can_back, can_back)):
        add(label, lambda how=how: reorder(how), enabled)
    menu.addSeparator()
    add("Flip horizontally", lambda: edit(flipped(True)))
    add("Flip vertically", lambda: edit(flipped(False)))
    add("Rotate 90\u00b0 clockwise", lambda: edit(lambda p: replace(p, rotation_deg=(p.rotation_deg + 90) % 360)))
    add("Rotate 90\u00b0 counter-clockwise",
        lambda: edit(lambda p: replace(p, rotation_deg=(p.rotation_deg - 90) % 360)))
    add("Reset rotation", lambda: edit(lambda p: replace(p, rotation_deg=0.0)))
    if fit is not None:
        menu.addSeparator()
        add("Centre on disc", lambda: edit(lambda p: replace(p, x_mm=0.0, y_mm=0.0)), len(rows) == 1)
        add("Fit to ring", fit, len(rows) == 1)
    if arrange is not None:
        add("Arrange around ring", lambda: arrange(False), count > 1)
        add("Distribute radially uniformly", lambda: arrange(True), count > 1)
    menu.addSeparator()
    add("Duplicate\tCtrl+D", duplicate)
    add("Delete\tDel", remove)
    return menu
