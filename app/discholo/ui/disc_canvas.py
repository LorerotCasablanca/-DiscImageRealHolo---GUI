"""A to-scale drawing of the disc with the content placed on it.

Coordinates are millimetres from the centre of the disc, x to the right and y up, with the disc seen from its data
(recorded) side, the side the images and holograms are viewed from (docs/JOB_FORMAT.md). The drawing shows the 120 mm
disc, its 15 mm centre hole, the clamping area and the recordable ring of the chosen calibration; content outside the
ring is not written.

This is a geometric preview: it shows where things go, not how the disc will look under light.
"""
import math
from dataclasses import dataclass, replace

from PySide6.QtCore import QObject, QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPixmap, QTransform
from PySide6.QtWidgets import (QDoubleSpinBox, QFormLayout, QGraphicsEllipseItem, QGraphicsItem, QGraphicsLineItem,
                               QGraphicsPathItem, QGraphicsPixmapItem, QGraphicsRectItem, QGraphicsScene,
                               QGraphicsSimpleTextItem, QGraphicsView, QHBoxLayout, QPushButton, QWidget)

DISC_R = 60.0
HOLE_R = 7.5
CLAMP_R = 16.5
NUDGE_MM = 0.2             # arrow key; Shift is coarse and Ctrl is finer
SNAP_PX = 7                # how close (in screen pixels) an edge must come to a neighbour's edge to line up with it
ANGLE_SNAP_DEG = 1.5       # rotation clings to multiples of 45 degrees within this many degrees (Alt turns it off)
ZOOM_RANGE = (1.0, 12.0)   # the whole disc .. 12 times closer
ZOOM_STEP = 1.15           # per notch of the mouse wheel and per Ctrl+plus


@dataclass
class Placement:
    x_mm: float = 0.0          # centre, from the disc centre (x right)
    y_mm: float = 40.0         # centre, from the disc centre (y up)
    width_mm: float = 30.0
    height_mm: float = 30.0
    rotation_deg: float = 0.0  # clockwise
    flip_h: bool = False       # mirrored about its own vertical axis, before it is rotated
    flip_v: bool = False       # mirrored about its own horizontal axis, before it is rotated

    def to_dict(self):
        d = {"x_mm": round(self.x_mm, 4), "y_mm": round(self.y_mm, 4), "width_mm": round(self.width_mm, 4),
             "height_mm": round(self.height_mm, 4), "rotation_deg": round(self.rotation_deg, 4)}
        if self.flip_h:
            d["flip_h"] = True
        if self.flip_v:
            d["flip_v"] = True
        return d

    def bounds(self):
        """(left, bottom, right, top) of the rotated rectangle, in disc millimetres."""
        xs, ys = zip(*self.corners())
        return min(xs), min(ys), max(xs), max(ys)

    def corners(self):
        c, s = math.cos(math.radians(self.rotation_deg)), math.sin(math.radians(self.rotation_deg))
        out = []
        for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            px, py = dx * self.width_mm / 2, dy * self.height_mm / 2
            out.append((self.x_mm + px * c + py * s, self.y_mm - px * s + py * c))
        return out

    def outside_ring(self, inner_mm, outer_mm):
        """Whether any corner lies outside the ring, or the inner circle cuts through the rectangle."""
        near, far = self.radial_extent()
        return near < inner_mm or far > outer_mm

    def radial_extent(self):
        far = max(math.hypot(x, y) for x, y in self.corners())
        # nearest point of the rectangle to the disc centre
        c, s = math.cos(math.radians(self.rotation_deg)), math.sin(math.radians(self.rotation_deg))
        lx = -self.x_mm * c + self.y_mm * s
        ly = -self.x_mm * s - self.y_mm * c
        nx = max(-self.width_mm / 2, min(self.width_mm / 2, lx))
        ny = max(-self.height_mm / 2, min(self.height_mm / 2, ly))
        return math.hypot(lx - nx, ly - ny), far


class _Content(QGraphicsPixmapItem):
    def __init__(self, canvas):
        super().__init__()
        self.canvas = canvas
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemIsSelectable |
                      QGraphicsItem.ItemSendsGeometryChanges)
        self.setTransformationMode(Qt.SmoothTransformation)
        self.setCursor(Qt.SizeAllCursor)
        self.setZValue(5)

    def itemChange(self, change, value):
        c = self.canvas
        if change == QGraphicsItem.ItemPositionChange and c.constrain is not None and not c._syncing:
            p = c.placement
            q = c.constrain(replace(p, x_mm=value.x(), y_mm=-value.y()))
            return QPointF(q.x_mm, -q.y_mm)
        if change == QGraphicsItem.ItemPositionHasChanged and not c._syncing:
            c._moved(self.pos())
        return super().itemChange(change, value)

    def mousePressEvent(self, e):
        super().mousePressEvent(e)
        self._dragging = e.isAccepted() and e.button() == Qt.LeftButton and self.canvas.editable
        if self._dragging:
            self.canvas.gesture_started.emit()      # one drag, one undo step

    def mouseReleaseEvent(self, e):
        super().mouseReleaseEvent(e)
        if getattr(self, "_dragging", False):
            self._dragging = False
            self.canvas.gesture_finished.emit()

    def wheelEvent(self, e):
        if not self.canvas.editable or self.canvas.multi:
            return e.ignore()
        steps = e.delta() / 120.0
        p = self.canvas.placement
        if e.modifiers() & Qt.ShiftModifier:
            self.canvas.set_placement(replace(p, rotation_deg=(p.rotation_deg + steps * 2.0) % 360.0), emit=True)
        else:
            k = 1.03 ** steps
            self.canvas.set_placement(replace(p, width_mm=p.width_mm * k, height_mm=p.height_mm * k), emit=True)
        e.accept()


def drag_photo_handle(p, corner, press, pos, modifiers, *, keep_aspect=True, others=(), px_per_mm=1, guide=None):
    """Classic and 3D use the same disc-plane coordinates (mm, y down) for handle drags."""
    free = bool(modifiers & Qt.AltModifier)
    if corner is None:
        center = QPointF(p.x_mm, -p.y_mm)
        a, b = press - center, pos - center
        delta = math.degrees(math.atan2(b.y(), b.x()) - math.atan2(a.y(), a.x()))
        angle = (p.rotation_deg + delta) % 360
        if modifiers & Qt.ShiftModifier:
            angle = round(angle / 15) * 15 % 360
        elif not free:
            near = round(angle / 45) * 45
            if abs(angle - near) <= ANGLE_SNAP_DEG:
                angle = near % 360
        return replace(p, rotation_deg=angle)
    sx, sy = corner
    c, s = math.cos(math.radians(p.rotation_deg)), math.sin(math.radians(p.rotation_deg))
    delta = pos - press
    dx, dy = c * delta.x() + s * delta.y(), -s * delta.x() + c * delta.y()
    width, height = p.width_mm + sx * dx, p.height_mm + sy * dy
    if keep_aspect:
        scale = (width * p.width_mm + height * p.height_mm) / (p.width_mm**2 + p.height_mm**2)
        lo, hi = 0.5 / min(p.width_mm, p.height_mm), 120 / max(p.width_mm, p.height_mm)
        scale = max(lo, min(hi, scale))
        if not free and others:
            scale = DiscCanvas.snap_resize(p, corner, scale, others, px_per_mm, guide)
            scale = max(lo, min(hi, scale))
        width, height = p.width_mm * scale, p.height_mm * scale
    else:
        width, height = max(0.5, min(120, width)), max(0.5, min(120, height))
    lx, ly = sx * (width - p.width_mm) / 2, sy * (height - p.height_mm) / 2
    return replace(p, x_mm=p.x_mm + c * lx - s * ly, y_mm=p.y_mm - s * lx - c * ly,
                   width_mm=width, height_mm=height)


class _Handle(QGraphicsItem):
    def __init__(self, canvas, corner=None):
        super().__init__(canvas.frame)
        self.canvas, self.corner = canvas, corner
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        self.setAcceptedMouseButtons(Qt.LeftButton)
        self.setZValue(20)
        self.setCursor(Qt.CrossCursor if corner is None else
                       Qt.SizeFDiagCursor if corner[0] == corner[1] else Qt.SizeBDiagCursor)
        self.setToolTip("Drag to rotate" if corner is None else "Drag to resize, keeping the opposite corner fixed")

    def boundingRect(self):
        return QRectF(-6, -6, 12, 12)

    def paint(self, painter, option, widget=None):
        painter.setPen(QPen(QColor("#101318"), 1))
        painter.setBrush(QColor("#76b9ff" if self.corner is None else "#ffcc66"))
        if self.corner is None:
            painter.drawEllipse(QRectF(-5, -5, 10, 10))
        else:
            painter.drawRect(QRectF(-5, -5, 10, 10))

    def mousePressEvent(self, event):
        self.start = self.canvas.placement
        self.press = event.scenePos()
        self.canvas.gesture_started.emit()
        if self.corner is None:
            self.canvas._show_rotation_guides(self.start, self.start.rotation_deg)
        event.accept()

    def mouseMoveEvent(self, event):
        canvas = self.canvas
        canvas._clear_guides()
        others = [q for r, q in canvas._layers.items() if r != canvas._current]
        p = drag_photo_handle(self.start, self.corner, self.press, event.scenePos(), event.modifiers(),
                              keep_aspect=canvas.keep_aspect, others=others, px_per_mm=max(1e-6, canvas.transform().m11()),
                              guide=canvas._guide_line)
        if self.corner is None:
            canvas._show_rotation_guides(p, p.rotation_deg)
        canvas.set_placement(p, emit=True)
        event.accept()

    def mouseReleaseEvent(self, event):
        self.canvas._clear_guides()
        self.canvas.gesture_finished.emit()
        event.accept()


class DiscCanvas(QGraphicsView):
    """Emits placement_changed(Placement) when the user moves, scales or turns the content.

    In collage mode (show_collage) the view also edits a selection of pictures: the primary one is `content` with its
    handles, the others are overlays that move along with it. selection_changed(rows, current) and
    others_moved({row: Placement}) report what the user did; gesture_started/gesture_finished bracket one drag, so
    that a listener can record a single undo step for it."""
    placement_changed = Signal(object)
    selection_changed = Signal(list, int)
    others_moved = Signal(object)
    gesture_started = Signal()
    gesture_finished = Signal()
    context_requested = Signal(int, QPoint)
    action_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setBackgroundBrush(QColor("#110e17"))
        self.setDragMode(QGraphicsView.NoDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scene_ = QGraphicsScene(-70, -70, 140, 140, self)
        self.setScene(self.scene_)
        self.placement = Placement()
        self.inner_mm, self.outer_mm = 24.0, 58.0
        self.editable = True
        self.keep_aspect = True
        self.constrain = None     # optional callable(Placement) -> Placement: what the content may do (e.g. x fixed)
        self.aspect = 1.0
        self._syncing = False
        self._overlays = []
        self._source = None
        self._collage = False
        self._layers = {}          # row -> Placement, every layer of the collage
        self._items = {}           # row -> overlay item of each layer but the current one
        self._selection = []
        self._current = -1
        self._outlines = {}        # row -> dashed outline of a selected layer that is not the current one
        self._drag = None
        self._guides = []
        self._zoom = 1.0           # 1: the whole disc fills the view
        self._pan = None           # last mouse position of a middle-button drag

        self.disc = QGraphicsEllipseItem(-DISC_R, -DISC_R, 2 * DISC_R, 2 * DISC_R)
        self.disc.setBrush(QColor("#5b6068"))
        self.disc.setPen(QPen(QColor("#c9ccd1"), 0.3))
        self.disc.setZValue(0)
        self.scene_.addItem(self.disc)
        self.ring_shade = QGraphicsPathItem()
        self.ring_shade.setBrush(QColor(0, 0, 0, 120))
        self.ring_shade.setPen(Qt.NoPen)
        self.ring_shade.setZValue(6)
        self.scene_.addItem(self.ring_shade)
        self.ring = QGraphicsPathItem()
        self.ring.setBrush(QColor("#8c939c"))
        self.ring.setPen(Qt.NoPen)
        self.ring.setZValue(1)
        self.scene_.addItem(self.ring)
        self.ring_lines = []
        for _ in range(2):
            e = QGraphicsEllipseItem()
            pen = QPen(QColor("#6fdc8c"), 0.25, Qt.DashLine)
            pen.setCosmetic(False)
            e.setPen(pen)
            e.setBrush(Qt.NoBrush)
            e.setZValue(7)
            self.scene_.addItem(e)
            self.ring_lines.append(e)
        self.clamp = QGraphicsEllipseItem(-CLAMP_R, -CLAMP_R, 2 * CLAMP_R, 2 * CLAMP_R)
        self.clamp.setBrush(QColor("#9aa0a8"))
        self.clamp.setPen(QPen(QColor("#777"), 0.2))
        self.clamp.setZValue(8)
        self.scene_.addItem(self.clamp)
        self.hole = QGraphicsEllipseItem(-HOLE_R, -HOLE_R, 2 * HOLE_R, 2 * HOLE_R)
        self.hole.setBrush(self.backgroundBrush())
        self.hole.setPen(QPen(QColor("#c9ccd1"), 0.3))
        self.hole.setZValue(9)
        self.scene_.addItem(self.hole)
        tick = self.scene_.addLine(0, -DISC_R - 1, 0, -DISC_R - 4, QPen(QColor("#ffcc66"), 0.6))
        tick.setZValue(9)
        label = QGraphicsSimpleTextItem("12 o'clock")
        label.setBrush(QColor("#ffcc66"))
        label.setFont(QFont("Segoe UI", 3))
        label.setPos(1.5, -DISC_R - 5.5)
        label.setZValue(9)
        self.scene_.addItem(label)
        self.content = _Content(self)
        self.scene_.addItem(self.content)
        self.frame = QGraphicsRectItem()
        pen = QPen(QColor("#ffcc66"), 0.3, Qt.DashLine)
        self.frame.setPen(pen)
        self.frame.setZValue(10)
        self.frame.setAcceptedMouseButtons(Qt.NoButton)
        self.scene_.addItem(self.frame)
        self.handles = [_Handle(self, corner) for corner in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        self.rotation_handle = _Handle(self)
        self.rotation_line = self.scene_.addLine(0, 0, 0, 0, QPen(QColor("#76b9ff"), 0.3))
        self.rotation_line.setParentItem(self.frame)
        self.rotation_line.setAcceptedMouseButtons(Qt.NoButton)
        self.set_ring(self.inner_mm, self.outer_mm)
        self.set_pixmap(None)

    # ---- public --------------------------------------------------------------------------------------------
    def set_ring(self, inner_mm, outer_mm):
        self.inner_mm, self.outer_mm = inner_mm, outer_mm
        ring = QPainterPath()
        ring.addEllipse(QPointF(0, 0), outer_mm, outer_mm)
        hole = QPainterPath()
        hole.addEllipse(QPointF(0, 0), inner_mm, inner_mm)
        self.ring.setPath(ring.subtracted(hole))
        shade = QPainterPath()
        shade.addRect(QRectF(-70, -70, 140, 140))
        self.ring_shade.setPath(shade.subtracted(ring.subtracted(hole)))
        for e, r in zip(self.ring_lines, (inner_mm, outer_mm)):
            e.setRect(-r, -r, 2 * r, 2 * r)
        self.setToolTip(f"Recordable ring {inner_mm:.2f}-{outer_mm:.2f} mm (dashed green). Content in the shaded "
                        "area is not written.")

    def set_pixmap(self, pix, keep_aspect=True, *, aspect=None):
        """The content to place: a picture, or None for an empty frame."""
        self._source = pix if pix is not None and not pix.isNull() else None
        self.keep_aspect = keep_aspect
        if self._source is None:
            p = QPixmap(64, 64)
            p.fill(QColor(255, 204, 102, 60))
            self._source = None
            self.content.setPixmap(p)
            self.aspect = 1.0
        else:
            self.content.setPixmap(self._source)
            self.aspect = (aspect if aspect is not None else self._source.height() / max(1, self._source.width()))
        self._apply()

    def set_editable(self, editable):
        self.editable = editable
        self.content.setFlag(QGraphicsItem.ItemIsMovable, editable and not self._collage)
        self.content.setCursor(Qt.SizeAllCursor if editable else Qt.ArrowCursor)
        self._apply()

    def set_placement(self, p, emit=False):
        if self.keep_aspect and self._source is not None:
            p = replace(p, height_mm=p.width_mm * self.aspect)
        if self.constrain is not None:
            p = self.constrain(p)
        self.placement = p
        if self._collage and self._current in self._layers:
            self._layers[self._current] = p
        self._apply()
        if emit:
            self.placement_changed.emit(p)

    def clear_overlays(self):
        for it in self._overlays:
            self.scene_.removeItem(it)
        self._overlays = []
        self._leave_collage()
        self.content.setZValue(5)

    @property
    def multi(self):
        return self._collage and len(self._selection) > 1

    def show_collage(self, layers, selected, selection=None):
        """layers: [(pixmap, Placement)] bottom to top; selected: the row `content` stands for (-1 for none);
        selection: every selected row (defaults to the one selected)."""
        self.clear_overlays()
        self._collage = True
        self.content.setFlag(QGraphicsItem.ItemIsMovable, False)
        self._current = selected
        if selection is None:
            selection = [selected] if selected >= 0 else []
        self._selection = sorted(set(selection) | ({selected} if selected >= 0 else set()))
        self._layers = {row: placement for row, (_, placement) in enumerate(layers)}
        for row, (pix, placement) in enumerate(layers):
            z = 4 + row / len(layers)
            if row == selected:
                self.content.setZValue(z)
                continue
            item = self.scene_.addPixmap(pix)
            item.setData(0, row)
            item.setAcceptedMouseButtons(Qt.NoButton)
            item.setTransformationMode(Qt.SmoothTransformation)
            item.setZValue(z)
            self._place_image(item, placement)
            self._overlays.append(item)
            self._items[row] = item
        self._rebuild_outlines()

    def _leave_collage(self):
        self._collage = False
        self._layers, self._items, self._selection, self._current = {}, {}, [], -1
        self._drag = None
        for it in self._outlines.values():
            self.scene_.removeItem(it)
        self._outlines = {}
        self._clear_guides()
        self.content.setFlag(QGraphicsItem.ItemIsMovable, self.editable)

    def show_disc_texture(self, pix):
        item = self.scene_.addPixmap(pix)
        item.setAcceptedMouseButtons(Qt.NoButton)
        item.setTransformationMode(Qt.SmoothTransformation)
        item.setZValue(5.5)
        self._place_image(item, Placement(0, 0, 120, 120))
        self._overlays.append(item)

    # ---- collage editing: selection, drag, keys, menu -----------------------------------------------------------
    def _collage_editable(self):
        return self._collage and self.isInteractive() and self.editable

    def _hit(self, pos):
        """("handle", None), ("layer", row) or (None, None): what lies at this widget position, topmost first."""
        for item in self.items(pos):
            if item in self.handles or item is self.rotation_handle:
                return "handle", None
            if item is self.content:
                if self.content.isVisible() and self._current >= 0:
                    return "layer", self._current
                continue
            row = item.data(0)
            if row is not None:
                return "layer", row
        return None, None

    def _set_selection(self, rows, current):
        self._selection = sorted(rows)
        self._current = current
        self.selection_changed.emit(list(self._selection), current)

    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self._pan = event.position().toPoint()
            self.viewport().setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        if self._collage_editable() and event.button() == Qt.LeftButton:
            kind, row = self._hit(event.position().toPoint())
            if kind == "layer":
                self.setFocus()
                if event.modifiers() & Qt.ControlModifier:
                    if row not in self._selection:
                        self._set_selection(self._selection + [row], row)
                    elif len(self._selection) > 1:
                        rest = [r for r in self._selection if r != row]
                        self._set_selection(rest, self._current if self._current != row else rest[-1])
                    event.accept()
                    return
                if row not in self._selection:
                    self._set_selection([row], row)
                self._drag = {"origin": self.mapToScene(event.position().toPoint()),
                              "press": event.position().toPoint(), "row": row, "moved": False,
                              "start": {r: self._layers[r] for r in self._selection if r in self._layers}}
                self.gesture_started.emit()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._pan is not None:
            pos = event.position().toPoint()
            d, self._pan = pos - self._pan, pos
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - d.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d.y())
            event.accept()
            return
        if self._drag is not None:
            if (event.position().toPoint() - self._drag["press"]).manhattanLength() >= 3:
                self._drag["moved"] = True
            d = self.mapToScene(event.position().toPoint()) - self._drag["origin"]
            dx, dy = d.x(), -d.y()
            if event.modifiers() & Qt.ShiftModifier:      # on rails: only the longer way of the drag counts
                if abs(dx) >= abs(dy):
                    dy = 0.0
                else:
                    dx = 0.0
            self._move_layers({r: replace(p, x_mm=p.x_mm + dx, y_mm=p.y_mm + dy)
                               for r, p in self._drag["start"].items()})
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton and self._pan is not None:
            self._pan = None
            self.viewport().unsetCursor()
            event.accept()
            return
        if self._drag is not None:
            drag, self._drag = self._drag, None
            self.gesture_finished.emit()
            if not drag["moved"] and len(self._selection) > 1 and drag["row"] in self._selection:
                self._set_selection([drag["row"]], drag["row"])      # a plain click on a group member picks only it
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event):
        if self._collage_editable():
            kind, row = self._hit(event.pos())
            if kind == "layer":
                self.setFocus()
                if row not in self._selection:
                    self._set_selection([row], row)
                self.context_requested.emit(row, event.globalPos())
                event.accept()
                return
        super().contextMenuEvent(event)

    def keyPressEvent(self, event):
        if self._collage_editable() and self._selection:
            key, mods = event.key(), event.modifiers()
            arrows = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, 1), Qt.Key_Down: (0, -1)}
            if key in arrows:
                step = 2.0 if mods & Qt.ShiftModifier else 0.05 if mods & Qt.ControlModifier else NUDGE_MM
                ax, ay = arrows[key]
                self._move_layers({r: replace(self._layers[r], x_mm=self._layers[r].x_mm + ax * step,
                                              y_mm=self._layers[r].y_mm + ay * step) for r in self._selection})
                event.accept()
                return
            if key in (Qt.Key_Delete, Qt.Key_Backspace):
                self.action_requested.emit("delete")
                event.accept()
                return
            if mods & Qt.ControlModifier and key in (Qt.Key_D, Qt.Key_A):
                self.action_requested.emit("duplicate" if key == Qt.Key_D else "select_all")
                event.accept()
                return
        super().keyPressEvent(event)

    def _move_layers(self, placements):
        """Put layers at new placements ({row: Placement}); the current one is reported by placement_changed."""
        others = {}
        for row, p in placements.items():
            if row == self._current:
                continue
            self._layers[row] = p
            if row in self._items:
                self._place_image(self._items[row], p)
            if row in self._outlines:
                self._place_outline(self._outlines[row], p)
            others[row] = p
        if others:
            self.others_moved.emit(others)
        if self._current in placements:
            self.set_placement(placements[self._current], emit=True)

    def _rebuild_outlines(self):
        for it in self._outlines.values():
            self.scene_.removeItem(it)
        self._outlines = {}
        if not self.multi:
            return
        for row in self._selection:
            if row != self._current and row in self._layers:
                outline = QGraphicsRectItem()
                outline.setPen(QPen(QColor("#ffcc66"), 0.3, Qt.DashLine))
                outline.setZValue(10)
                outline.setAcceptedMouseButtons(Qt.NoButton)
                self.scene_.addItem(outline)
                self._place_outline(outline, self._layers[row])
                self._outlines[row] = outline

    @staticmethod
    def _place_outline(item, p):
        item.setRect(-p.width_mm / 2, -p.height_mm / 2, p.width_mm, p.height_mm)
        t = QTransform()
        t.rotate(p.rotation_deg)
        item.setTransform(t)
        item.setPos(p.x_mm, -p.y_mm)

    # ---- guides: rotation angles and edges that meet a neighbour -------------------------------------------------
    def _clear_guides(self):
        for it in self._guides:
            self.scene_.removeItem(it)
        self._guides = []

    def _guide_line(self, x0, y0, x1, y1, color, width=1.0, dashed=False):
        line = QGraphicsLineItem(x0, y0, x1, y1)
        pen = QPen(QColor(color), width, Qt.DashLine if dashed else Qt.SolidLine)
        pen.setCosmetic(True)
        line.setPen(pen)
        line.setZValue(15)
        line.setAcceptedMouseButtons(Qt.NoButton)
        self.scene_.addItem(line)
        self._guides.append(line)

    @staticmethod
    def rotation_lines(p, angle):
        """Vertical, horizontal and diagonal lines through the picture's centre while it is being turned; the one
        the picture's own axis lies on is highlighted."""
        cx, cy = p.x_mm, -p.y_mm
        reach = DISC_R + 2
        for k in range(4):
            a = math.radians(45 * k)
            dx, dy = math.sin(a), -math.cos(a)
            along = cx * dx + cy * dy
            half = math.sqrt(max(0.0, along * along - (cx * cx + cy * cy) + reach * reach))
            near = (angle - 45 * k) % 180 < 0.05 or (angle - 45 * k) % 180 > 179.95
            yield (cx + dx * (-along - half), cy + dy * (-along - half),
                   cx + dx * (-along + half), cy + dy * (-along + half),
                   "#ffcc66" if near else "#76b9ff" if k % 2 == 0 else "#a48cff", 1.6 if near else 1.0, not near)

    def _show_rotation_guides(self, p, angle):
        self._clear_guides()
        for line in self.rotation_lines(p, angle):
            self._guide_line(*line)
        label = QGraphicsSimpleTextItem(f"{angle:.1f}\u00b0")
        label.setBrush(QColor("#ffcc66"))
        label.setFont(QFont("Segoe UI", 10, QFont.Bold))
        label.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        label.setPos(p.x_mm + 3, -p.y_mm + 3)
        label.setZValue(15)
        self.scene_.addItem(label)
        self._guides.append(label)

    @staticmethod
    def snap_resize(p, corner, scale, others, px_per_mm, guide):
        """The size factor, nudged so an edge of the resized picture lines up with an edge of another picture;
        a line is drawn along every edge that lines up."""
        sx, sy = corner
        c, s = math.cos(math.radians(p.rotation_deg)), math.sin(math.radians(p.rotation_deg))

        def to_disc(px, py):
            return p.x_mm + px * c + py * s, p.y_mm - px * s + py * c
        ox, oy = to_disc(-sx * p.width_mm / 2, -sy * p.height_mm / 2)         # the corner that stays put
        # every corner of the resized picture is the fixed one plus the size factor times a constant offset
        offsets = []
        for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            lx, ly = (sx + dx) * p.width_mm / 2, (sy + dy) * p.height_mm / 2
            offsets.append((lx * c + ly * s, -lx * s + ly * c))
        xs, ys = [o[0] for o in offsets], [o[1] for o in offsets]
        edges = [(0, ox, min(xs)), (0, ox, max(xs)), (1, oy, min(ys)), (1, oy, max(ys))]   # axis, origin, offset
        bounds = [q.bounds() for q in others]
        targets = [(0, b[0]) for b in bounds] + [(0, b[2]) for b in bounds] + \
                  [(1, b[1]) for b in bounds] + [(1, b[3]) for b in bounds]
        best = None
        for axis, origin, offset in edges:
            if abs(offset) < 1e-9:
                continue
            for t_axis, target in targets:
                if t_axis != axis:
                    continue
                k = (target - origin) / offset
                if k <= 0:
                    continue
                gap = abs(k - scale) * abs(offset) * px_per_mm
                if gap <= SNAP_PX and (best is None or gap < best[0]):
                    best = (gap, k)
        if best is not None:
            scale = best[1]
        if guide is None:
            return scale
        # draw every edge that now meets a neighbour's edge
        box = (ox + scale * min(xs), oy + scale * min(ys), ox + scale * max(xs), oy + scale * max(ys))
        for b in bounds:
            for i in (0, 2):
                for j in (0, 2):
                    if abs(box[i] - b[j]) < 0.02:       # a vertical line at this x, from the lower to the higher box
                        lo, hi = min(box[1], b[1]), max(box[3], b[3])
                        guide(box[i], -lo, box[i], -hi, "#ff5ccf", 1.5)
            for i in (1, 3):
                for j in (1, 3):
                    if abs(box[i] - b[j]) < 0.02:
                        lo, hi = min(box[0], b[0]), max(box[2], b[2])
                        guide(lo, -box[i], hi, -box[i], "#ff5ccf", 1.5)
        return scale

    def add_overlay_path(self, points_mm, color="#66c2ff", width=0.3, closed=False, dashed=False, fill=None):
        """A polyline in disc millimetres (y up), for example a hologram's patch or the eyebox's footprint."""
        if not points_mm:
            return None
        path = QPainterPath(QPointF(points_mm[0][0], -points_mm[0][1]))
        for x, y in points_mm[1:]:
            path.lineTo(x, -y)
        if closed:
            path.closeSubpath()
        item = QGraphicsPathItem(path)
        pen = QPen(QColor(color), width, Qt.DashLine if dashed else Qt.SolidLine)
        item.setPen(pen)
        item.setBrush(QColor(fill) if fill else Qt.NoBrush)
        item.setZValue(11)
        self.scene_.addItem(item)
        self._overlays.append(item)
        return item

    def add_overlay_text(self, text, x_mm, y_mm, color="#66c2ff", size=3.0):
        item = QGraphicsSimpleTextItem(text)
        item.setBrush(QColor(color))
        item.setFont(QFont("Segoe UI", max(1, int(size))))
        item.setPos(x_mm, -y_mm)
        item.setZValue(12)
        self.scene_.addItem(item)
        self._overlays.append(item)
        return item

    def show_content(self, visible):
        self.content.setVisible(visible)
        self.frame.setVisible(visible)
        self._apply()

    def outside(self):
        return self.placement.outside_ring(self.inner_mm, self.outer_mm)

    # ---- internals -----------------------------------------------------------------------------------------
    @staticmethod
    def _place_image(item, p):
        pix = item.pixmap()
        sx = p.width_mm / max(1, pix.width())
        sy = p.height_mm / max(1, pix.height())
        t = QTransform()
        t.rotate(p.rotation_deg)
        t.scale(-sx if p.flip_h else sx, -sy if p.flip_v else sy)
        t.translate(-pix.width() / 2, -pix.height() / 2)
        item.setTransform(t)
        item.setPos(p.x_mm, -p.y_mm)

    def _apply(self):
        p = self.placement
        self._syncing = True
        self._place_image(self.content, p)
        self._syncing = False
        ft = QTransform()
        ft.rotate(p.rotation_deg)
        self.frame.setRect(-p.width_mm / 2, -p.height_mm / 2, p.width_mm, p.height_mm)
        self.frame.setTransform(ft)
        self.frame.setPos(p.x_mm, -p.y_mm)
        warn = self.outside()
        self.frame.setPen(QPen(QColor("#ff6b5e" if warn else "#ffcc66"), 0.35, Qt.DashLine))
        handles_visible = self.editable and self._source is not None and self.content.isVisible() and not self.multi
        for handle in self.handles:
            sx, sy = handle.corner
            handle.setPos(sx * p.width_mm / 2, sy * p.height_mm / 2)
            handle.setVisible(handles_visible)
        self.rotation_handle.setPos(0, -p.height_mm / 2 - 6)
        self.rotation_handle.setVisible(handles_visible)
        self.rotation_line.setLine(0, -p.height_mm / 2, 0, -p.height_mm / 2 - 6)
        self.rotation_line.setVisible(handles_visible)

    def _moved(self, pos):
        self.placement = replace(self.placement, x_mm=pos.x(), y_mm=-pos.y())
        self._apply()
        self.placement_changed.emit(self.placement)

    # ---- zoom and pan -------------------------------------------------------------------------------------
    @property
    def zoom(self):
        return self._zoom

    def zoom_by(self, factor, anchor=None):
        """Zoom between the whole disc (1) and 12 times closer, keeping the scene point `anchor` (disc mm, y down)
        under the same pixel; by default the centre of the view."""
        z = max(ZOOM_RANGE[0], min(ZOOM_RANGE[1], self._zoom * factor))
        if abs(z - self._zoom) < 1e-9:
            return
        if z <= ZOOM_RANGE[0] + 1e-9:
            self._zoom = ZOOM_RANGE[0]
            self._fit(keep=False)
            return
        view = self.viewport().rect().center()
        anchor = self.mapToScene(view) if anchor is None else anchor
        pixel = self.mapFromScene(anchor)
        k, self._zoom = z / self._zoom, z
        self.scale(k, k)
        self._scroll_area()
        # put the anchor back under its pixel
        shift = self.mapToScene(pixel) - anchor
        self.centerOn(self.mapToScene(view) - shift)

    def zoom_in(self):
        self.zoom_by(ZOOM_STEP)

    def zoom_out(self):
        self.zoom_by(1 / ZOOM_STEP)

    def fit_disc(self):
        """The whole disc in the view, as at the start."""
        self._zoom = ZOOM_RANGE[0]
        self._fit(keep=False)

    def _scroll_area(self):
        """Zoomed in, the view may scroll one viewport beyond the disc on every side, so that any point of the disc
        can stay under the mouse while zooming; at the whole-disc zoom it does not scroll."""
        s = self.transform().m11() or 1.0
        if self._zoom <= ZOOM_RANGE[0] + 1e-9:
            self.setSceneRect(QRectF(-70, -70, 140, 140))
            return
        w, h = self.viewport().width() / s, self.viewport().height() / s
        self.setSceneRect(QRectF(-70 - w, -70 - h, 140 + 2 * w, 140 + 2 * h))

    def _fit(self, keep=True):
        centre = self.mapToScene(self.viewport().rect().center()) if keep and self._zoom > 1 else None
        self.fitInView(QRectF(-66, -66, 132, 132), Qt.KeepAspectRatio)
        if self._zoom > 1:
            self.scale(self._zoom, self._zoom)
        self._scroll_area()
        if self._zoom > 1:
            self.centerOn(centre if centre is not None else QPointF(0, 0))
        else:
            self.centerOn(QPointF(0, 0))

    def wheelEvent(self, event):
        """Ctrl + wheel zooms anywhere; over the empty disc the wheel zooms too. Over an editable picture or frame
        the wheel scales it (Shift: turns it), as before."""
        steps = event.angleDelta().y() / 120.0
        pos = event.position().toPoint()
        over_content = (self.isInteractive() and self.editable and not self.multi and self.content.isVisible()
                        and self.content in self.items(pos))
        if steps and (event.modifiers() & Qt.ControlModifier or not over_content):
            self.zoom_by(ZOOM_STEP ** steps, self.mapToScene(pos))
            event.accept()
            return
        super().wheelEvent(event)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()

    def showEvent(self, e):
        super().showEvent(e)
        self._fit()


class PlacementEditor(QWidget):
    """Numeric controls bound to a DiscCanvas."""
    changed = Signal(object)

    def __init__(self, canvas, parent=None, rotation=True, height=False):
        super().__init__(parent)
        self.canvas = canvas

        def spin(lo, hi, suffix, tip, step=0.1, dec=2):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setSingleStep(step)
            s.setSuffix(suffix)
            s.setToolTip(tip)
            s.setKeyboardTracking(False)
            s.valueChanged.connect(self._edited)
            return s
        self.x = spin(-60, 60, " mm", "Horizontal position of the centre, from the disc centre (right is positive).")
        self.y = spin(-60, 60, " mm", "Vertical position of the centre, from the disc centre (up is positive).")
        self.w = spin(0.5, 120, " mm", "Width. Mouse wheel over the content scales it.")
        self.h = spin(0.5, 120, " mm", "Height.")
        self.r = spin(-360, 360, " \u00b0", "Clockwise rotation. Shift + mouse wheel over the content turns it.", 1.0, 1)
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow("Centre X", self.x)
        form.addRow("Centre Y", self.y)
        form.addRow("Width", self.w)
        self.h_row = height
        if height:
            form.addRow("Height", self.h)
        if rotation:
            form.addRow("Rotation", self.r)
        self.show_rotation = rotation
        buttons = QHBoxLayout()
        center = QPushButton("Centre on disc")
        center.setToolTip("Put the content's centre on the disc's centre.")
        center.clicked.connect(lambda: self._set(x=0.0, y=0.0))
        fit = QPushButton("Fit ring")
        fit.setToolTip("Centre the content and make it as large as the recordable ring's outer circle.")
        fit.clicked.connect(self.fit_ring)
        buttons.addWidget(center)
        buttons.addWidget(fit)
        form.addRow(buttons)
        canvas.placement_changed.connect(self.display)
        self.display(canvas.placement)

    def display(self, p):
        for s, v in ((self.x, p.x_mm), (self.y, p.y_mm), (self.w, p.width_mm), (self.h, p.height_mm),
                     (self.r, p.rotation_deg)):
            s.blockSignals(True)
            if s is self.w or s is self.h:
                s.setMaximum(max(120, v))
            s.setValue(v)
            s.blockSignals(False)
        self.changed.emit(p)

    def _set(self, **kw):
        p = self.canvas.placement
        names = {"x": "x_mm", "y": "y_mm", "w": "width_mm", "h": "height_mm", "r": "rotation_deg"}
        self.canvas.set_placement(replace(p, **{names[k]: v for k, v in kw.items()}), emit=True)

    def _edited(self, *_):
        p = self.canvas.placement
        h = self.h.value() if self.h_row else p.height_mm * (self.w.value() / max(1e-9, p.width_mm))
        self.canvas.set_placement(replace(p, x_mm=self.x.value(), y_mm=self.y.value(), width_mm=self.w.value(),
                                          height_mm=h, rotation_deg=self.r.value()), emit=True)

    def fit_ring(self):
        c = self.canvas
        aspect = c.aspect if c.keep_aspect else (c.placement.height_mm / max(1e-9, c.placement.width_mm))
        # the largest rectangle of this aspect inside the outer circle
        w = 2 * c.outer_mm / math.sqrt(1 + aspect * aspect)
        c.set_placement(replace(c.placement, x_mm=0.0, y_mm=0.0, width_mm=w, height_mm=w * aspect, rotation_deg=0.0),
                        emit=True)
