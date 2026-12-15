"""Disc-plane geometry shared by the editor and the mixed DVD writer (mm, right/up)."""
import math


def overlaps(photo, box):
    """Separating-axis test: touching edges do not overlap; transparent margins reserve space too."""
    x0, x1, y0, y1 = box
    dx, dy = photo["x_mm"] - (x0 + x1) / 2, photo["y_mm"] - (y0 + y1) / 2
    a, b = (x1 - x0) / 2, (y1 - y0) / 2
    w, h = photo["width_mm"] / 2, photo["height_mm"] / 2
    t = math.radians(photo["rotation_deg"])
    c, s = math.cos(t), math.sin(t)
    return (abs(dx) < a + w * abs(c) + h * abs(s) and abs(dy) < b + w * abs(s) + h * abs(c)
            and abs(c * dx - s * dy) < w + a * abs(c) + b * abs(s)
            and abs(s * dx + c * dy) < h + a * abs(s) + b * abs(c))
