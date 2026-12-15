# SPDX-License-Identifier: GPL-3.0-or-later
# Derived from DiscImageStudio 1.5.0: src/DiscImageStudio.App/Services/DesignComposer.cs and
# src/DiscImageStudio.App/ViewModels/DesignLayerViewModel.cs (fit rule)
# (https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio, GPL-3.0-or-later).
"""Placement of the picture on the disc (DIS's Design page, one layer).

DIS renders the design into a square transparent canvas whose side spans twice the outer radius
of the written area (``CanvasOuterRadiusMm``) at 8192 px and hands that PNG to the DVD writer.
This module does the same with Pillow (premultiplied-alpha resampling) instead of WPF, so the
canvas pixels are close to, not identical with, DIS's composite; the DVD bytes generated from
a given canvas are identical. ``fit = "direct"`` skips the canvas and hands the picture file
to the writer unchanged (DIS's generator/CLI behaviour: the shorter side spans the diameter).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image

from .raster import RasterImage, load_rgba

FITS = ("contain", "cover", "direct")
BACKGROUNDS = ("transparent", "white", "black")
GENERATION_CANVAS_PX = 8192   # RingImageQuality.GenerationSize
PREVIEW_CANVAS_PX = 2048      # DesignViewModel.PreviewCompositeSize
MIN_CANVAS_PX = 256
MAX_CANVAS_PX = 8192


@dataclass(frozen=True)
class Placement:
    fit: str = "contain"
    scale: float = 1.0
    rotation_deg: float = 0.0
    offset_x_mm: float = 0.0
    offset_y_mm: float = 0.0
    background: str = "transparent"
    canvas_px: int = GENERATION_CANVAS_PX
    start_angle_deg: float = 0.0   # DvdStreamingOptions.StartAngleDegrees (not used for composing)

    @classmethod
    def from_json(cls, data: dict | None) -> "Placement":
        data = dict(data or {})
        known = {f for f in cls.__dataclass_fields__}
        values = {k: data[k] for k in known if k in data and data[k] is not None}
        placement = cls(**values)
        placement.validate()
        return placement

    def to_json(self) -> dict:
        return asdict(self)

    @property
    def is_identity(self) -> bool:
        return (self.scale == 1.0 and self.rotation_deg == 0.0 and self.offset_x_mm == 0.0
                and self.offset_y_mm == 0.0 and self.background == "transparent")

    def validate(self) -> None:
        if self.fit not in FITS:
            raise ValueError(f"placement.fit must be one of {', '.join(FITS)}.")
        if self.background not in BACKGROUNDS:
            raise ValueError(f"placement.background must be one of {', '.join(BACKGROUNDS)}.")
        for name in ("scale", "rotation_deg", "offset_x_mm", "offset_y_mm", "start_angle_deg"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"placement.{name} must be a finite number.")
        if not 0.01 <= self.scale <= 100:
            raise ValueError("placement.scale must be between 0.01 and 100.")
        if abs(self.offset_x_mm) > 120 or abs(self.offset_y_mm) > 120:
            raise ValueError("placement offsets must be within +-120 mm.")
        if isinstance(self.canvas_px, bool) or int(self.canvas_px) != self.canvas_px or not (
                MIN_CANVAS_PX <= int(self.canvas_px) <= MAX_CANVAS_PX):
            raise ValueError(f"placement.canvas_px must be an integer {MIN_CANVAS_PX}..{MAX_CANVAS_PX}.")
        if self.fit == "direct" and not self.is_identity:
            raise ValueError('placement.fit "direct" hands the file to the writer unchanged: scale must be 1, '
                             'rotation and offsets 0 and the background transparent.')


def compose(source_path: str, placement: Placement, canvas_radius_mm: float,
            canvas_px: int | None = None) -> RasterImage:
    """The raster the writer samples. ``canvas_radius_mm`` is DIS's ``CanvasOuterRadiusMm`` (the outer
    radius of the written area), which is also the writer's sampling radius."""
    placement.validate()
    if placement.fit == "direct":
        return RasterImage.load(source_path)
    size = int(canvas_px or placement.canvas_px)
    rgba = load_rgba(source_path)
    canvas = compose_canvas(rgba, placement, canvas_radius_mm, size)
    image = RasterImage(canvas, None)
    image.source_path = source_path
    return image


def compose_canvas(rgba: np.ndarray, placement: Placement, canvas_radius_mm: float, size: int) -> np.ndarray:
    """Renders one layer as ``DesignComposer.Render`` does: canvas side = 2 R, pixels per mm = N / 2R,
    layer base size from the fit rule, scaled, rotated clockwise about its centre and translated.
    Returns straight RGBA ``(size, size, 4)``."""
    canvas, _ = _render_layer(rgba, placement, canvas_radius_mm, size, clipped=False)
    if placement.background == "transparent":
        return np.asarray(canvas.convert("RGBA"), dtype=np.uint8).copy()
    premultiplied = np.asarray(canvas, dtype=np.uint8).copy()
    if placement.background == "white":
        inverse_alpha = (255 - premultiplied[..., 3]).astype(np.uint16)
        for channel in range(3):
            premultiplied[..., channel] = np.minimum(premultiplied[..., channel] + inverse_alpha, 255)
    premultiplied[..., 3] = 255
    return premultiplied


def _render_layer(rgba, placement, canvas_radius_mm, size, clipped):
    height, width = int(rgba.shape[0]), int(rgba.shape[1])
    diameter = 2.0 * canvas_radius_mm
    pixels_per_mm = size / diameter
    landscape = width >= height
    if placement.fit == "contain":   # DesignLayerViewModel.LoadImage: the larger side spans the diameter
        base_w, base_h = (diameter, diameter * height / width) if landscape else (diameter * width / height, diameter)
    else:                            # cover: the shorter side spans the diameter
        base_w, base_h = (diameter * width / height, diameter) if landscape else (diameter, diameter * height / width)
    w_px = base_w * placement.scale * pixels_per_mm
    h_px = base_h * placement.scale * pixels_per_mm
    layer = Image.fromarray(np.ascontiguousarray(rgba), "RGBA").convert("RGBa")
    if w_px < width or h_px < height:
        target = (max(1, int(round(w_px))), max(1, int(round(h_px))))
        if target != (width, height):
            layer = layer.resize(target, Image.Resampling.LANCZOS)
    w_res, h_res = layer.size
    kx, ky = w_res / w_px, h_res / h_px
    cx = size / 2.0 + placement.offset_x_mm * pixels_per_mm
    cy = size / 2.0 - placement.offset_y_mm * pixels_per_mm      # +y is up on the disc, down on the canvas
    theta = math.radians(placement.rotation_deg)                 # clockwise on the canvas (screen) view
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    x0 = y0 = 0
    x1 = y1 = size
    if clipped:
        rx = (abs(cos_t) * w_px + abs(sin_t) * h_px) / 2
        ry = (abs(sin_t) * w_px + abs(cos_t) * h_px) / 2
        x0, y0 = max(0, math.floor(cx - rx) - 1), max(0, math.floor(cy - ry) - 1)
        x1, y1 = min(size, math.ceil(cx + rx) + 1), min(size, math.ceil(cy + ry) + 1)
        if x1 <= x0 or y1 <= y0:
            return None, (x0, y0)
        cx, cy = cx - x0, cy - y0
    # Canvas continuous coordinates (u, v) -> layer coordinates (Pillow samples pixel centres at +0.5).
    coefficients = (kx * cos_t, kx * sin_t, w_res / 2.0 - kx * (cx * cos_t + cy * sin_t),
                    -ky * sin_t, ky * cos_t, h_res / 2.0 - ky * (-cx * sin_t + cy * cos_t))
    canvas = layer.transform((x1 - x0, y1 - y0), Image.Transform.AFFINE, coefficients,
                             resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0, 0))
    return canvas, (x0, y0)


def collage_layers(placement, count):
    if "layers" not in placement:
        if count != 1:
            raise ValueError("A collage needs one layer placement for each input picture.")
        return None
    layers = placement["layers"]
    if not isinstance(layers, list) or not layers or len(layers) != count:
        raise ValueError("Layer placements must match the input pictures in number and order.")
    for layer in layers:
        for name in ("width_mm", "x_mm", "y_mm", "rotation_deg"):
            v = layer.get(name) if isinstance(layer, dict) else None
            if type(v) not in (int, float) or not math.isfinite(v):
                raise ValueError(f"Every layer needs a finite {name}.")
        if not 0 < layer["width_mm"] <= 120:
            raise ValueError("Layer width must be positive and no larger than the disc.")
        for name in ("flip_h", "flip_v"):
            if not isinstance(layer.get(name, False), bool):
                raise ValueError(f"Layer {name} must be true or false.")
    return layers


def compose_collage(paths, layers, canvas_radius_mm, size):
    """Source-over in list order; only allocate the visible rectangle of each transformed layer. A layer's optional
    flip_h / flip_v mirror the picture about its own axes before it is rotated."""
    canvas = Image.new("RGBA", (size, size))
    for path, spec in zip(paths, layers, strict=True):
        rgba = load_rgba(path)
        if spec.get("flip_h"):
            rgba = rgba[:, ::-1]
        if spec.get("flip_v"):
            rgba = rgba[::-1]
        h, w = rgba.shape[:2]
        scale = (spec["width_mm"] / (2 * canvas_radius_mm)) * max(w, h) / w
        p = Placement(scale=scale, rotation_deg=spec["rotation_deg"], offset_x_mm=spec["x_mm"],
                      offset_y_mm=spec["y_mm"])
        layer, origin = _render_layer(rgba, p, canvas_radius_mm, size, clipped=True)
        if layer is not None:
            canvas.alpha_composite(layer.convert("RGBA"), dest=origin)
    return np.asarray(canvas)
