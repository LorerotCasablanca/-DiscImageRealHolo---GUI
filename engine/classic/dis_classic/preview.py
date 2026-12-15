# SPDX-License-Identifier: GPL-3.0-or-later
# Derived from DiscImageStudio 1.5.0: src/DiscImageStudio.Dvd/DvdTonePreview.cs and
# src/DvdImageSolver/Solver/CalibrationPreviewRenderer.cs (https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio).
"""Preview images.

``render_simulated`` is a port of ``DvdTonePreview.Render`` (forward channel splat average); its
pixels equal DIS's PNG. ``render_target`` and ``render_layout`` are additional pictures for the
GUI that use the same frame: data-side view, +x right, +y up, centre = disc centre.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw

from .geometry import CHANNEL_BITS_PER_SECTOR
from .raster import RasterImage, SampleWorkspace
from .tone import ToneMapper
from .writer import DvdStreamingOptions, StopRequested

DISC_RADIUS_MM = 60.0
CENTRE_HOLE_RADIUS_MM = 7.5
CLAMPING_AREA_RADIUS_MM = 16.5
_CHUNK = 65536


def render_simulated(image: RasterImage, options: DvdStreamingOptions, size: int = 512,
                     samples_per_sector: int = 8, drawing_start_lba: int = 0, drawing_end_lba: int | None = None,
                     progress: Callable[[float, str], None] | None = None,
                     should_stop: Callable[[], bool] | None = None) -> np.ndarray:
    """``DvdTonePreview.Render``: returns the preview as straight RGBA ``(size, size, 4)`` uint8.

    Like DIS, the start angle is not applied: the preview shows the picture's own frame.
    """
    options.validate()
    end = options.output_sectors if drawing_end_lba is None else int(drawing_end_lba)
    start = int(drawing_start_lba)
    if start >= end or end > options.output_sectors:
        raise ValueError("The drawing range must lie inside the disc.")
    if not 64 <= size <= 8192:
        raise ValueError("Preview size must be 64..8192 pixels.")
    if not 1 <= samples_per_sector <= 4096:
        raise ValueError("Preview samples per sector must be 1..4096.")
    fill = end - start
    nm = options.channel_bit_length_nm
    geometry = options.options_geometry()  # generated == actual geometry in DvdTonePreview
    preview_outer = options.output_outer_radius_mm
    sampling_radius = options.sampling_image_outer_radius_mm
    alpha_threshold = int(options.alpha_threshold)
    tone = ToneMapper(options.tone, options.luminance_threshold)
    centre = (size - 1) / 2.0
    mm_per_pixel = (2 * preview_outer) / (size - 1)
    visible_start = start * float(CHANNEL_BITS_PER_SECTOR) * nm * 1e-6
    visible_end = (start + float(fill)) * CHANNEL_BITS_PER_SECTOR * nm * 1e-6
    visible_start_radius = geometry.radius_at_arc_length_fast(visible_start)
    visible_end_radius = geometry.radius_at_arc_length_fast(visible_end)

    total_samples = fill * samples_per_sector
    bits_per_sample = CHANNEL_BITS_PER_SECTOR / float(samples_per_sector)
    first_bit = start * float(CHANNEL_BITS_PER_SECTOR)
    pixels = size * size
    level_sums = np.zeros(pixels, dtype=np.int64)
    alpha_sums = np.zeros(pixels, dtype=np.int64)
    workspace = SampleWorkspace(_CHUNK)
    for lo in range(0, total_samples, _CHUNK):
        if should_stop is not None and should_stop():
            raise StopRequested()
        hi = min(lo + _CHUNK, total_samples)
        k = np.arange(lo, hi, dtype=np.float64)
        bit = first_bit + ((k + 0.5) * bits_per_sample)
        arc = bit * nm * 1e-6
        radius, track_angle = geometry.at_arc_length_fast_array(arc, monotonic=True)
        polar = -1.0 * track_angle
        cos_polar = np.cos(polar)
        sin_polar = np.sin(polar)
        luminance, alpha = image.sample_disc(radius * cos_polar, radius * sin_polar, sampling_radius, True,
                                             workspace)
        keep = alpha >= alpha_threshold
        if not keep.any():
            continue
        pixel_radius = centre * radius / preview_outer
        px = np.rint(centre + (pixel_radius * cos_polar))
        py = np.rint(centre - (pixel_radius * sin_polar))
        keep &= (px >= 0) & (px < size) & (py >= 0) & (py < size)
        if not keep.any():
            continue
        index = py[keep].astype(np.int64) * size + px[keep].astype(np.int64)
        white = tone.use_white(luminance[keep], (bit[keep] / 16.0).astype(np.int64))
        weight = alpha[keep].astype(np.int64)
        level_sums += np.bincount(index, weights=np.where(white, 255, 0) * weight, minlength=pixels).astype(np.int64)
        alpha_sums += np.bincount(index, weights=weight, minlength=pixels).astype(np.int64)
        if progress is not None:
            progress(hi / total_samples, "Rendering the tone preview")

    rows = np.arange(size, dtype=np.float64)
    y_mm = (centre - rows) * mm_per_pixel
    x_mm = (rows - centre) * mm_per_pixel
    radius_mm = np.sqrt((x_mm[None, :] * x_mm[None, :]) + (y_mm[:, None] * y_mm[:, None]))
    visible = ~((radius_mm < visible_start_radius) | (radius_mm > visible_end_radius))
    level_sums = level_sums.reshape(size, size)
    alpha_sums = alpha_sums.reshape(size, size)
    with np.errstate(divide="ignore", invalid="ignore"):
        level = np.where(alpha_sums == 0, 255,
                         np.clip((level_sums + alpha_sums // 2) // np.maximum(alpha_sums, 1), 0, 255))
    out = np.zeros((size, size, 4), dtype=np.uint8)
    out[visible, 0] = out[visible, 1] = out[visible, 2] = level[visible].astype(np.uint8)
    out[visible, 3] = 255
    return out


def _frame_coordinates(size: int, half_width_mm: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Pixel-centre coordinates (mm) of a square frame spanning +-half_width_mm (DIS preview convention)."""
    centre = (size - 1) / 2.0
    mm_per_pixel = (2 * half_width_mm) / (size - 1)
    axis = np.arange(size, dtype=np.float64)
    x = (axis - centre) * mm_per_pixel
    y = (centre - axis) * mm_per_pixel
    return x, y, mm_per_pixel


def _sample_frame(image: RasterImage, options: DvdStreamingOptions, size: int,
                  half_width_mm: float) -> tuple[np.ndarray, np.ndarray]:
    x, y, _ = _frame_coordinates(size, half_width_mm)
    xx = np.broadcast_to(x[None, :], (size, size)).reshape(-1)
    yy = np.broadcast_to(y[:, None], (size, size)).reshape(-1)
    rgba = np.empty((size * size, 4), dtype=np.uint8)
    step = 1 << 18
    for lo in range(0, size * size, step):
        rgba[lo:lo + step] = image.sample_disc_rgba(xx[lo:lo + step], yy[lo:lo + step],
                                                    options.sampling_image_outer_radius_mm)
    radius = np.sqrt(xx * xx + yy * yy).reshape(size, size)
    return rgba.reshape(size, size, 4), radius


def render_target(image: RasterImage, options: DvdStreamingOptions, size: int = 512,
                  outside_alpha: float = 0.25) -> np.ndarray:
    """The picture as the writer samples it, in the frame of ``render_simulated`` (side = 2 x the
    output outer radius). Pixels outside the recorded annulus keep ``outside_alpha`` of their alpha."""
    rgba, radius = _sample_frame(image, options, size, options.output_outer_radius_mm)
    outside = (radius < options.inner_radius_mm) | (radius > options.output_outer_radius_mm)
    alpha = rgba[..., 3]
    alpha[outside] = np.rint(alpha[outside] * outside_alpha).astype(np.uint8)
    return rgba


def render_layout(image: RasterImage, options: DvdStreamingOptions, size: int = 512,
                  start_angle_degrees: float | None = None) -> np.ndarray:
    """A whole 120 mm disc (data-side view) with hub, recordable annulus, the placed picture,
    the start of the track (LBA 0, at ``start_angle_degrees`` counter-clockwise from 3 o'clock in
    the picture frame) and the clockwise direction of the spiral."""
    half = DISC_RADIUS_MM
    rgba, radius = _sample_frame(image, options, size, half)
    inner = options.inner_radius_mm
    out_r = options.output_outer_radius_mm
    geo_r = options.outer_radius_mm
    base = np.zeros((size, size, 4), dtype=np.float64)

    def fill(mask: np.ndarray, colour: tuple[int, int, int, int]) -> None:
        base[mask] = colour

    fill((radius <= DISC_RADIUS_MM), (196, 200, 206, 255))                      # disc body
    fill((radius <= CLAMPING_AREA_RADIUS_MM), (226, 228, 232, 255))            # clamping area / hub
    fill((radius >= inner) & (radius <= geo_r), (150, 156, 166, 255))          # recordable annulus
    fill((radius >= inner) & (radius <= out_r), (120, 126, 138, 255))          # written annulus
    fill((radius < CENTRE_HOLE_RADIUS_MM), (0, 0, 0, 0))                       # centre hole
    picture = rgba.astype(np.float64)
    a = picture[..., 3:4] / 255.0
    inside = ((radius >= inner) & (radius <= out_r))[..., None]
    a = np.where(inside, a, a * 0.25) * (radius <= DISC_RADIUS_MM)[..., None] * (
        radius >= CENTRE_HOLE_RADIUS_MM)[..., None]
    base[..., :3] = picture[..., :3] * a + base[..., :3] * (1 - a)
    base[..., 3:4] = np.maximum(base[..., 3:4], a * 255)
    out = Image.fromarray(np.clip(np.rint(base), 0, 255).astype(np.uint8), "RGBA")

    draw = ImageDraw.Draw(out)
    centre = (size - 1) / 2.0
    scale = (size - 1) / (2 * half)

    def circle(r_mm: float, colour, width: int = 1) -> None:
        r = r_mm * scale
        draw.ellipse((centre - r, centre - r, centre + r, centre + r), outline=colour, width=width)

    circle(DISC_RADIUS_MM, (90, 90, 90, 255))
    circle(inner, (0, 160, 255, 255), 2)
    circle(out_r, (0, 160, 255, 255), 2)
    if geo_r > out_r + 1e-9:
        circle(geo_r, (255, 170, 0, 255), 1)
    angle = math.radians(options.start_angle_degrees if start_angle_degrees is None else start_angle_degrees)

    def point(r_mm: float, polar: float) -> tuple[float, float]:
        return centre + r_mm * scale * math.cos(polar), centre - r_mm * scale * math.sin(polar)

    draw.line([point(inner - 2.0, angle), point(out_r + 1.5, angle)], fill=(230, 30, 30, 255), width=2)
    # Arrow along the track direction (clockwise in this view) just inside the annulus.
    r_arrow = max(inner - 3.5, CLAMPING_AREA_RADIUS_MM + 1.0)
    arc_points = [point(r_arrow, angle - math.radians(d)) for d in range(0, 46, 3)]
    draw.line(arc_points, fill=(230, 30, 30, 255), width=2)
    tip = point(r_arrow, angle - math.radians(48))
    tangent = angle - math.radians(48) - math.pi / 2  # clockwise tangent
    back = (tip[0] - 7 * math.cos(tangent), tip[1] + 7 * math.sin(tangent))
    normal = (math.cos(tangent + math.pi / 2) * 4, -math.sin(tangent + math.pi / 2) * 4)
    draw.polygon([tip, (back[0] + normal[0], back[1] + normal[1]), (back[0] - normal[0], back[1] - normal[1])],
                 fill=(230, 30, 30, 255))
    return np.asarray(out, dtype=np.uint8)


def save_png(rgba: np.ndarray, path: str) -> None:
    Image.fromarray(np.ascontiguousarray(rgba, dtype=np.uint8), "RGBA").save(path, format="PNG")
