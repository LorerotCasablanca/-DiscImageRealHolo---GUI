# SPDX-License-Identifier: GPL-3.0-or-later
# Derived from DiscImageStudio 1.5.0: src/DiscImageStudio.Imaging/GrayscaleDither.cs and
# src/DiscImageStudio.Imaging/FourLevelDither.cs (https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio).
"""Serpentine Floyd-Steinberg dithering to an ordered grey palette (``GrayscaleDither.ProcessPixels``).

DIS uses this for its CD palettes (binary, three and four levels); the DVD writer does not use
it (DVD pictures are toned per codeword by ``tone.ToneMapper``). It is ported so DIS's dither
test vectors can be checked and for a later CD port. The loop is sequential by nature and
written in plain Python: fine for previews and tests, slow for very large pictures.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

BINARY_LEVELS = (0, 255)
THREE_LEVELS = (0, 85, 255)
FOUR_LEVELS = (0, 85, 170, 255)


def _linear_srgb_levels() -> list[float]:
    levels = []
    for value in range(256):
        encoded = value / 255.0
        levels.append(255.0 * (encoded / 12.92 if encoded <= 0.04045 else math.pow((encoded + 0.055) / 1.055, 2.4)))
    return levels


LINEAR_SRGB_LEVELS = _linear_srgb_levels()


def validate_levels(levels: Sequence[int]) -> None:
    if len(levels) < 2:
        raise ValueError("At least two gray levels are required.")
    for index in range(1, len(levels)):
        if not 0 <= levels[index - 1] < levels[index] <= 255:
            raise ValueError("Gray levels must be distinct and sorted from dark to light.")


def process_pixels(bgra, width: int, height: int, levels: Sequence[int] = FOUR_LEVELS,
                   linearize_srgb: bool = False, should_stop: Callable[[], bool] | None = None) -> np.ndarray:
    """Dithers tightly packed straight-alpha BGRA bytes; returns ``width * height`` palette bytes.

    Luminance uses Rec. 709 weights in encoded space (or in linear light with ``linearize_srgb``),
    composited against white; ties go to the lighter level; diffusion outside the image is dropped.
    """
    levels = [int(v) for v in levels]
    validate_levels(levels)
    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be positive.")
    data = bytes(np.ascontiguousarray(bgra, dtype=np.uint8).reshape(-1)) if not isinstance(
        bgra, (bytes, bytearray)) else bytes(bgra)
    if len(data) != width * height * 4:
        raise ValueError("The BGRA buffer must contain exactly width x height x 4 bytes.")
    lin = LINEAR_SRGB_LEVELS
    working = [lin[v] if linearize_srgb else float(v) for v in levels]
    thresholds = [(working[i] + working[i + 1]) / 2.0 for i in range(len(working) - 1)]
    last = len(working) - 1
    output = bytearray(width * height)
    current = [0.0] * (width + 2)
    following = [0.0] * (width + 2)
    w7, w3, w5, w1 = 7.0 / 16.0, 3.0 / 16.0, 5.0 / 16.0, 1.0 / 16.0
    for y in range(height):
        if should_stop is not None and should_stop():
            raise InterruptedError("Dithering cancelled.")
        direction = 1 if (y & 1) == 0 else -1
        row_start = y * width
        x = 0 if direction > 0 else width - 1
        for _ in range(width):
            pixel = row_start + x
            offset = pixel * 4
            if linearize_srgb:
                luminance = (0.2126 * lin[data[offset + 2]]) + (0.7152 * lin[data[offset + 1]]) + (
                    0.0722 * lin[data[offset]])
            else:
                luminance = ((2126 * data[offset + 2]) + (7152 * data[offset + 1]) + (722 * data[offset])) / 10000.0
            on_white = 255.0 - ((255.0 - luminance) * data[offset + 3] / 255.0)
            slot = x + 1
            adjusted = on_white + current[slot]
            index = last
            for i, threshold in enumerate(thresholds):
                if adjusted < threshold:
                    index = i
                    break
            output[pixel] = levels[index]
            error = adjusted - working[index]
            current[slot + direction] += error * w7
            following[slot - direction] += error * w3
            following[slot] += error * w5
            following[slot + direction] += error * w1
            x += direction
        current, following = following, [0.0] * (width + 2)
    return np.frombuffer(bytes(output), dtype=np.uint8).copy()


def process_rgba(rgba: np.ndarray, levels: Sequence[int] = FOUR_LEVELS, linearize_srgb: bool = False,
                 should_stop: Callable[[], bool] | None = None) -> np.ndarray:
    """``process_pixels`` for a straight RGBA array ``(h, w, 4)``; returns the grey image ``(h, w)``."""
    rgba = np.asarray(rgba, dtype=np.uint8)
    height, width = int(rgba.shape[0]), int(rgba.shape[1])
    bgra = rgba[..., [2, 1, 0, 3]]
    return process_pixels(bgra, width, height, levels, linearize_srgb, should_stop).reshape(height, width)
