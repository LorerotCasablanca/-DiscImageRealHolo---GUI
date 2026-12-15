# SPDX-License-Identifier: GPL-3.0-or-later
"""Scalar (one value at a time) transcription of the DiscImageStudio C# reference paths.

Used by the tests to check that the vectorised numpy code returns bit-identical values.
"""
from __future__ import annotations

import math

from dis_classic import layout
from dis_classic.tone import BLACK_SCRAMBLED_BYTE, WHITE_SCRAMBLED_BYTE


def sample_disc(rgba, x_mm: float, y_mm: float, outer_radius_mm: float, binary: bool):
    """``RasterImage.SampleDisc`` (rgba: numpy (H, W, 4) straight RGBA)."""
    height, width = rgba.shape[0], rgba.shape[1]
    scale = (min(width, height) - 1) / (2.0 * outer_radius_mm)
    pixel_x = ((width - 1) / 2.0) + (x_mm * scale)
    pixel_y = ((height - 1) / 2.0) - (y_mm * scale)
    if pixel_x < 0 or pixel_y < 0 or pixel_x > width - 1 or pixel_y > height - 1:
        return 0, 0
    if binary:
        x = int(math.floor(pixel_x + 0.5))
        y = int(math.floor(pixel_y + 0.5))
        return int(rgba[y, x, 2]), 255
    x0 = int(math.floor(pixel_x))
    y0 = int(math.floor(pixel_y))
    x1 = min(x0 + 1, width - 1)
    y1 = min(y0 + 1, height - 1)
    horizontal = pixel_x - x0
    vertical = pixel_y - y0
    acc = [0.0, 0.0, 0.0, 0.0]  # totalAlpha, blue, green, red

    def accumulate(x, y, weight):
        pixel = rgba[y, x]
        weighted_alpha = weight * float(pixel[3])
        acc[0] += weighted_alpha
        acc[1] += weighted_alpha * float(pixel[2])
        acc[2] += weighted_alpha * float(pixel[1])
        acc[3] += weighted_alpha * float(pixel[0])

    accumulate(x0, y0, (1 - horizontal) * (1 - vertical))
    accumulate(x1, y0, horizontal * (1 - vertical))
    accumulate(x0, y1, (1 - horizontal) * vertical)
    accumulate(x1, y1, horizontal * vertical)
    total_alpha = acc[0]
    if total_alpha <= 0:
        return 0, 0
    alpha = min(max(int(round(total_alpha)), 0), 255)  # Python round = banker's, like Math.Round
    inverse_alpha = 1.0 / total_alpha
    blue = acc[1] * inverse_alpha
    green = acc[2] * inverse_alpha
    red = acc[3] * inverse_alpha
    luminance = min(max(int(round((0.2126 * red) + (0.7152 * green) + (0.0722 * blue))), 0), 255)
    return luminance, alpha


def payload_byte(raster, options, geometry, block_index: int, payload_index: int,
                 filler: bytes | None = None) -> int:
    """One byte of ``FastDispersionImageWriter.GenerateBlock`` (read compatibility off)."""
    lba = block_index * layout.SECTOR_COUNT
    channel_bit = lba * layout.CHANNEL_BITS_PER_SECTOR + int(layout.PAYLOAD_CHANNEL_CENTRES[payload_index])
    arc = float(channel_bit) * (options.channel_bit_length_nm * 1e-6)
    radius, angle = geometry.at_arc_length_fast(arc)
    polar = (options.start_angle_degrees * math.pi / 180.0) + (-1.0 * angle)
    x = radius * math.cos(polar)
    y = radius * math.sin(polar)
    luminance, alpha = sample_disc(raster.rgba, x, y, options.sampling_outer_radius_mm,
                                   raster.has_binary_grayscale_palette)
    if alpha < options.alpha_threshold:
        if filler is None:
            raise ValueError("filler needed")
        return filler[payload_index]
    tone = options.tone
    if tone is not None and not tone.is_legacy_binary:
        white = tone.use_white(luminance, lba * layout.PAYLOAD_BYTES_PER_SECTOR + payload_index,
                               options.luminance_threshold)
    else:
        white = luminance >= 128
    q = WHITE_SCRAMBLED_BYTE if white else BLACK_SCRAMBLED_BYTE
    mask = layout.payload_scrambler_mask(lba + layout.PSN_OFFSET)
    return q ^ int(mask[payload_index % layout.PAYLOAD_BYTES_PER_SECTOR])
