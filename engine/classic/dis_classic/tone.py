# SPDX-License-Identifier: GPL-3.0-or-later
# Derived from DiscImageStudio 1.5.0: src/DiscImageStudio.Core/ToneProfile.cs (ToneProfile, ToneDither),
# src/DvdImageSolver/Solver/DvdToneMapping.cs, src/DvdImageSolver/Solver/DvdGrayscalePalette.cs,
# src/DiscImageStudio.Core/BinaryGrayscale.cs (https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio).
"""Tone mapping: source grey -> black (Q = 0xA5) or white (Q = 0x92) DVD texture."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

BLACK_SCRAMBLED_BYTE = 0xA5
WHITE_SCRAMBLED_BYTE = 0x92
TWO_LEVELS = 2
FOUR_LEVELS = 4
MINIMUM_BRIGHTNESS = -64.0
MAXIMUM_BRIGHTNESS = 64.0


def _srgb_linear_values() -> list[float]:
    values = []
    for gray in range(256):
        value = gray / 255.0
        values.append(value / 12.92 if value <= 0.04045 else math.pow((value + 0.055) / 1.055, 2.4))
    return values


_SRGB_LINEAR = _srgb_linear_values()


def round_away_from_zero(value: float) -> float:
    """``Math.Round(value, MidpointRounding.AwayFromZero)`` (modf based, as in .NET)."""
    fraction, integral = math.modf(value)
    if abs(fraction) >= 0.5:
        integral += math.copysign(1.0, fraction)
    return integral


def phase(sample_index: int) -> float:
    """``ToneDither.Phase`` for one index."""
    value = (int(sample_index) * 2654435761) & 0xFFFFFFFF
    value ^= value >> 16
    value = (value * 0x7FEB352D) & 0xFFFFFFFF
    value ^= value >> 15
    value = (value * 0x846CA68B) & 0xFFFFFFFF
    value ^= value >> 16
    return value / 4294967296.0


def phase_array(sample_index: np.ndarray) -> np.ndarray:
    """``ToneDither.Phase`` element-wise; the index is truncated to uint32 as in C#."""
    value = (np.asarray(sample_index).astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    value = value * np.uint32(2654435761)
    value ^= value >> np.uint32(16)
    value *= np.uint32(0x7FEB352D)
    value ^= value >> np.uint32(15)
    value *= np.uint32(0x846CA68B)
    value ^= value >> np.uint32(16)
    return value / 4294967296.0


@dataclass(frozen=True)
class ToneProfile:
    dither_strength: float
    levels: int = TWO_LEVELS
    brightness: float = 0.0
    srgb_linearization: bool = False

    @property
    def is_legacy_binary(self) -> bool:
        return (self.dither_strength <= 0 and self.levels == TWO_LEVELS and self.brightness == 0
                and not self.srgb_linearization)

    @property
    def is_dvd_compatible(self) -> bool:
        return self.levels == TWO_LEVELS

    def validate(self, field_name: str = "tone") -> None:
        if not math.isfinite(self.dither_strength) or not 0 <= self.dither_strength <= 1:
            raise ValueError(f"{field_name}.ditherStrength must be a finite number between 0 and 1.")
        if self.levels not in (TWO_LEVELS, FOUR_LEVELS):
            raise ValueError(f"{field_name}.levels must be 2 or 4.")
        if not math.isfinite(self.brightness) or not MINIMUM_BRIGHTNESS <= self.brightness <= MAXIMUM_BRIGHTNESS:
            raise ValueError(f"{field_name}.brightness must be between -64 and 64.")

    def adjusted_gray(self, gray: int) -> int:
        value = _SRGB_LINEAR[gray] if self.srgb_linearization else gray / 255.0
        value = value + (self.brightness / 255.0)
        value = 0.0 if value < 0.0 else (1.0 if value > 1.0 else value)
        return int(round_away_from_zero(value * 255.0))

    def adjusted_gray_table(self) -> np.ndarray:
        return np.array([self.adjusted_gray(g) for g in range(256)], dtype=np.float64)

    def use_white(self, gray: int, sample_index: int, threshold: float = 128) -> bool:
        if self.is_legacy_binary:
            return gray >= threshold
        strength = 1.0 if self.dither_strength > 1 else self.dither_strength
        shifted = threshold + (strength * 255.0 * (phase(sample_index) - 0.5))
        return self.adjusted_gray(gray) >= shifted

    def to_dis_json(self) -> dict:
        return {"ditherStrength": self.dither_strength, "levels": self.levels,
                "brightness": self.brightness, "srgbLinearization": self.srgb_linearization}


LEGACY_BINARY = ToneProfile(0.0, TWO_LEVELS, 0.0)
PHOTO = ToneProfile(0.75, TWO_LEVELS, 0.0)


class ToneMapper:
    """Vectorised ``DvdToneMapping.UseWhite`` (and the writer's ScrambledForLuminance)."""

    def __init__(self, tone: ToneProfile | None, luminance_threshold: int = 128):
        self.tone = tone
        self.threshold = float(int(luminance_threshold))
        self.dithered = tone is not None and not tone.is_legacy_binary
        if self.dithered:
            strength = 1.0 if tone.dither_strength > 1 else tone.dither_strength
            self._strength255 = strength * 255.0
            self._adjusted = tone.adjusted_gray_table()

    def use_white(self, luminance: np.ndarray, sample_index: np.ndarray) -> np.ndarray:
        """Preview decision (``DvdToneMapping.UseWhite``)."""
        if not self.dithered:
            return luminance >= self.threshold
        shifted = self.threshold + (self._strength255 * (phase_array(sample_index) - 0.5))
        return self._adjusted[luminance] >= shifted

    def white_for_writer(self, luminance: np.ndarray, sample_index: np.ndarray) -> np.ndarray:
        """Writer decision: dithered tones use the threshold; otherwise the fixed 128 palette split."""
        if not self.dithered:
            return luminance >= 128
        shifted = self.threshold + (self._strength255 * (phase_array(sample_index) - 0.5))
        return self._adjusted[luminance] >= shifted

    def white_into(self, luminance: np.ndarray, first_index: int, offsets: np.ndarray, out: np.ndarray,
                   u32: tuple[np.ndarray, np.ndarray], f64: tuple[np.ndarray, np.ndarray],
                   writer: bool = True) -> np.ndarray:
        """Allocation-free decision for indices ``first_index + offsets`` (``offsets`` uint32)."""
        if not self.dithered:
            return np.greater_equal(luminance, 128 if writer else self.threshold, out=out)
        value, shifted = u32
        np.add(offsets, np.uint32(first_index & 0xFFFFFFFF), out=value)      # (uint)sampleIndex
        np.multiply(value, np.uint32(2654435761), out=value)
        np.right_shift(value, np.uint32(16), out=shifted)
        value ^= shifted
        np.multiply(value, np.uint32(0x7FEB352D), out=value)
        np.right_shift(value, np.uint32(15), out=shifted)
        value ^= shifted
        np.multiply(value, np.uint32(0x846CA68B), out=value)
        np.right_shift(value, np.uint32(16), out=shifted)
        value ^= shifted
        threshold, adjusted = f64
        np.multiply(value, 1.0 / 4294967296.0, out=threshold)                 # exact power-of-two scaling
        threshold -= 0.5
        threshold *= self._strength255
        threshold += self.threshold
        np.take(self._adjusted, luminance, out=adjusted, mode="clip")
        return np.greater_equal(adjusted, threshold, out=out)
