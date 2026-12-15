# SPDX-License-Identifier: GPL-3.0-or-later
# Derived from DiscImageStudio 1.5.0: src/DvdImageSolver/Solver/RasterImage.cs and
# src/DiscImageStudio.ImageIO/WindowsRasterCodec.cs (https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio).
"""Straight-alpha BGRA raster with DiscImageStudio's disc sampling rules."""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

MAX_PIXELS = 2147483647 // 4
Image.MAX_IMAGE_PIXELS = None


def load_rgba(path: str) -> np.ndarray:
    """Decode the first frame to straight 8-bit RGBA (no colour management, no EXIF rotation),
    like WIC's ``FormatConvertedBitmap(frame, Bgra32)`` in DIS."""
    with Image.open(path) as image:
        image.seek(0)
        width, height = image.size
        if width <= 0 or height <= 0 or width * height > MAX_PIXELS:
            raise ValueError(f"The source image must contain between 1 and {MAX_PIXELS:,} pixels.")
        mode = image.mode
        if mode in ("I;16", "I;16B", "I;16L", "I;16N", "I"):
            values = np.asarray(image, dtype=np.float64)
            if mode == "I" and values.max(initial=0) <= 255:
                gray = np.clip(values, 0, 255).astype(np.uint8)
            else:
                gray = np.clip(np.floor(values / 257.0 + 0.5), 0, 255).astype(np.uint8)
            rgba = np.empty((height, width, 4), dtype=np.uint8)
            rgba[..., 0] = rgba[..., 1] = rgba[..., 2] = gray
            rgba[..., 3] = 255
            return rgba
        if mode != "RGBA":
            image = image.convert("RGBA")
        return np.array(image, dtype=np.uint8)


class SampleWorkspace:
    """Reusable buffers so that sampling ``n`` points allocates nothing per call.

    Each thread needs its own workspace; results returned by ``RasterImage.sample_disc`` with a
    workspace are views into these buffers and are overwritten by the next call.
    """

    _FLOAT_NAMES = ("px", "py", "fx", "fy", "h", "v", "oh", "ov", "w", "wa", "tot", "wb", "wg", "wr", "s")
    _INT_NAMES = ("x0", "y0", "x1", "y1", "off")

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self._arrays = {name: np.empty(self.capacity, dtype=np.float64) for name in self._FLOAT_NAMES}
        self._arrays.update({name: np.empty(self.capacity, dtype=np.intp) for name in self._INT_NAMES})
        self._arrays["pix"] = np.empty(self.capacity, dtype=np.uint32)
        self._arrays["lum"] = np.empty(self.capacity, dtype=np.uint8)
        self._arrays["alpha"] = np.empty(self.capacity, dtype=np.uint8)
        self._arrays["inside"] = np.empty(self.capacity, dtype=bool)
        self._arrays["outside"] = np.empty(self.capacity, dtype=bool)
        self._views: dict[int, dict[str, np.ndarray]] = {}

    def views(self, count: int) -> dict[str, np.ndarray]:
        if count > self.capacity:
            raise ValueError("workspace too small")
        views = self._views.get(count)
        if views is None:
            views = {name: array[:count] for name, array in self._arrays.items()}
            if len(self._views) > 8:
                self._views.clear()
            self._views[count] = views
        return views


class RasterImage:
    """Port of ``DvdImageSolver.Solver.RasterImage`` (vectorised ``SampleDisc``)."""

    def __init__(self, rgba: np.ndarray, source_path: str | None = None, flags: dict | None = None):
        """``flags`` (from ``self.flags`` of an equal raster) skips the whole-image scans."""
        rgba = np.ascontiguousarray(rgba, dtype=np.uint8)
        if rgba.ndim != 3 or rgba.shape[2] != 4:
            raise ValueError("RGBA raster expected")
        self.height, self.width = int(rgba.shape[0]), int(rgba.shape[1])
        if self.width <= 0 or self.height <= 0 or self.width * self.height > MAX_PIXELS:
            raise ValueError(f"The source image must contain between 1 and {MAX_PIXELS:,} pixels.")
        self.source_path = source_path
        self.rgba = rgba
        if flags is None:
            r, g, b, a = rgba[..., 0], rgba[..., 1], rgba[..., 2], rgba[..., 3]
            self.is_opaque = bool(np.all(a == 255))
            self.is_gray = bool(np.array_equal(r, g) and np.array_equal(g, b))
            self.has_binary_grayscale_palette = bool(
                self.is_opaque and self.is_gray and np.all((b == 0) | (b == 255)))
        else:
            self.is_opaque = bool(flags["is_opaque"])
            self.is_gray = bool(flags["is_gray"])
            self.has_binary_grayscale_palette = bool(flags["has_binary_grayscale_palette"])
        # Blue is the grey value used by the binary path; packed RGBA serves bilinear gathers.
        self._blue = (np.ascontiguousarray(rgba[..., 2]).reshape(-1) if self.has_binary_grayscale_palette
                      else None)
        self._packed = rgba.view(np.uint32).reshape(-1)

    @property
    def flags(self) -> dict:
        return {"is_opaque": self.is_opaque, "is_gray": self.is_gray,
                "has_binary_grayscale_palette": self.has_binary_grayscale_palette}

    @classmethod
    def load(cls, path: str) -> "RasterImage":
        return cls(load_rgba(path), os.path.abspath(path))

    def sample_disc(self, x_mm: np.ndarray, y_mm: np.ndarray, outer_radius_mm: float,
                    preserve_discrete_grayscale: bool = True,
                    workspace: SampleWorkspace | None = None) -> tuple[np.ndarray, np.ndarray]:
        """``SampleDisc`` for 1-D arrays; returns ``(luminance, alpha)`` uint8 arrays.

        Without a workspace the results are fresh arrays; with one they are views into it.
        """
        x_mm = np.asarray(x_mm, dtype=np.float64)
        y_mm = np.asarray(y_mm, dtype=np.float64)
        count = x_mm.shape[0]
        own = workspace is None
        if own:
            workspace = SampleWorkspace(max(count, 1))
        b = workspace.views(count)
        lum, alpha = b["lum"], b["alpha"]
        if count == 0:
            return (lum.copy(), alpha.copy()) if own else (lum, alpha)
        width, height = self.width, self.height
        scale = (min(width, height) - 1) / (2.0 * outer_radius_mm)
        px, py = b["px"], b["py"]
        # pixelX = ((Width - 1) / 2.0) + (xMm * scale); pixelY = ((Height - 1) / 2.0) - (yMm * scale)
        np.multiply(x_mm, scale, out=px)
        px += (width - 1) / 2.0
        np.multiply(y_mm, scale, out=py)
        np.subtract((height - 1) / 2.0, py, out=py)
        outside = None
        if not (px.min() >= 0 and py.min() >= 0 and px.max() <= width - 1 and py.max() <= height - 1):
            outside = b["outside"]
            tmp = b["inside"]
            np.less(px, 0, out=outside)
            np.less(py, 0, out=tmp)
            outside |= tmp
            np.greater(px, width - 1, out=tmp)
            outside |= tmp
            np.greater(py, height - 1, out=tmp)
            outside |= tmp
            if outside.all():
                lum.fill(0)
                alpha.fill(0)
                return (lum.copy(), alpha.copy()) if own else (lum, alpha)
            # Any in-range coordinate keeps the gathers valid; these lanes are zeroed below.
            np.copyto(px, 0.0, where=outside)
            np.copyto(py, 0.0, where=outside)

        if preserve_discrete_grayscale and self.has_binary_grayscale_palette:
            fx, fy, x0, y0, off = b["fx"], b["fy"], b["x0"], b["y0"], b["off"]
            np.add(px, 0.5, out=fx)
            np.floor(fx, out=fx)
            np.add(py, 0.5, out=fy)
            np.floor(fy, out=fy)
            np.copyto(x0, fx, casting="unsafe")
            np.copyto(y0, fy, casting="unsafe")
            np.multiply(y0, width, out=off)
            off += x0
            np.take(self._blue, off, out=lum, mode="clip")
            alpha.fill(255)
        else:
            self._bilinear_into(b)
        if outside is not None:
            lum[outside] = 0
            alpha[outside] = 0
        return (lum.copy(), alpha.copy()) if own else (lum, alpha)

    def _bilinear_into(self, b: dict[str, np.ndarray]) -> None:
        width, height = self.width, self.height
        px, py = b["px"], b["py"]
        fx, fy, h, v, oh, ov, w = b["fx"], b["fy"], b["h"], b["v"], b["oh"], b["ov"], b["w"]
        x0, y0, x1, y1, off = b["x0"], b["y0"], b["x1"], b["y1"], b["off"]
        wa, tot, wb, wg, wr, s, pix = b["wa"], b["tot"], b["wb"], b["wg"], b["wr"], b["s"], b["pix"]
        np.floor(px, out=fx)
        np.floor(py, out=fy)
        np.copyto(x0, fx, casting="unsafe")
        np.copyto(y0, fy, casting="unsafe")
        np.add(x0, 1, out=x1)
        np.minimum(x1, width - 1, out=x1)
        np.add(y0, 1, out=y1)
        np.minimum(y1, height - 1, out=y1)
        np.subtract(px, fx, out=h)      # horizontal = pixelX - x0
        np.subtract(py, fy, out=v)      # vertical = pixelY - y0
        np.subtract(1.0, h, out=oh)
        np.subtract(1.0, v, out=ov)
        np.multiply(y0, width, out=y0)  # rows
        np.multiply(y1, width, out=y1)
        tot.fill(0.0)
        wb.fill(0.0)
        gray = self.is_gray
        if not gray:
            wg.fill(0.0)
            wr.fill(0.0)
        pixel_bytes = pix.view(np.uint8).reshape(-1, 4)
        for row, column, first, second in ((y0, x0, oh, ov), (y0, x1, h, ov), (y1, x0, oh, v), (y1, x1, h, v)):
            np.multiply(first, second, out=w)
            np.add(row, column, out=off)
            np.take(self._packed, off, out=pix, mode="clip")
            # weightedAlpha = weight * A; totalAlpha += weightedAlpha; weightedX += weightedAlpha * X
            if self.is_opaque:
                np.multiply(w, 255.0, out=wa)
            else:
                np.multiply(w, pixel_bytes[:, 3], out=wa)
            tot += wa
            np.multiply(wa, pixel_bytes[:, 2], out=s)
            wb += s
            if not gray:
                np.multiply(wa, pixel_bytes[:, 1], out=s)
                wg += s
                np.multiply(wa, pixel_bytes[:, 0], out=s)
                wr += s
        lum, alpha = b["lum"], b["alpha"]
        invalid = b["inside"]
        np.less_equal(tot, 0.0, out=invalid)
        any_invalid = bool(invalid.any())
        with np.errstate(divide="ignore", invalid="ignore"):
            # alpha = (byte)Math.Clamp((int)Math.Round(totalAlpha), 0, 255)
            np.rint(tot, out=s)
            np.clip(s, 0, 255, out=s)
            np.copyto(alpha, s, casting="unsafe")
            np.divide(1.0, tot, out=s)          # inverseAlpha
            wb *= s                             # blue
            if gray:
                # Identical channels give bit-identical red, green and blue.
                np.multiply(wb, 0.2126, out=wr)
                np.multiply(wb, 0.7152, out=wg)
                wr += wg
                np.multiply(wb, 0.0722, out=wg)
                wr += wg
            else:
                wg *= s
                wr *= s
                wr *= 0.2126
                wg *= 0.7152
                wr += wg
                wb *= 0.0722
                wr += wb
            np.rint(wr, out=wr)
            if any_invalid:
                np.copyto(wr, 0.0, where=invalid)
            np.clip(wr, 0, 255, out=wr)
            np.copyto(lum, wr, casting="unsafe")
        if any_invalid:
            alpha[invalid] = 0

    def sample_disc_rgba(self, x_mm: np.ndarray, y_mm: np.ndarray, outer_radius_mm: float) -> np.ndarray:
        """Colour sampling with the same mapping for previews; returns ``(n, 4)`` straight RGBA."""
        x_mm = np.asarray(x_mm, dtype=np.float64)
        y_mm = np.asarray(y_mm, dtype=np.float64)
        scale = (min(self.width, self.height) - 1) / (2.0 * outer_radius_mm)
        px = ((self.width - 1) / 2.0) + (x_mm * scale)
        py = ((self.height - 1) / 2.0) - (y_mm * scale)
        inside = ~((px < 0) | (py < 0) | (px > self.width - 1) | (py > self.height - 1))
        out = np.zeros((px.shape[0], 4), dtype=np.uint8)
        if not inside.any():
            return out
        px = px[inside]
        py = py[inside]
        if self.has_binary_grayscale_palette:
            xi = np.floor(px + 0.5).astype(np.intp)
            yi = np.floor(py + 0.5).astype(np.intp)
            gray = self._blue[yi * self.width + xi]
            out[inside, 0] = out[inside, 1] = out[inside, 2] = gray
            out[inside, 3] = 255
            return out
        x0 = np.floor(px).astype(np.intp)
        y0 = np.floor(py).astype(np.intp)
        x1 = np.minimum(x0 + 1, self.width - 1)
        y1 = np.minimum(y0 + 1, self.height - 1)
        h = px - x0
        v = py - y0
        flat = self.rgba.reshape(-1, 4)
        total = np.zeros(px.shape[0])
        colour = np.zeros((px.shape[0], 3))
        for xs, ys, weight in ((x0, y0, (1 - h) * (1 - v)), (x1, y0, h * (1 - v)),
                               (x0, y1, (1 - h) * v), (x1, y1, h * v)):
            pixel = flat[ys * self.width + xs].astype(np.float64)
            weighted_alpha = weight * pixel[:, 3]
            total += weighted_alpha
            colour += weighted_alpha[:, None] * pixel[:, :3]
        valid = total > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            rgb = np.where(valid[:, None], colour / total[:, None], 0.0)
        block = np.zeros((px.shape[0], 4), dtype=np.uint8)
        block[:, :3] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        block[:, 3] = np.where(valid, np.clip(np.rint(total), 0, 255), 0).astype(np.uint8)
        out[inside] = block
        return out
