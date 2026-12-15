# SPDX-License-Identifier: GPL-3.0-or-later
# Derived from DiscImageStudio 1.5.0, src/DiscImageStudio.Core/DvdTrackGeometry.cs
# (https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio, GPL-3.0-or-later).
"""Spiral track geometry: dr/dtheta = b * (1 + c1 x + c2 x^2 + c3 x^3), x = (r - ri) / (ro - ri).

Every floating-point operation keeps the operand order of the C# original so that results
are bit-identical (IEEE-754 double, no fused multiply-add). The array methods evaluate the
same formulas element-wise with numpy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

CHANNEL_BITS_PER_SECTOR = 38688

_NODES = (0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363)
_WEIGHTS = (0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763)


class PitchResolutionError(ValueError):
    pass


def _clamp(value: float, low: float, high: float) -> float:
    # Math.Clamp: NaN passes through, comparisons are strict.
    if value < low:
        return low
    if value > high:
        return high
    return value


def _hypot(first: float, second: float) -> float:
    first = abs(first)
    second = abs(second)
    maximum = max(first, second)
    if maximum == 0:
        return 0.0
    ratio = min(first, second) / maximum
    return maximum * math.sqrt(1 + ratio * ratio)


def _primitive(radius: float, b: float) -> float:
    return 0.5 * (radius * math.sqrt(radius * radius + b * b) + b * b * math.asinh(radius / b))


def _constant_arc(first: float, second: float, b: float) -> float:
    return (_primitive(second, b) - _primitive(first, b)) / b


def _polynomial(linear: float, quadratic: float, cubic: float, x: float) -> float:
    return ((cubic * x + quadratic) * x + linear) * x + 1


def _positive_on_interval(linear: float, quadratic: float, cubic: float, first: float, last: float) -> bool:
    def positive(x: float) -> bool:
        value = _polynomial(linear, quadratic, cubic, x)
        return math.isfinite(value) and value > 0

    if not positive(first) or not positive(last):
        return False
    scale = max(abs(linear), max(abs(quadratic), abs(cubic)))
    if scale == 0:
        return True
    a = 3 * (cubic / scale)
    b = 2 * (quadratic / scale)
    c = linear / scale

    def check(x: float) -> bool:
        return not (first < x < last) or positive(x)

    if a == 0:
        return b == 0 or check(-c / b)
    discriminant = b * b - 4 * a * c
    if discriminant < 0:
        return True
    q = -0.5 * (b + math.copysign(math.sqrt(discriminant), b))
    if q == 0:
        return check(-b / (2 * a))
    return check(q / a) and check(c / q)


def validate_pitch_coefficients(linear: float, quadratic: float, cubic: float) -> None:
    if (not math.isfinite(linear) or not math.isfinite(quadratic) or not math.isfinite(cubic)
            or not _positive_on_interval(linear, quadratic, cubic, 0.0, 1.0)):
        raise ValueError("Pitch coefficients must be finite and 1 + c1*x + c2*x^2 + c3*x^3 must stay "
                         "positive for 0 <= x <= 1.")


def _hermite(t: float, delta: float, d0: float, d1: float) -> float:
    return t * (d0 + t * (3 * delta - 2 * d0 - d1 + t * (d0 + d1 - 2 * delta)))


def _invert_hermite(value: float, delta: float, d0: float, d1: float) -> float:
    t = _clamp(value / delta, 0.0, 1.0)
    quadratic = 3 * delta - 2 * d0 - d1
    cubic = d0 + d1 - 2 * delta
    for _ in range(4):
        error = t * (d0 + t * (quadratic + t * cubic)) - value
        derivative = d0 + t * (2 * quadratic + 3 * t * cubic)
        t = _clamp(t - error / derivative, 0.0, 1.0)
    return t


@dataclass(frozen=True)
class _Integral:
    length: float
    angle: float
    derivative: float

    def __add__(self, other: "_Integral") -> "_Integral":
        return _Integral(self.length + other.length, self.angle + other.angle,
                         self.derivative + other.derivative)


def _where_clamp(value: np.ndarray, low, high) -> np.ndarray:
    return np.where(value < low, low, np.where(value > high, high, value))


class DvdTrackGeometry:
    """Exact port of DiscImageStudio.Core.DvdTrackGeometry (construction and fast sampling)."""

    def __init__(self, inner_radius_mm: float, outer_radius_mm: float, track_length_mm: float,
                 linear: float = 0.0, quadratic: float = 0.0, cubic: float = 0.0):
        inner_radius_mm = float(inner_radius_mm)
        outer_radius_mm = float(outer_radius_mm)
        track_length_mm = float(track_length_mm)
        linear, quadratic, cubic = float(linear), float(quadratic), float(cubic)
        if not math.isfinite(inner_radius_mm) or inner_radius_mm <= 0:
            raise ValueError("Inner radius must be positive.")
        if not math.isfinite(outer_radius_mm) or outer_radius_mm <= inner_radius_mm:
            raise ValueError("Outer radius must exceed inner radius.")
        if not math.isfinite(track_length_mm) or track_length_mm <= outer_radius_mm - inner_radius_mm:
            raise ValueError("Track length must exceed the radial distance between the two radii.")
        validate_pitch_coefficients(linear, quadratic, cubic)

        self.inner_radius_mm = inner_radius_mm
        self.outer_radius_mm = outer_radius_mm
        self.track_length_mm = track_length_mm
        self._range = outer_radius_mm - inner_radius_mm
        self._linear = linear
        self._quadratic = quadratic
        self._cubic = cubic
        self.is_constant_pitch = linear == 0 and quadratic == 0 and cubic == 0
        self._length_scale = 1.0
        self._segments: list[tuple] = []

        if self.is_constant_pitch:
            low = 1e-15
            high = max(outer_radius_mm, 1.0)
            while _constant_arc(inner_radius_mm, outer_radius_mm, high) > track_length_mm:
                high *= 2
            for _ in range(120):
                middle = (low + high) / 2
                if _constant_arc(inner_radius_mm, outer_radius_mm, middle) > track_length_mm:
                    low = middle
                else:
                    high = middle
            b = (low + high) / 2
            self.radial_growth_per_radian_mm = b
            self._c_inner_sq = inner_radius_mm * inner_radius_mm
            self._c_growth_sq = b * b
            self._c_twice_growth = 2 * b
            self._c_inner_primitive = _primitive(inner_radius_mm, b)
            self.total_angle_radians = self._range / b
            self._build_arrays()
            return

        thin_length = self._integrate(inner_radius_mm, outer_radius_mm, 1.0, thin=True).length
        lower = 0.0
        upper = track_length_mm / thin_length
        inverse_growth = upper
        for _ in range(80):
            value = self._integrate(inner_radius_mm, outer_radius_mm, inverse_growth)
            error = value.length - track_length_mm
            if abs(error) <= track_length_mm * 2e-15:
                break
            if error > 0:
                upper = inverse_growth
            else:
                lower = inverse_growth
            try:
                nxt = inverse_growth - error / value.derivative
            except ZeroDivisionError:
                nxt = math.nan
            if not math.isfinite(nxt) or nxt <= lower or nxt >= upper:
                nxt = lower + (upper - lower) / 2
            if nxt == inverse_growth:
                break
            inverse_growth = nxt
        b = 1 / inverse_growth
        if not math.isfinite(b) or b <= 0:
            raise ValueError("The pitch coefficients cannot be resolved at this track length.")
        self.radial_growth_per_radian_mm = b

        raw: list[list[float]] = []
        self._build_segments(inner_radius_mm, outer_radius_mm, inverse_growth, raw, 0)
        arc = angle = arc_error = angle_error = 0.0
        for seg in raw:
            seg[2] = arc
            seg[3] = angle
            adjusted = seg[4] - arc_error
            nxt = arc + adjusted
            arc_error = (nxt - arc) - adjusted
            arc = nxt
            adjusted = seg[5] - angle_error
            nxt = angle + adjusted
            angle_error = (nxt - angle) - adjusted
            angle = nxt
        self._segments = [tuple(s) for s in raw]
        self._length_scale = track_length_mm / arc
        self.total_angle_radians = angle
        self._build_arrays()

    # ----------------------------------------------------------------- properties
    @property
    def track_pitch_mm(self) -> float:
        return 2 * math.pi * self.radial_growth_per_radian_mm

    @property
    def segment_count(self) -> int:
        return len(self._segments)

    # ----------------------------------------------------------------- construction helpers
    def _shape(self, radius: float) -> float:
        return _polynomial(self._linear, self._quadratic, self._cubic,
                           (radius - self.inner_radius_mm) / self._range)

    def _quadrature(self, first: float, last: float, inverse_growth: float, thin: bool = False) -> _Integral:
        middle = first + (last - first) / 2
        half = (last - first) / 2
        length = angle = derivative = 0.0
        for i in range(4):
            node = _NODES[i]
            weight = _WEIGHTS[i]
            for sign in (-1.0, 1.0):
                radius = middle + sign * half * node
                inverse_shape = 1 / self._shape(radius)
                radial = radius * inverse_shape
                z = inverse_growth * radial
                ds = radial if thin else _hypot(1.0, z)
                length += weight * ds
                angle += weight * inverse_shape * inverse_growth
                if not thin:
                    derivative += weight * radial * (z / ds)
        return _Integral(half * length, half * angle, half * derivative)

    def _integrate(self, first: float, last: float, inverse_growth: float, thin: bool = False) -> _Integral:
        evaluations = [0]
        return self._integrate_adaptive(first, last, inverse_growth, thin, 0, evaluations)

    def _integrate_adaptive(self, first, last, inverse_growth, thin, depth, evaluations) -> _Integral:
        evaluations[0] += 3
        if evaluations[0] > 32768:
            raise PitchResolutionError("The DVD pitch integral exceeded its numerical resolution budget.")
        whole = self._quadrature(first, last, inverse_growth, thin)
        if not math.isfinite(whole.length) or not math.isfinite(whole.angle):
            raise PitchResolutionError("The DVD pitch integral cannot be resolved numerically.")
        middle = first + (last - first) / 2
        left = self._quadrature(first, middle, inverse_growth, thin)
        right = self._quadrature(middle, last, inverse_growth, thin)
        split = left + right
        if (abs(split.length - whole.length) <= abs(split.length) * 8e-15
                and abs(split.angle - whole.angle) <= abs(split.angle) * 8e-15):
            return split
        if depth >= 24 or middle == first or middle == last:
            raise PitchResolutionError("The DVD pitch integral did not converge at the requested accuracy.")
        return (self._integrate_adaptive(first, middle, inverse_growth, thin, depth + 1, evaluations)
                + self._integrate_adaptive(middle, last, inverse_growth, thin, depth + 1, evaluations))

    def _build_segments(self, first, last, inverse_growth, segments, depth) -> None:
        if len(segments) >= 32768:
            raise PitchResolutionError("The pitch curve is too close to zero to resolve numerically.")
        width = last - first
        middle = first + width / 2
        whole = self._quadrature(first, last, inverse_growth)
        left = self._quadrature(first, middle, inverse_growth)
        right = self._quadrature(middle, last, inverse_growth)
        split = left + right
        a0 = inverse_growth / self._shape(first)
        a1 = inverse_growth / self._shape(last)
        s0 = _hypot(1.0, first * a0)
        s1 = _hypot(1.0, last * a1)
        angle_tolerance = 5e-10
        length_tolerance = angle_tolerance * self.inner_radius_mm
        accepted = (abs(split.angle - whole.angle) < angle_tolerance / 16
                    and abs(split.length - whole.length) < length_tolerance / 16)
        i = 1
        while accepted and i <= 3:
            t = i / 4.0
            actual = left if i == 2 else self._quadrature(first, first + width * t, inverse_growth)
            accepted = (abs(_hermite(t, split.angle, width * a0, width * a1) - actual.angle) < angle_tolerance
                        and abs(_hermite(t, split.length, width * s0, width * s1) - actual.length)
                        < length_tolerance)
            i += 1
        if not accepted and depth < 24 and middle != first and middle != last:
            self._build_segments(first, middle, inverse_growth, segments, depth + 1)
            self._build_segments(middle, last, inverse_growth, segments, depth + 1)
            return
        if (not accepted or not math.isfinite(split.length) or not math.isfinite(split.angle)
                or split.length <= 0):
            raise PitchResolutionError("The pitch curve cannot be resolved numerically.")
        # RadiusStart, Width, ArcStart, AngleStart, ArcDelta, AngleDelta, s0, s1, a0, a1
        segments.append([first, width, 0.0, 0.0, split.length, split.angle, s0, s1, a0, a1])

    def _build_arrays(self) -> None:
        if self.is_constant_pitch:
            return
        seg = self._segments
        self._arr_arc_start = np.array([s[2] for s in seg], dtype=np.float64)
        self._arr_radius_start = np.array([s[0] for s in seg], dtype=np.float64)
        self._arr_width = np.array([s[1] for s in seg], dtype=np.float64)
        self._arr_angle_start = np.array([s[3] for s in seg], dtype=np.float64)
        self._arr_arc_delta = np.array([s[4] for s in seg], dtype=np.float64)
        # Products and polynomial coefficients are formed in scalar double precision exactly
        # as the C# call sites do before entering InvertHermite/Hermite.
        sd0 = [s[1] * s[6] for s in seg]
        sd1 = [s[1] * s[7] for s in seg]
        ad0 = [s[1] * s[8] for s in seg]
        ad1 = [s[1] * s[9] for s in seg]
        self._arr_sd0 = np.array(sd0, dtype=np.float64)
        self._arr_sq = np.array([3 * s[4] - 2 * d0 - d1 for s, d0, d1 in zip(seg, sd0, sd1)], dtype=np.float64)
        self._arr_sc = np.array([d0 + d1 - 2 * s[4] for s, d0, d1 in zip(seg, sd0, sd1)], dtype=np.float64)
        self._arr_ad0 = np.array(ad0, dtype=np.float64)
        self._arr_aq = np.array([3 * s[5] - 2 * d0 - d1 for s, d0, d1 in zip(seg, ad0, ad1)], dtype=np.float64)
        self._arr_ac = np.array([d0 + d1 - 2 * s[5] for s, d0, d1 in zip(seg, ad0, ad1)], dtype=np.float64)

    def _find_segment(self, value: float) -> int:
        low, high = 0, len(self._segments) - 1
        while low < high:
            middle = (low + high + 1) // 2
            if self._segments[middle][2] <= value:
                low = middle
            else:
                high = middle - 1
        return low

    # ----------------------------------------------------------------- scalar API
    def _radius_at_constant_arc_length_fast(self, arc_length_mm: float) -> float:
        b = self.radial_growth_per_radian_mm
        radius = _clamp(math.sqrt(self._c_inner_sq + self._c_twice_growth * arc_length_mm),
                        self.inner_radius_mm, self.outer_radius_mm)
        root = math.sqrt(radius * radius + self._c_growth_sq)
        primitive = 0.5 * (radius * root + self._c_growth_sq * math.asinh(radius / b))
        error = (primitive - self._c_inner_primitive) / b - arc_length_mm
        derivative = root / b
        return _clamp(radius - error / derivative, self.inner_radius_mm, self.outer_radius_mm)

    def at_arc_length_fast(self, arc_length_mm: float) -> tuple[float, float]:
        arc_length_mm = float(arc_length_mm)
        if self.is_constant_pitch:
            radius = self._radius_at_constant_arc_length_fast(arc_length_mm)
            return radius, (radius - self.inner_radius_mm) / self.radial_growth_per_radian_mm
        if arc_length_mm <= 0:
            return self.inner_radius_mm, 0.0
        if arc_length_mm >= self.track_length_mm:
            return self.outer_radius_mm, self.total_angle_radians
        if not math.isfinite(arc_length_mm):
            raise ValueError("arc length must be finite")
        unscaled = arc_length_mm / self._length_scale
        s = self._segments[self._find_segment(unscaled)]
        t = _invert_hermite(unscaled - s[2], s[4], s[1] * s[6], s[1] * s[7])
        return s[0] + s[1] * t, s[3] + _hermite(t, s[5], s[1] * s[8], s[1] * s[9])

    def radius_at_arc_length_fast(self, arc_length_mm: float) -> float:
        arc_length_mm = float(arc_length_mm)
        if self.is_constant_pitch:
            return self._radius_at_constant_arc_length_fast(arc_length_mm)
        if arc_length_mm <= 0:
            return self.inner_radius_mm
        if arc_length_mm >= self.track_length_mm:
            return self.outer_radius_mm
        return self.at_arc_length_fast(arc_length_mm)[0]

    def radius_at_arc_length(self, arc_length_mm: float) -> float:
        arc_length_mm = float(arc_length_mm)
        if not math.isfinite(arc_length_mm) or arc_length_mm < 0 or arc_length_mm > self.track_length_mm:
            raise ValueError("arc length outside the track")
        if not self.is_constant_pitch:
            return self.radius_at_arc_length_fast(arc_length_mm)
        b = self.radial_growth_per_radian_mm
        radius = _clamp(math.sqrt(self.inner_radius_mm * self.inner_radius_mm + 2 * b * arc_length_mm),
                        self.inner_radius_mm, self.outer_radius_mm)
        for _ in range(5):
            error = _constant_arc(self.inner_radius_mm, radius, b) - arc_length_mm
            derivative = math.sqrt(radius * radius + b * b) / b
            radius = _clamp(radius - error / derivative, self.inner_radius_mm, self.outer_radius_mm)
        return radius

    # ----------------------------------------------------------------- array API
    def _at_monotonic(self, unscaled: np.ndarray, radius: np.ndarray | None = None,
                      angle: np.ndarray | None = None,
                      work: tuple[np.ndarray, ...] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Non-decreasing arcs strictly inside the track: per-segment slices with scalar
        coefficients (same operations as the gathered path, without the gathers)."""
        starts = self._arr_arc_start
        first = int(np.searchsorted(starts, unscaled[0], side="right")) - 1
        last = int(np.searchsorted(starts, unscaled[-1], side="right")) - 1
        first = max(first, 0)
        last = max(last, 0)
        bounds = [0]
        if last > first:
            bounds.extend(int(v) for v in np.searchsorted(unscaled, starts[first + 1:last + 1], side="left"))
        bounds.append(unscaled.shape[0])
        if radius is None:
            radius = np.empty_like(unscaled)
        if angle is None:
            angle = np.empty_like(unscaled)
        if work is None:
            work = tuple(np.empty_like(unscaled) for _ in range(4))
        for k, segment in enumerate(range(first, last + 1)):
            lo, hi = bounds[k], bounds[k + 1]
            if hi <= lo:
                continue
            arc_start = float(starts[segment])
            delta = float(self._arr_arc_delta[segment])
            d0 = float(self._arr_sd0[segment])
            q = float(self._arr_sq[segment])
            c = float(self._arr_sc[segment])
            twice_q = 2 * q
            value, t, error, derivative = (array[lo:hi] for array in work)
            np.subtract(unscaled[lo:hi], arc_start, out=value)
            np.divide(value, delta, out=t)
            np.maximum(t, 0.0, out=t)
            np.minimum(t, 1.0, out=t)
            for _ in range(4):
                # error = t * (d0 + t * (q + t * c)) - value
                np.multiply(t, c, out=error)
                error += q
                error *= t
                error += d0
                error *= t
                error -= value
                # derivative = d0 + t * (twice_q + (3 * t) * c)
                np.multiply(t, 3.0, out=derivative)
                derivative *= c
                derivative += twice_q
                derivative *= t
                derivative += d0
                error /= derivative
                t -= error
                np.maximum(t, 0.0, out=t)
                np.minimum(t, 1.0, out=t)
            r = radius[lo:hi]
            np.multiply(t, float(self._arr_width[segment]), out=r)
            r += float(self._arr_radius_start[segment])
            a = angle[lo:hi]
            np.multiply(t, float(self._arr_ac[segment]), out=a)
            a += float(self._arr_aq[segment])
            a *= t
            a += float(self._arr_ad0[segment])
            a *= t
            a += float(self._arr_angle_start[segment])
        return radius, angle

    def at_arc_length_fast_into(self, arc: np.ndarray, radius: np.ndarray, angle: np.ndarray,
                                work: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
        """``AtArcLengthFast`` for a non-decreasing 1-D array, written into ``radius``/``angle``.

        ``work`` holds at least five float64 arrays of the same length (scratch space).
        """
        ri, ro = self.inner_radius_mm, self.outer_radius_mm
        if self.is_constant_pitch:
            b = self.radial_growth_per_radian_mm
            w0, w1, w2, w3 = work[:4]
            np.multiply(arc, self._c_twice_growth, out=w0)
            w0 += self._c_inner_sq
            np.sqrt(w0, out=radius)
            np.maximum(radius, ri, out=radius)
            np.minimum(radius, ro, out=radius)
            np.multiply(radius, radius, out=w1)
            w1 += self._c_growth_sq
            np.sqrt(w1, out=w1)                     # root
            np.divide(radius, b, out=w2)
            np.arcsinh(w2, out=w2)
            w2 *= self._c_growth_sq
            np.multiply(radius, w1, out=w3)
            w3 += w2
            w3 *= 0.5                               # primitive
            w3 -= self._c_inner_primitive
            w3 /= b
            w3 -= arc                               # error
            w1 /= b                                 # derivative
            w3 /= w1
            radius -= w3
            np.maximum(radius, ri, out=radius)
            np.minimum(radius, ro, out=radius)
            np.subtract(radius, ri, out=angle)
            angle /= b
            return radius, angle
        if arc.shape[0] and arc[0] > 0 and arc[-1] < self.track_length_mm:
            unscaled = work[4]
            np.divide(arc, self._length_scale, out=unscaled)
            return self._at_monotonic(unscaled, radius, angle, work[:4])
        r, a = self.at_arc_length_fast_array(arc)
        radius[...] = r
        angle[...] = a
        return radius, angle

    def at_arc_length_fast_array(self, arc_length_mm: np.ndarray,
                                 monotonic: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Element-wise ``AtArcLengthFast`` (bit-identical to the scalar path).

        ``monotonic=True`` promises a non-decreasing 1-D input (as in the writer and previews).
        """
        arc = np.asarray(arc_length_mm, dtype=np.float64)
        ri, ro = self.inner_radius_mm, self.outer_radius_mm
        if self.is_constant_pitch:
            b = self.radial_growth_per_radian_mm
            radius = np.sqrt(self._c_inner_sq + self._c_twice_growth * arc)
            radius = _where_clamp(radius, ri, ro)
            root = np.sqrt(radius * radius + self._c_growth_sq)
            primitive = 0.5 * (radius * root + self._c_growth_sq * np.arcsinh(radius / b))
            error = (primitive - self._c_inner_primitive) / b - arc
            derivative = root / b
            radius = _where_clamp(radius - error / derivative, ri, ro)
            return radius, (radius - ri) / b

        if not np.all(np.isfinite(arc)):
            raise ValueError("arc length must be finite")
        unscaled = arc / self._length_scale
        if monotonic and arc.ndim == 1 and arc.size and arc[0] > 0 and arc[-1] < self.track_length_mm:
            return self._at_monotonic(unscaled)
        index = np.searchsorted(self._arr_arc_start, unscaled, side="right") - 1
        np.maximum(index, 0, out=index)
        value = unscaled - self._arr_arc_start[index]
        delta = self._arr_arc_delta[index]
        d0 = self._arr_sd0[index]
        q = self._arr_sq[index]
        c = self._arr_sc[index]
        t = _where_clamp(value / delta, 0.0, 1.0)
        twice_q = 2 * q
        for _ in range(4):
            error = t * (d0 + t * (q + t * c)) - value
            derivative = d0 + t * (twice_q + 3 * t * c)
            t = _where_clamp(t - error / derivative, 0.0, 1.0)
        radius = self._arr_radius_start[index] + self._arr_width[index] * t
        angle = self._arr_angle_start[index] + t * (self._arr_ad0[index]
                                                    + t * (self._arr_aq[index] + t * self._arr_ac[index]))
        low = arc <= 0
        high = arc >= self.track_length_mm
        if low.any() or high.any():
            radius = np.where(low, ri, np.where(high, ro, radius))
            angle = np.where(low, 0.0, np.where(high, self.total_angle_radians, angle))
        return radius, angle


def dvd_track_length_mm(total_sectors: int, channel_bit_nm: float, order: str = "sampler") -> float:
    """Track length with the operand order of a given DIS call site.

    ``sampler``: PayloadImageSampler, ``T * 38688.0 * (nm * 1e-6)``.
    ``options``: DvdStreamingOptions / CalibrationPreviewRenderer, ``T * 38688.0 * nm * 1e-6``.
    """
    if order == "sampler":
        return total_sectors * float(CHANNEL_BITS_PER_SECTOR) * (channel_bit_nm * 1e-6)
    return total_sectors * float(CHANNEL_BITS_PER_SECTOR) * channel_bit_nm * 1e-6
