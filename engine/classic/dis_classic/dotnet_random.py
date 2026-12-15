# SPDX-License-Identifier: GPL-3.0-or-later
# Part of the DiscImageStudio 1.5.0 DVD classic port (see NOTICE.md).
"""Bit-exact reproduction of ``new System.Random(seed).NextBytes(buffer)`` (.NET 5+ seeded
implementation, i.e. the legacy subtractive generator ``CompatPrng``).

DiscImageStudio fills every DVD ECC block with ``new Random(1 + block * 1_000_003).NextBytes``
before overwriting the picture bytes, so payload bytes outside the picture depend on it.
The generator is the lagged recurrence ``X[n] = f(X[n-55] - X[n-34])`` which is evaluated
here in batches of 34 values for many seeds at once. Arithmetic is done in int32 numpy arrays,
whose silent wrap-around equals C#'s unchecked int arithmetic.
"""
from __future__ import annotations

import numpy as np

_MSEED = 161803398
_INT_MAX = 2147483647
_INT_MIN = -2147483648


def _wrap32(value: int) -> int:
    return ((value + 2**31) & 0xFFFFFFFF) - 2**31


class DotNetRandom:
    """Scalar reference implementation (slow; used by the tests)."""

    def __init__(self, seed: int):
        seed = _wrap32(int(seed))
        seed_array = [0] * 56
        subtraction = _INT_MAX if seed == _INT_MIN else abs(seed)
        mj = _MSEED - subtraction
        seed_array[55] = mj
        mk = 1
        ii = 0
        for _ in range(1, 55):
            ii += 21
            if ii >= 55:
                ii -= 55
            seed_array[ii] = mk
            mk = _wrap32(mj - mk)
            if mk < 0:
                mk += _INT_MAX
            mj = seed_array[ii]
        for _ in range(1, 5):
            for i in range(1, 56):
                n = i + 30
                if n >= 55:
                    n -= 55
                seed_array[i] = _wrap32(seed_array[i] - seed_array[1 + n])
                if seed_array[i] < 0:
                    seed_array[i] += _INT_MAX
        self._seed_array = seed_array
        self._inext = 0
        self._inextp = 21

    def internal_sample(self) -> int:
        loc_inext = self._inext + 1
        if loc_inext >= 56:
            loc_inext = 1
        loc_inextp = self._inextp + 1
        if loc_inextp >= 56:
            loc_inextp = 1
        ret = _wrap32(self._seed_array[loc_inext] - self._seed_array[loc_inextp])
        if ret == _INT_MAX:
            ret -= 1
        if ret < 0:
            ret += _INT_MAX
        self._seed_array[loc_inext] = ret
        self._inext = loc_inext
        self._inextp = loc_inextp
        return ret

    def next_bytes(self, count: int) -> bytes:
        return bytes(self.internal_sample() & 0xFF for _ in range(count))


def initial_states(seeds: np.ndarray) -> np.ndarray:
    """Seed arrays after the constructor, shape ``(55, n)`` int32 holding SeedArray[1..55]."""
    seeds = np.asarray(seeds).astype(np.int64)
    seeds = (((seeds + 2**31) & 0xFFFFFFFF) - 2**31).astype(np.int32)
    n = seeds.shape[0]
    with np.errstate(over="ignore"):
        state = np.zeros((56, n), dtype=np.int32)
        subtraction = np.where(seeds == np.int32(_INT_MIN), np.int32(_INT_MAX), np.abs(seeds)).astype(np.int32)
        mj = (np.int32(_MSEED) - subtraction).astype(np.int32)
        state[55] = mj
        mk = np.ones(n, dtype=np.int32)
        ii = 0
        for _ in range(1, 55):
            ii += 21
            if ii >= 55:
                ii -= 55
            state[ii] = mk
            mk = (mj - mk).astype(np.int32)
            mk = np.where(mk < 0, mk + np.int32(_INT_MAX), mk).astype(np.int32)
            mj = state[ii].copy()
        for _ in range(1, 5):
            for i in range(1, 56):
                k = i + 30
                if k >= 55:
                    k -= 55
                v = (state[i] - state[1 + k]).astype(np.int32)
                state[i] = np.where(v < 0, v + np.int32(_INT_MAX), v)
    return state[1:56]


def next_bytes_many(seeds: np.ndarray, count: int) -> np.ndarray:
    """``new Random(seed).NextBytes(new byte[count])`` for every seed; returns ``(n, count)`` uint8."""
    seeds = np.asarray(seeds)
    n = seeds.shape[0]
    x = np.empty((55 + count, n), dtype=np.int32)
    x[:55] = initial_states(seeds)
    max_value = np.int32(_INT_MAX)
    position = 55
    end = 55 + count
    with np.errstate(over="ignore"):
        while position < end:
            stop = min(position + 34, end)
            d = x[position - 55:stop - 55] - x[position - 34:stop - 34]
            d[d == max_value] -= 1
            d += (d < 0) * max_value
            x[position:stop] = d
            position = stop
    return np.ascontiguousarray((x[55:] & 0xFF).astype(np.uint8).T)
