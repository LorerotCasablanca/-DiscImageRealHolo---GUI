# SPDX-License-Identifier: GPL-3.0-or-later
# Part of the DiscImageStudio 1.5.0 DVD classic port (see NOTICE.md).
"""Checks that numpy's float64 transcendental loops return the C runtime's results.

DiscImageStudio evaluates ``Math.Cos``, ``Math.Sin`` and ``Math.Asinh`` through the C runtime
(UCRT on Windows). Python's ``math`` module uses the same C runtime, so comparing numpy against
``math`` on many arguments detects SIMD replacements (for example SVML on AVX-512 CPUs) that
would change rounding of a few coordinates and therefore a few bytes of the image.
If the check fails, ``classic_worker.py`` restarts itself with ``NPY_DISABLE_CPU_FEATURES`` set to the
AVX-512 features numpy dispatches to (``wide_simd_features``), which keeps numpy on the C runtime path.
The variable is not set unconditionally: numpy warns about features the CPU does not have.
"""
from __future__ import annotations

import math

import numpy as np

_RESULT: dict | None = None


def check_libm_consistency(samples: int = 20000) -> dict:
    global _RESULT
    if _RESULT is not None:
        return _RESULT
    rng = np.random.default_rng(12345)
    angles = np.concatenate([
        -rng.uniform(0, 1.6e5, samples),           # track angles (about 25 000 turns)
        rng.uniform(-2 * math.pi, 2 * math.pi, samples),
        -rng.uniform(0, 1.6e5, samples) + 1.5,
    ])
    asinh_args = rng.uniform(100, 2000, samples)  # r / b for DVD radii and pitch
    mismatches = {}
    for name, np_func, py_func, values in (
            ("cos", np.cos, math.cos, angles),
            ("sin", np.sin, math.sin, angles),
            ("asinh", np.arcsinh, math.asinh, asinh_args),
    ):
        got = np_func(values)
        expected = np.array([py_func(float(v)) for v in values], dtype=np.float64)
        count = int(np.count_nonzero(got != expected))
        if count:
            mismatches[name] = count
    try:
        from numpy._core._multiarray_umath import __cpu_dispatch__ as dispatch  # type: ignore
        dispatch = list(dispatch)
    except Exception:  # pragma: no cover - private numpy API
        dispatch = []
    _RESULT = {"consistent": not mismatches, "mismatches": mismatches, "numpy": np.__version__,
               "numpy_dispatch": dispatch}
    return _RESULT


def wide_simd_features() -> list[str]:
    """Enabled AVX-512 dispatch targets of this numpy build on this CPU."""
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as features  # type: ignore
    except Exception:  # pragma: no cover - private numpy API
        return []
    return sorted(name for name, enabled in features.items() if enabled and name.startswith("AVX512"))
