"""The whole disc as one window on a scene.

A patch hologram (realholo.fit) keeps every footprint inside the recordable ring. Here the scene and the hologram are
thought of on the full circle, hub included, and only what falls on the recordable ring is written, as when the middle
of an analogue hologram is covered: every eye sees the scene through the part of the ring its lines of sight cross.

What the disc allows, with the eyes in front of the hub and the lamp to their right:

  * the light is steered along the track only, u = (l + e) . t. A point of the disc works for an eye when |u| there
    is a grating period the recorder can write. u goes as the cosine of the angle from 12 (and 6) o'clock: it is
    largest where the track runs along the line between the eyes and falls to zero at 3 and 9 o'clock, where the
    track is vertical. The window is therefore two fans, above and below the hub, and two dark wedges at the sides;
    the bottom fan uses the same periods with the opposite sign of u.
  * EFFICIENCY: the share of a frame's light the EFMPlus Viterbi search puts on a fringe of a given u, measured on
    single fringes (and on 8 superposed ones: the same): flat from u = 0.30 to 0.76, 73 % of that at 0.269 (the
    lower end of the patch holograms' band), a half at 0.22, a third at 0.18. The window uses what is above u_lo
    (0.19) and lets the picture fade towards the wedges as the efficiency does: the targets carry it (support).
  * the upper end stays where the patch holograms have it: the lamp angle is set so that the largest |u| any eye of
    the eyebox needs is engine.band_limits' upper limit (fit_carrier).
  * DARK FILLER by zone (zone, DARK_PLANS). Frames with nothing lit carry a periodic filler whose light must miss
    the eyes. The patch holograms' 80 A0 5B has lines at u = 0.254 and 0.660: clean where every eye of the eyebox
    has |u| between them (zone 0: within about 47 degrees of 12 and 6 o'clock). Elsewhere (zone 1: the outer parts
    of the fans and the wedges) |u| is below 0.52 for every eye, and the filler is the byte 6F repeated: a pure
    4T / 4T grating, all its light at u = 0.61 (85 %) and 1.83, nothing below. Found by exhaustive search over
    the 3-byte cycles of safe bytes that start and end in state 1 without trailing zeros.
"""
import dataclasses

import numpy as np

from dvdgrating.holo.cprime import FILLER

from .config import tangential_u
from .engine import DARK_PLAN, band_limits

# share of a frame's light on a single fringe of u (650 nm, 96 frames each, cprime.search with 81 of 91 bytes ours)
_EFF_U = np.array([0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.269, 0.30, 0.35, 0.76, 0.80, 0.84])
_EFF_S = np.array([0.0466, 0.0544, 0.0660, 0.0682, 0.0751, 0.0898, 0.1080, 0.1313, 0.1513, 0.1740, 0.2225, 0.2821,
                   0.3069, 0.3069, 0.2239, 0.1670])
ZONE_CYCLES = ((0x80, 0xA0, 0x5B), (0x6F, 0x6F, 0x6F))


def efficiency(u, wavelength_nm=650.0):
    """Light a frame puts on a fringe of |u|, relative to the flat part of the band (the table is in grating periods:
    another wavelength moves it in u)."""
    v = np.abs(np.asarray(u, dtype=np.float64)) * (650.0 / wavelength_nm)
    return np.interp(v, _EFF_U, _EFF_S / _EFF_S.max(), left=0.0, right=0.0)


def _dark_plan(cycle):
    p = np.array([[cycle[k % 3] for k in range(91)] for _ in range(26)], dtype=np.uint8)
    p[0, 12:15] = FILLER                      # as engine.DARK_PLAN: the three bytes that resync the modulator
    p[24, 12:15] = FILLER
    return p


DARK_PLANS = np.stack([DARK_PLAN, _dark_plan(ZONE_CYCLES[1])])            # (zone, kind, byte)
assert np.array_equal(DARK_PLANS[0], _dark_plan(ZONE_CYCLES[0]))


@dataclasses.dataclass
class Band:
    u_lo: float                 # the window ends where |u| falls below this
    u_hi: float                 # largest |u| the hologram uses (the lamp angle is fitted to it)
    u_clean: float              # zone 0 (filler 80 A0 5B) where every eye of the eyebox has |u| above this
    ring_margin_mm: float = 0.2

    @classmethod
    def of(cls, design, preset, u_lo=0.19):
        lo, hi = band_limits(design.wavelength_nm, preset.channel_bit_nm)
        return cls(u_lo=float(u_lo), u_hi=float(hi), u_clean=float(lo))

    def to_json(self):
        return dataclasses.asdict(self)


def u_abs(design, X, Y, eye_x):
    """|u| at canvas points for an eye eye_x mm to the side of the hub's axis."""
    return np.abs(tangential_u(X, Y, design.eye(eye_x), design.lamp()))


def _ring_grid(preset, step=1.0):
    g = np.arange(-preset.outer_mm, preset.outer_mm + 1e-9, step)
    X, Y = np.meshgrid(g, g)
    r = np.hypot(X, Y)
    ok = (r >= preset.inner_mm) & (r <= preset.outer_mm)
    return X[ok], Y[ok]


def fit_carrier(design, preset, band):
    """The design with its lamp angle such that the largest |u| over the ring, for the eyes of the eyebox, is
    band.u_hi."""
    X, Y = _ring_grid(preset)
    for _ in range(8):
        top = max(float(u_abs(design, X, Y, ex).max()) for ex in design.eyebox_rel)
        if abs(top - band.u_hi) < 2e-5:
            break
        design = dataclasses.replace(design, carrier_u=round(design.carrier_u + band.u_hi - top, 5))
    return design


def in_ring(preset, band, X, Y):
    r = np.hypot(X, Y)
    return (r >= preset.inner_mm + band.ring_margin_mm) & (r <= preset.outer_mm - band.ring_margin_mm)


def sees(design, preset, band, X, Y, eye_x):
    """bool: the eye at eye_x can get the hologram's light from canvas points (X, Y): they are on the recordable ring
    and |u| is in the band."""
    u = u_abs(design, X, Y, eye_x)
    return in_ring(preset, band, X, Y) & (u >= band.u_lo) & (u <= band.u_hi + 1e-4)


def support(design, preset, band, x, d, ycr, eyes):
    """(N, K) float32: for every point (design x, depth d > 0 behind the disc, crossing height ycr) and every eye
    position, the efficiency of the place on the disc through which that eye sees the point; 0 where it cannot (hub,
    outside the disc, a grating period outside the band)."""
    D = design.eye_distance_mm
    x, d, ycr = (np.asarray(v, dtype=np.float64) for v in (x, d, ycr))
    out = np.zeros((x.size, len(eyes)), dtype=np.float32)
    k = d / (D + d)
    for i, ex in enumerate(eyes):
        X = x + (ex - x) * k
        u = u_abs(design, X, ycr, ex)
        ok = in_ring(preset, band, X, ycr) & (u >= band.u_lo) & (u <= band.u_hi + 1e-4)
        out[:, i] = np.where(ok, efficiency(u, design.wavelength_nm), 0.0)
    return out


def zone(design, band, X, Y):
    """Dark-filler zone of canvas points: 0 where every eye of the eyebox has |u| >= band.u_clean, else 1."""
    lo, hi = design.eyebox_rel
    u0, u1 = (tangential_u(X, Y, design.eye(e), design.lamp()) for e in (lo, hi))
    same_side = u0 * u1 > 0
    return np.where(same_side & (np.minimum(np.abs(u0), np.abs(u1)) >= band.u_clean), 0, 1).astype(np.uint8)


def fan_angles(design, band, radius_mm=40.0, eye_x=0.0):
    """Half-angles (degrees from 12 o'clock) at which the window's top fan ends for an eye, and at which it has
    faded to 73 % (|u| = band.u_clean): at that radius, on the lamp's side and on the other side."""
    a = np.radians(np.arange(0.0, 90.0, 0.05))
    out = {}
    for name, sign in (("lamp_side", 1.0), ("far_side", -1.0)):
        u = u_abs(design, sign * radius_mm * np.sin(a), radius_mm * np.cos(a), eye_x)
        end = a[u >= band.u_lo]
        full = a[u >= band.u_clean]
        out[name] = {"ends_deg": round(float(np.degrees(end.max())), 1) if end.size else 0.0,
                     "full_deg": round(float(np.degrees(full.max())), 1) if full.size else 0.0}
    return out
