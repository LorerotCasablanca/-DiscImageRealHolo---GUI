"""What an eye sees: the field the disc sends into the pupil, computed bit by bit from the channel levels, and the
retinal image for a given accommodation.

Model (scalar, per channel bit s at canvas S, levels b = +-1; the mean reflectance only feeds the specular order):
    U(x_p, ybin) = sum_{bits in ybin} b(s) exp(i k (|S - L| + |S - E_p|)),   E_p = eye centre + (x_p, 0, 0)
the sum over every bit whose frame lies in the vertical retina bin ybin (a vertical bin is ~ the eye's vertical
resolution on the disc; light from different turns inside one bin interferes, as it does for a laser). The tracks
scatter every bit's light over all vertical angles, so a bit is seen at its own height. Horizontally the eye
focused at depth d_f behind the disc sees
    R(xq, ybin) = sum_p a(x_p) U(x_p, ybin) exp(-i k |E_p - Q|),   Q = (xq, ., -d_f)
(the pupil field projected on the converging wave of the point Q: a lens + retina), a(x_p) the chord of the
circular pupil. Images are given in the coordinate where the line of sight crosses the disc plane, so images at
different focus share one scale. Intensities of the source's spectral samples add.

Per frame and pupil sample the phase k(|S - L| + |S - E_p|) is computed in double at the first bit together with
its first and half second derivative along the track (as rh_geo for the lamp); inside the frame single precision.
"""
import math

import numpy as np

from .kernels import FRAME_BITS

try:
    import cupy as cp
except ImportError:                                   # pragma: no cover
    cp = None

_SRC = r'''
#define TWO_PI 6.283185307179586f
// one thread per (frame, pupil sample): phase of lamp -> first bit -> pupil sample and its derivatives (double)
extern "C" __global__ void eye_geo(const double* r_f, const double* th_f, int F, double theta_ref,
                                   const double* lamp, const double* ex, int np, double ey, double ez, double k0,
                                   float* q) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)F * np) return;
    int f = (int)(t / np), p = (int)(t % np);
    double r = r_f[f], phi = th_f[f] - theta_ref;
    double X = r * sin(phi), Y = r * cos(phi);
    double tx = cos(phi), ty = -sin(phi);
    double ph = 0.0, d1 = 0.0, d2 = 0.0;
    for (int w = 0; w < 2; w++) {
        double px = w == 0 ? lamp[0] : ex[p], py = w == 0 ? lamp[1] : ey, pz = w == 0 ? lamp[2] : ez;
        double dx = X - px, dy = Y - py, rr = sqrt(dx * dx + dy * dy + pz * pz);
        double gg = (dx * tx + dy * ty) / rr;
        double cc = (1.0 - gg * gg) / rr - (dx * X + dy * Y) / (r * r * rr);
        ph += k0 * rr; d1 += k0 * gg; d2 += 0.5 * k0 * cc;
    }
    q[3 * t + 0] = (float)fmod(ph, 6.283185307179586); q[3 * t + 1] = (float)d1; q[3 * t + 2] = (float)d2;
}
// one thread per (frame, pupil sample): the frame's contribution, added into its vertical bin
extern "C" __global__ void eye_sum(const float* q, const signed char* lev, const int* ybin, int F, int np, float t_mm,
                                   float* Ure, float* Uim) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)F * np) return;
    int f = (int)(t / np), p = (int)(t % np);
    int yb = ybin[f];
    if (yb < 0) return;
    const float* g = q + 3 * t;
    const signed char* b = lev + (long long)f * 1488;
    float sr = 0.f, si = 0.f;
    for (int s = 0; s < 1488; s++) {
        float ds = s * t_mm;
        float ph = g[0] + ds * (g[1] + ds * g[2]);
        ph -= TWO_PI * rintf(ph * (1.f / TWO_PI));
        float sn, cs;
        __sincosf(ph, &sn, &cs);
        float v = (float)b[s];
        sr += v * cs; si += v * sn;
    }
    atomicAdd(&Ure[(long long)yb * np + p], sr);
    atomicAdd(&Uim[(long long)yb * np + p], si);
}
'''
_MOD = None


def _mod():
    global _MOD
    if _MOD is None:
        _MOD = cp.RawModule(code=_SRC, options=("--use_fast_math",))
    return _MOD


class EyeSim:
    """Pupil fields of one eye position for a set of frames, then retinal images at any focus.

    frames: (r, th) of every frame's first bit (theta_ref 0), levels provider levels(a, b) -> (b - a, 1488) int8
    on the card; y range (canvas) and vertical bin size of the image."""

    def __init__(self, design, r, th, t_mm, y_range, ybin_mm=0.05, n_pupil=256):
        self.d, self.r, self.th, self.t_mm = design, np.asarray(r), np.asarray(th), t_mm
        self.y0, self.y1 = y_range
        self.ybin_mm = ybin_mm
        self.ny = int(math.ceil((self.y1 - self.y0) / ybin_mm))
        self.np = n_pupil
        a = 0.5 * design.pupil_mm
        self.xp = (np.arange(n_pupil) + 0.5) / n_pupil * 2 * a - a
        self.apod = np.sqrt(np.clip(1 - (self.xp / a) ** 2, 0, None))        # chord of the circular pupil
        mid = self.th + 744 * t_mm / self.r
        ym = self.r * np.cos(mid)
        self.ybin_of = np.floor((self.y1 - ym) / ybin_mm).astype(np.int64)  # row 0 at the top
        self.ybin_of[(self.ybin_of < 0) | (self.ybin_of >= self.ny)] = -1

    def pupil_field(self, levels, eye_dx_mm=0.0, wavelength_nm=None, lamp=None, chunk=20000, frame_mask=None,
                    eye_dy_mm=0.0):
        """U (ny, np) complex64 on the card for an eye moved eye_dx_mm sideways; eye_dy_mm: the height of this row
        of pupil samples above the eye's centre (a two-dimensional pupil is a stack of such rows)."""
        d = self.d
        lam = (wavelength_nm or d.wavelength_nm) * 1e-6
        k0 = 2 * math.pi / lam
        lamp = np.asarray(lamp if lamp is not None else d.lamp(), dtype=np.float64)
        ex, ey, ez = d.eye(eye_dx_mm)
        ey += eye_dy_mm
        exs = cp.asarray(ex + self.xp)
        Ure = cp.zeros(self.ny * self.np, dtype=cp.float32)
        Uim = cp.zeros(self.ny * self.np, dtype=cp.float32)
        mod = _mod()
        F = self.r.size
        for a in range(0, F, chunk):
            b = min(F, a + chunk)
            yb = self.ybin_of[a:b].copy()
            if frame_mask is not None:
                yb[~frame_mask[a:b]] = -1
            if np.all(yb < 0):
                continue
            n = b - a
            q = cp.empty(n * self.np * 3, dtype=cp.float32)
            m = n * self.np
            mod.get_function("eye_geo")(((m + 127) // 128,), (128,),
                                        (cp.asarray(self.r[a:b], dtype=cp.float64), cp.asarray(self.th[a:b], dtype=cp.float64),
                                         np.int32(n), np.float64(0.0), cp.asarray(lamp), exs, np.int32(self.np),
                                         np.float64(ey), np.float64(ez), np.float64(k0), q))
            lev = levels(a, b)
            mod.get_function("eye_sum")(((m + 127) // 128,), (128,),
                                        (q, lev, cp.asarray(yb.astype(np.int32)), np.int32(n), np.int32(self.np),
                                         np.float32(self.t_mm), Ure, Uim))
            del q, lev
        return (Ure + 1j * Uim).reshape(self.ny, self.np).astype(cp.complex64)

    def retina(self, U, x_range, nx, focus_depth_mm, eye_dx_mm=0.0, wavelength_nm=None):
        """|R|^2 (ny, nx) numpy: the image for an eye focused focus_depth_mm behind the disc (negative: in front),
        columns = where the line of sight crosses the disc (canvas x)."""
        d = self.d
        lam = (wavelength_nm or d.wavelength_nm) * 1e-6
        k0 = 2 * math.pi / lam
        ex, _, D = d.eye(eye_dx_mm)
        xa = np.linspace(x_range[0], x_range[1], nx)
        zf = D + focus_depth_mm
        xq = ex + (xa - ex) * zf / D                                       # the point on the focus plane
        dx = (ex + self.xp)[:, None] - xq[None, :]
        dist = np.sqrt(dx * dx + zf * zf)
        ph = np.mod(k0 * dist, 2 * np.pi)
        K = cp.asarray((self.apod[:, None] * np.exp(-1j * ph)).astype(np.complex64))
        R = U @ K
        return cp.asnumpy(cp.abs(R) ** 2)


def led_samples(center_nm, fwhm_nm, n, span=1.1):
    """Wavelengths and weights of a Gaussian LED line, n samples over +-span FWHM (95 % of its light)."""
    if n <= 1:
        return [center_nm], [1.0]
    s = fwhm_nm / 2.3548
    lam = center_nm + np.linspace(-span * fwhm_nm, span * fwhm_nm, n)
    w = np.exp(-0.5 * ((lam - center_nm) / s) ** 2)
    return list(lam), list(w / w.sum())


WHITE_LED_NM = (430.0, 690.0)


def white_led_weights(lam_nm):
    """Relative luminous power of a phosphor-converted white LED at the wavelengths (nm): its spectrum (a 452 nm
    blue pump and a broad phosphor peaking at 560 nm, the lamp model of the Disc Diffraction Studio's viewing
    code) times the eye's luminosity function (CIE y of the Wyman, Sloan and Shirley fit). Not normalised."""
    lam = np.asarray(lam_nm, dtype=np.float64)
    blue = np.exp(-0.5 * ((lam - 452.0) / 9.5) ** 2)
    phosphor = np.exp(-0.5 * ((lam - 560.0) / np.where(lam < 560.0, 42.0, 68.0)) ** 2)

    def lobe(mu, s1, s2):
        t = (lam - mu) / np.where(lam < mu, s1, s2)
        return np.exp(-0.5 * t * t)
    ybar = 0.821 * lobe(568.8, 46.9, 40.5) + 0.286 * lobe(530.9, 16.3, 31.1)
    return (0.75 * blue + phosphor) * ybar


def white_led_centroid(lo=WHITE_LED_NM[0], hi=WHITE_LED_NM[1]):
    """The luminous centre of gravity of a white LED, nm: the wavelength a hologram should be designed for so that
    the colours of the light the eye sees are spread evenly about the design."""
    lam = np.linspace(lo, hi, 521)
    w = white_led_weights(lam)
    return float((lam * w).sum() / w.sum())


def white_led_samples(n, lo=WHITE_LED_NM[0], hi=WHITE_LED_NM[1]):
    """Wavelengths and weights (sum 1) of a white LED seen by the eye: n even steps from lo to hi nm."""
    lam = np.linspace(lo, hi, max(int(n), 2))
    w = white_led_weights(lam)
    return list(lam), list(w / w.sum())


def white_sample_count(design, depth_mm, step_mm=0.2, most=31):
    """The spectral samples a white LED needs, as led_sample_count (the span is the whole 430-690 nm band)."""
    smear = abs(depth_mm) * design.carrier_u * (WHITE_LED_NM[1] - WHITE_LED_NM[0]) / design.wavelength_nm
    return int(min(most, max(9, math.ceil(smear / step_mm) + 1)))


def led_sample_count(design, depth_mm, fwhm_nm, span=1.1, step_mm=0.1, most=25):
    """Spectral samples needed for a smooth image: a point depth_mm behind the disc moves by depth u dlambda / lambda
    with the wavelength; neighbouring samples should not move it by more than step_mm (about the eye's resolution)."""
    smear = abs(depth_mm) * design.carrier_u * 2 * span * fwhm_nm / design.wavelength_nm
    return int(min(most, max(5, math.ceil(smear / step_mm) + 1)))
