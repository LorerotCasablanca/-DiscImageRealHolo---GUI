"""An eye with a two-dimensional pupil, for places where the tracks are tilted.

realholo.eye samples the pupil along x only and puts every frame's light at the frame's own height: that is what a
track at 12 o'clock does, where the light it scatters across itself fans out vertically. On a whole-disc window
(realholo.window) the tracks are tilted by up to 70 degrees and the fan is tilted with them, so here every channel bit
is a point scatterer and the pupil is a grid:

    U(p) = sum_frames sum_s b(s) exp(i k (|S - L| + |S - E_p|)),        R(Q) = sum_p a(p) U(p) exp(-i k |E_p - Q|)

Summing 1488 bits for every frame and every pupil sample would take days for a few mm2 of disc. Inside a frame the
phase is ph0 + s d1 + s^2 d2 (as eye.eye_geo), and across the pupil only d1 = k (unit vector to the pupil sample) . t
changes noticeably, a single number per sample. So per frame
    G(d1) = sum_s b(s) exp(i (lamp phase(s) + (s - s_mid) d1 + s^2 d2_eye))
is tabulated at M values of d1 spanning the pupil (it is band-limited by the frame's length: M = 48 oversamples it
ten times), and every pupil sample takes U += G(d1(p)) exp(i (k |S_0 - E_p| + s_mid d1(p))) by interpolation, its
own phase in double precision. tests/test_window.py checks this against the plain sum.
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
// one thread per (frame, table sample): G of the module's text. q: lamp ph0, d1, d2 of the frame
extern "C" __global__ void e2_table(const float* q, const signed char* lev, int F, int M, float t_mm, float s_mid,
                                    const float* d1_0, const float* dd, const float* d2e, float* Gre, float* Gim) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)F * M) return;
    int f = (int)(t / M), m = (int)(t % M);
    const float* g = q + 3 * f;
    const signed char* b = lev + (long long)f * 1488;
    float d1e = d1_0[f] + m * dd[f], d2 = g[2] + d2e[f];
    float sr = 0.f, si = 0.f;
    for (int s = 0; s < 1488; s++) {
        float ds = s * t_mm;
        float ph = g[0] + ds * (g[1] + ds * d2) + (ds - s_mid) * d1e;
        ph -= TWO_PI * rintf(ph * (1.f / TWO_PI));
        float sn, cs;
        __sincosf(ph, &sn, &cs);
        float v = (float)b[s];
        sr += v * cs; si += v * sn;
    }
    Gre[t] = sr; Gim[t] = si;
}
// one thread per pupil sample: the sum over the frames
extern "C" __global__ void e2_pupil(const double* Xf, const double* Yf, const double* txf, const double* tyf,
                                    const float* d1_0, const float* inv_dd, const float* Gre, const float* Gim,
                                    int F, int M, const double* px, const double* py, int P, double pz, double k0,
                                    double s_mid, double* Ure, double* Uim) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;
    double x = px[p], y = py[p], sr = 0.0, si = 0.0;
    for (int f = 0; f < F; f++) {
        double dx = Xf[f] - x, dy = Yf[f] - y;
        double rr = sqrt(dx * dx + dy * dy + pz * pz);
        double d1 = k0 * (dx * txf[f] + dy * tyf[f]) / rr;
        float tc = (float)((d1 - (double)d1_0[f]) * (double)inv_dd[f]);
        if (!(tc >= 0.f && tc <= (float)(M - 1))) continue;
        int i = min((int)tc, M - 2);
        float fr = tc - i;
        long long o = (long long)f * M + i;
        double gr = Gre[o] + fr * (Gre[o + 1] - Gre[o]), gi = Gim[o] + fr * (Gim[o + 1] - Gim[o]);
        double ph = fmod(k0 * rr + s_mid * d1, 6.283185307179586);
        double sn, cs;
        sincos(ph, &sn, &cs);
        sr += gr * cs - gi * sn; si += gr * sn + gi * cs;
    }
    Ure[p] = sr; Uim[p] = si;
}
'''
_MOD = None


def _mod():
    global _MOD
    if _MOD is None:
        _MOD = cp.RawModule(code=_SRC, options=("--use_fast_math",))
    return _MOD


def pupil_grid(design, lit_mm, window_mm, safety=1.3):
    """(x, y) offsets from the eye's centre of the samples of a circular pupil, fine enough that the image's aliases
    (period lambda D / spacing) of a lit region lit_mm = (width, height) stay outside an image window_mm."""
    lam, D, a = design.wavelength_mm, design.eye_distance_mm, 0.5 * design.pupil_mm
    n = [max(32, int(math.ceil(safety * 2 * a * 0.5 * (lit + win) / (lam * D) / 8.0)) * 8) for lit, win in zip(lit_mm, window_mm)]
    xs = (np.arange(n[0]) + 0.5) / n[0] * 2 * a - a
    ys = (np.arange(n[1]) + 0.5) / n[1] * 2 * a - a
    X, Y = np.meshgrid(xs, ys)
    ok = X * X + Y * Y <= a * a
    return X[ok], Y[ok], n


class Eye2D:
    """Frames (r, th of their first bit, theta_ref 0) seen by an eye with a two-dimensional pupil."""

    def __init__(self, design, r, th, t_mm, table=48):
        self.d, self.t_mm, self.M = design, t_mm, int(table)
        self.r, self.th = np.asarray(r, dtype=np.float64), np.asarray(th, dtype=np.float64)
        self.X, self.Y = self.r * np.sin(self.th), self.r * np.cos(self.th)
        self.tx, self.ty = np.cos(self.th), -np.sin(self.th)
        self.s_mid = 0.5 * (FRAME_BITS - 1) * t_mm

    def _phase(self, point):
        """ph0 (mod 2 pi), d1, d2 of the path frame's first bit -> point (eye.eye_geo), and the distance."""
        k0 = self.d.k0
        dx, dy = self.X - point[0], self.Y - point[1]
        rr = np.sqrt(dx * dx + dy * dy + point[2] ** 2)
        gg = (dx * self.tx + dy * self.ty) / rr
        cc = (1.0 - gg * gg) / rr - (dx * self.X + dy * self.Y) / (self.r ** 2 * rr)
        return np.mod(k0 * rr, 2 * np.pi), k0 * gg, 0.5 * k0 * cc, rr

    def pupil_field(self, levels, eye_dx_mm, px, py, chunk=20000):
        """U (P,) complex128 (numpy) at the pupil samples (px, py) (offsets from the eye's centre) of an eye moved
        eye_dx_mm sideways. levels(a, b) -> (b - a, 1488) int8 on the card."""
        d = self.d
        k0 = d.k0
        F, M = self.r.size, self.M
        ex, ey, ez = d.eye(eye_dx_mm)
        ph_l, d1_l, d2_l, _ = self._phase(d.lamp())
        _, d1_c, d2_c, rr = self._phase((ex, ey, ez))
        reach = 1.05 * float(np.hypot(px, py).max()) + 0.05
        half = k0 * reach / rr
        d1_0 = (d1_c - half).astype(np.float32)
        dd = (2.0 * half / (M - 1)).astype(np.float32)
        Gre = cp.empty(F * M, dtype=cp.float32)
        Gim = cp.empty(F * M, dtype=cp.float32)
        mod = _mod()
        for a in range(0, F, chunk):
            b = min(F, a + chunk)
            n = (b - a) * M
            q = cp.asarray(np.stack([ph_l[a:b], d1_l[a:b], d2_l[a:b]], 1).astype(np.float32).ravel())
            mod.get_function("e2_table")(((n + 127) // 128,), (128,),
                                         (q, levels(a, b), np.int32(b - a), np.int32(M), np.float32(self.t_mm),
                                          np.float32(self.s_mid), cp.asarray(d1_0[a:b]), cp.asarray(dd[a:b]),
                                          cp.asarray(d2_c[a:b].astype(np.float32)), Gre[a * M:b * M], Gim[a * M:b * M]))
        P = int(np.size(px))
        Ure = cp.zeros(P, dtype=cp.float64)
        Uim = cp.zeros(P, dtype=cp.float64)
        mod.get_function("e2_pupil")(((P + 63) // 64,), (64,),
                                     (cp.asarray(self.X), cp.asarray(self.Y), cp.asarray(self.tx), cp.asarray(self.ty),
                                      cp.asarray(d1_0), cp.asarray((1.0 / dd).astype(np.float32)), Gre, Gim, np.int32(F),
                                      np.int32(M), cp.asarray(ex + np.asarray(px, dtype=np.float64)),
                                      cp.asarray(ey + np.asarray(py, dtype=np.float64)), np.int32(P), np.float64(ez),
                                      np.float64(k0), np.float64(self.s_mid), Ure, Uim))
        return cp.asnumpy(Ure) + 1j * cp.asnumpy(Uim)

    def retina(self, U, px, py, eye_dx_mm, focus_depth_mm, xa, ya):
        """|R|^2 (ya, xa) for an eye focused focus_depth_mm behind the disc; xa, ya: where the line of sight crosses
        the disc (canvas)."""
        d = self.d
        ex, ey, D = d.eye(eye_dx_mm)
        zf = D + focus_depth_mm
        gx, gy = cp.asarray(ex + px), cp.asarray(ey + py)
        u = cp.asarray(U)
        qx = cp.asarray(ex + (np.asarray(xa) - ex) * zf / D)
        out = np.zeros((len(ya), len(xa)))
        for i, yv in enumerate(ya):
            qy = ey + (yv - ey) * zf / D
            dist = cp.sqrt((gx[:, None] - qx[None, :]) ** 2 + (gy[:, None] - qy) ** 2 + zf * zf)
            out[i] = cp.asnumpy(cp.abs((u[:, None] * cp.exp(-1j * cp.mod(d.k0 * dist, 2 * np.pi))).sum(axis=0)) ** 2)
        return out
