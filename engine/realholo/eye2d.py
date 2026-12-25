"""An eye with a two-dimensional pupil, for places where the tracks are tilted.

realholo.eye samples the pupil along x only and puts every frame's light at the frame's own height: that is what a
track at 12 o'clock does, where the light it scatters across itself fans out vertically. On a whole-disc window
(realholo.window) the tracks are tilted by up to 70 degrees and the fan is tilted with them, so here every channel bit
is a point scatterer and the pupil is a grid:

    U(p) = sum_frames sum_s b(s) exp(i k (|S - L| + |S - E_p|)),        R(Q) = sum_p a(p) U(p) exp(-i k |E_p - Q|)

Summing 1488 bits for every frame and every pupil sample would take days for a few mm2 of disc. Inside a frame the
phase is ph0 + s d1 + s^2 d2 (as eye.eye_sum), and across the pupil only d1 = k (unit vector to the pupil sample) . t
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
// Each block row processes a separate slice of the frames, reduced in double precision.
extern "C" __global__ void e2_pupil(const double* Xf, const double* Yf, const double* txf, const double* tyf,
                                    const float* d1_0, const float* inv_dd, const float* Gre, const float* Gim,
                                    int F, int M, const double* px, const double* py, int P, double pz, double k0,
                                    double s_mid, double2* partial) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;
    double x = px[p], y = py[p], sr = 0.0, si = 0.0;
    int begin = blockIdx.y * F / gridDim.y, end = (blockIdx.y + 1) * F / gridDim.y;
    for (int f = begin; f < end; f++) {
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
    partial[blockIdx.y * P + p] = make_double2(sr, si);
}

extern "C" __global__ void e2_retina(const double2* u, const double* gx, const double* gy, int P,
                                     const double* qx, const double* qy, int nx, double z2, double k0, double* out) {
    int pixel = blockIdx.x, t = threadIdx.x;
    double x = qx[pixel % nx], y = qy[pixel / nx];
    double sr = 0., si = 0.;
    for (int p = t; p < P; p += blockDim.x) {
        double dx = gx[p] - x, dy = gy[p] - y;
        double r = sqrt(__dadd_rn(dx * dx, dy * dy) + z2);
        double sn, cs;
        sincos(fmod(k0 * r, 6.283185307179586), &sn, &cs);
        sr += u[p].x * cs + u[p].y * sn;
        si += u[p].y * cs - u[p].x * sn;
    }
    extern __shared__ double2 sum[];
    sum[t] = make_double2(sr, si);
    __syncthreads();
    for (int step = blockDim.x / 2; step; step /= 2) {
        if (t < step) {
            sum[t].x += sum[t + step].x;
            sum[t].y += sum[t + step].y;
        }
        __syncthreads();
    }
    if (t == 0) out[pixel] = sum[0].x * sum[0].x + sum[0].y * sum[0].y;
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
        """ph0 (mod 2 pi), d1, d2 of the path frame's first bit -> point (eye.eye_sum), and the distance."""
        k0 = self.d.k0
        dx, dy = self.X - point[0], self.Y - point[1]
        rr = np.sqrt(dx * dx + dy * dy + point[2] ** 2)
        gg = (dx * self.tx + dy * self.ty) / rr
        cc = (1.0 - gg * gg) / rr - (dx * self.X + dy * self.Y) / (self.r ** 2 * rr)
        return np.mod(k0 * rr, 2 * np.pi), k0 * gg, 0.5 * k0 * cc, rr

    def pupil_field(self, levels, eye_dx_mm, px, py, chunk=20000):
        """U (P,) complex128 (numpy) at the pupil samples (px, py) (offsets from the eye's centre) of an eye moved
        eye_dx_mm sideways. levels(a, b) -> (b - a, 1488) int8 on the card."""
        return cp.asnumpy(self.pupil_fields(levels, [eye_dx_mm], px, py, chunk)[0])

    def pupil_fields(self, levels, eyes, px, py, chunk=20000):
        """Complex128 fields on the card, sharing each chunk's recording chain across eyes."""
        d = self.d
        k0 = d.k0
        F, M = self.r.size, self.M
        lamp = np.stack(self._phase(d.lamp())[:3], axis=1).astype(np.float32)
        reach = 1.05 * float(np.hypot(px, py).max()) + 0.05
        params = []
        for dx in eyes:
            ex, ey, ez = d.eye(dx)
            _, d1_c, d2_c, rr = self._phase((ex, ey, ez))
            half = k0 * reach / rr
            params.append((cp.asarray(ex + np.asarray(px, dtype=np.float64)), cp.asarray(ey + np.asarray(py, dtype=np.float64)),
                           np.float64(ez), (d1_c - half).astype(np.float32), (2 * half / (M - 1)).astype(np.float32),
                           d2_c.astype(np.float32)))
        P = int(np.size(px))
        fields = cp.zeros((len(eyes), P), dtype=cp.complex128)
        mod = _mod()
        table, pupil = mod.get_function("e2_table"), mod.get_function("e2_pupil")
        for a in range(0, F, chunk):
            b = min(F, a + chunk)
            n = b - a
            lev, q = levels(a, b), cp.asarray(lamp[a:b])
            geo = tuple(cp.asarray(v[a:b]) for v in (self.X, self.Y, self.tx, self.ty))
            Gre, Gim = cp.empty((2, n * M), dtype=cp.float32)
            # Keep partial sums below 64 MiB even for unusually large tiles.
            slices = min((n + 255) // 256, max(1, (64 << 20) // (16 * P)))
            partial = cp.empty((slices, P), dtype=cp.complex128)
            for i, (gx, gy, ez, d1, step, d2) in enumerate(params):
                start, dd = cp.asarray(d1[a:b]), cp.asarray(step[a:b])
                table(((n * M + 127) // 128,), (128,),
                      (q, lev, np.int32(n), np.int32(M), np.float32(self.t_mm), np.float32(self.s_mid),
                       start, dd, cp.asarray(d2[a:b]), Gre, Gim))
                pupil(((P + 63) // 64, slices), (64,),
                      (*geo, start, cp.asarray(1.0 / step[a:b]), Gre, Gim, np.int32(n), np.int32(M), gx, gy,
                       np.int32(P), ez, np.float64(k0), np.float64(self.s_mid), partial))
                fields[i] += partial.sum(axis=0)
            del lev, partial, Gre, Gim
        return fields

    def retina(self, U, px, py, eye_dx_mm, focus_depth_mm, xa, ya):
        """|R|^2 (ya, xa) for an eye focused focus_depth_mm behind the disc; xa, ya: where the line of sight crosses
        the disc (canvas)."""
        d = self.d
        ex, ey, D = d.eye(eye_dx_mm)
        zf = D + focus_depth_mm
        gx, gy = cp.asarray(ex + np.asarray(px, dtype=np.float64)), cp.asarray(ey + np.asarray(py, dtype=np.float64))
        u = cp.asarray(U, dtype=cp.complex128, order="C")
        if gx.shape != gy.shape or u.shape != gx.shape or u.ndim != 1:
            raise ValueError("Expected one complex field value per pupil sample.")
        qx = cp.asarray(ex + (np.asarray(xa, dtype=np.float64) - ex) * zf / D)
        qy = cp.asarray(ey + (np.asarray(ya, dtype=np.float64) - ey) * zf / D)
        out = cp.empty((len(ya), len(xa)), dtype=cp.float64)
        threads = 128
        if out.size:
            _mod().get_function("e2_retina")((out.size,), (threads,),
                                              (u, gx, gy, np.int32(u.size), qx, qy, np.int32(len(xa)),
                                               np.float64(zf * zf), np.float64(d.k0), out), shared_mem=16 * threads)
        return cp.asnumpy(out)
