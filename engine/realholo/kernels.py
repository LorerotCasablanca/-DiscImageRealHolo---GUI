"""CUDA kernels (CuPy RawModule) of the point-cloud hologram and of its back-projection.

Per sync frame, in double (rh_geo): its first bit relative to the patch centre, the absolute position (for the
in-frame rotation), 1/r and the lamp's phase k rho_L with its first and half second derivative along the track
(as dvdgrating.holo.points.pt_geo). Inside a frame single precision is enough.

rh_field, one thread per channel bit s at canvas point S (relative to the patch centre):
    H(s) = Re{ sum_p A_p(s) exp(i (sigma_j k rho_j(s) + phi_p)) exp(-i k rho_L(s)) },   P(s) = sum_p A_p(s)^2
over the (point j, frame) pairs p of the bit's frame, a point counting at a bit when the bit lies within row/2 of
the point's row height y_cross and the ray point -> bit reaches the eyebox; A_p = w_j sqrt(rho_ref / rho_j),
sigma_j = +1 behind the disc (diverging wave, virtual point), -1 in front (converging wave, real point).

rh_back, one thread per pair p (the Gerchberg-Saxton measurement of the point through that frame):
    V_p = sum_s b(s) sqrt(rho_ref / rho_j) exp(-i (sigma_j k rho_j - k rho_L)),   K2_p = sum_s rho_ref / rho_j
over the same bits, b = +-1 the frame's channel levels. The power the frame sends into point j's wave is
|V_p|^2 / K2_p, and phi_p = arg V_p maximises sum_s b H for fixed b (the GS phase update).

View profile (scene targets, optional): a point may send different light to different eye positions (shading,
occlusion). prof (N, K) holds its amplitude at K eye positions spread evenly over the eyebox; at a bit, the eye its
ray reaches is x_e, and A_p, the terms of V_p and of K2_p are multiplied by prof_j(x_e) (linear interpolation), so the
back-projection is the matched filter of the profiled wave.

rh_grad, one thread per channel bit (the adjoint of rh_back, for the SGD of realholo.sgd):
    G(s) = sum_p Re{ beta_p c_p(s) },   c_p(s) = prof_j sqrt(rho_ref / rho_j) exp(-i (sigma_j k rho_j - k rho_L))
so that with beta_p = dL/dI_p * 2 conj(V_p) / K2_p, G = dL/db of any loss L of the measured powers I_p.
"""
import numpy as np

try:
    import cupy as cp
except ImportError:                                   # pragma: no cover
    cp = None

FRAME_BITS = 1488

_SRC = r'''
#define TWO_PI 6.283185307179586f
extern "C" __global__ void rh_geo(const double* r_f, const double* th_f, int F, double theta_ref, double xc,
                                  double yc, double lx, double ly, double lz, double k0, float* g) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= F) return;
    double r = r_f[f], phi = th_f[f] - theta_ref;
    double X = r * sin(phi), Y = r * cos(phi);
    double tx = cos(phi), ty = -sin(phi);
    double dx = X - lx, dy = Y - ly, rl = sqrt(dx * dx + dy * dy + lz * lz);
    double gl = (dx * tx + dy * ty) / rl;
    double cl = (1.0 - gl * gl) / rl - (dx * X + dy * Y) / (r * r * rl);
    float* q = g + 8 * f;
    q[0] = (float)(X - xc); q[1] = (float)(Y - yc); q[2] = (float)X; q[3] = (float)Y; q[4] = (float)(1.0 / r);
    q[5] = (float)fmod(k0 * rl, 6.283185307179586); q[6] = (float)(k0 * gl); q[7] = (float)(0.5 * k0 * cl);
}

__device__ __forceinline__ void bit_at(const float* q, int s, float t_mm, float* x, float* y, float* phl) {
    float ds = s * t_mm, e = ds * q[4];
    float c1 = -0.5f * e * e, se = e - e * e * e * (1.f / 6.f);
    *x = q[0] + q[2] * c1 + q[3] * se;
    *y = q[1] + q[3] * c1 - q[2] * se;
    float p = q[5] + ds * (q[6] + ds * q[7]);
    *phl = p - TWO_PI * rintf(p * (1.f / TWO_PI));
}

// amplitude of a point's view profile (K samples evenly over the eyebox) for an eye at u = 0..1 across it
__device__ __forceinline__ float prof_at(const float* prof, int j, int K, float u) {
    if (K <= 0) return 1.f;
    const float* p = prof + (long long)j * K;
    if (K == 1) return p[0];
    float t = fminf(fmaxf(u, 0.f), 1.f) * (K - 1);
    int i = min((int)t, K - 2);
    float f = t - i;
    return p[i] + f * (p[i + 1] - p[i]);
}

extern "C" __global__ void rh_field(const float* g, int F, float t_mm, const int* pstart, const int* pj,
                                    const float* phi, const float4* pt, const float* w, float half_row, float ex_lo,
                                    float ex_hi, float eye_z, float k0, float rho0, const float* prof, int K,
                                    float* H, float* P, int demand_only) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)F * 1488) return;
    int f = (int)(i / 1488), s = (int)(i % 1488);
    const float* q = g + 8 * f;
    float x, y, phl;
    bit_at(q, s, t_mm, &x, &y, &phl);
    float sr = 0.f, si = 0.f, pw = 0.f;
    float inv_box = 1.f / (ex_hi - ex_lo);
    int p1 = pstart[f + 1];
    for (int p = pstart[f]; p < p1; p++) {
        int j = pj[p];
        float4 a = pt[j];
        if (fabsf(a.w - y) > half_row) continue;
        float dX = x - a.x, d = a.z;
        float xe = x + dX * (eye_z / d);
        if (!(xe >= ex_lo && xe <= ex_hi)) continue;
        float dY = y - a.y;
        float rho = sqrtf(dX * dX + dY * dY + d * d);
        float A = w[j] * sqrtf(rho0 / rho) * prof_at(prof, j, K, (xe - ex_lo) * inv_box);
        pw += A * A;
        if (demand_only) continue;
        float ph = (d > 0.f ? k0 : -k0) * rho;
        ph -= TWO_PI * rintf(ph * (1.f / TWO_PI));
        ph += phi[p];
        float sn, cs;
        __sincosf(ph, &sn, &cs);
        sr += A * cs; si += A * sn;
    }
    P[i] = pw;
    if (demand_only) return;
    float sl, cl;
    __sincosf(phl, &sl, &cl);
    H[i] = sr * cl + si * sl;
}

extern "C" __global__ void rh_back(const float* g, const signed char* lev, int f0, const int* pf, int p0, int n,
                                   const int* pj, const float4* pt, float half_row, float ex_lo, float ex_hi,
                                   float eye_z, float k0, float rho0, float t_mm, const float* prof, int K,
                                   int vbase, float* Vre, float* Vim, float* K2) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int p = p0 + t;
    int f = pf[p] - f0;
    int j = pj[p];
    float4 a = pt[j];
    const float* q = g + 8 * f;
    const signed char* b = lev + (long long)f * 1488;
    float vr = 0.f, vi = 0.f, k2 = 0.f;
    float sg = a.z > 0.f ? k0 : -k0;
    float inv_box = 1.f / (ex_hi - ex_lo);
    for (int s = 0; s < 1488; s++) {
        float x, y, phl;
        bit_at(q, s, t_mm, &x, &y, &phl);
        if (fabsf(a.w - y) > half_row) continue;
        float dX = x - a.x;
        float xe = x + dX * (eye_z / a.z);
        if (!(xe >= ex_lo && xe <= ex_hi)) continue;
        float dY = y - a.y;
        float rho = sqrtf(dX * dX + dY * dY + a.z * a.z);
        float pr = prof_at(prof, j, K, (xe - ex_lo) * inv_box);
        float r2 = pr * pr * rho0 / rho;
        float ph = sg * rho;
        ph -= TWO_PI * rintf(ph * (1.f / TWO_PI));
        ph -= phl;
        float sn, cs;
        __sincosf(ph, &sn, &cs);
        float amp = (float)b[s] * sqrtf(r2);
        vr += amp * cs; vi -= amp * sn; k2 += r2;
    }
    Vre[p - vbase] = vr; Vim[p - vbase] = vi; K2[p - vbase] = k2;
}

extern "C" __global__ void rh_grad(const float* g, int F, float t_mm, const int* pstart, const int* pj,
                                   const float4* pt, float half_row, float ex_lo, float ex_hi, float eye_z, float k0,
                                   float rho0, const float* prof, int K, int bbase, const float* bre,
                                   const float* bim, float* G, const unsigned char* mode, int masked) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)F * 1488) return;
    int f = (int)(i / 1488), s = (int)(i % 1488);
    if (masked && (s < 32 || mode[f * 91 + (s - 32) / 16] != 1)) {
        G[i] = 0.f;
        return;
    }
    const float* q = g + 8 * f;
    float x, y, phl;
    bit_at(q, s, t_mm, &x, &y, &phl);
    float acc = 0.f;
    float inv_box = 1.f / (ex_hi - ex_lo);
    int p1 = pstart[f + 1];
    for (int p = pstart[f]; p < p1; p++) {
        int j = pj[p];
        float4 a = pt[j];
        if (fabsf(a.w - y) > half_row) continue;
        float dX = x - a.x, d = a.z;
        float xe = x + dX * (eye_z / d);
        if (!(xe >= ex_lo && xe <= ex_hi)) continue;
        float dY = y - a.y;
        float rho = sqrtf(dX * dX + dY * dY + d * d);
        float amp = prof_at(prof, j, K, (xe - ex_lo) * inv_box) * sqrtf(rho0 / rho);
        float ph = (d > 0.f ? k0 : -k0) * rho;
        ph -= TWO_PI * rintf(ph * (1.f / TWO_PI));
        ph -= phl;
        float sn, cs;
        __sincosf(ph, &sn, &cs);
        acc += amp * (bre[p - bbase] * cs + bim[p - bbase] * sn);
    }
    G[i] = acc;
}

// Pad each 32 samples so adjacent lanes' 32-sample runs use different banks.
__device__ __forceinline__ int padded(int i) { return i + (i >> 5); }

extern "C" __global__ void box_tile(const float* x, long long n, int w, float* out) {
    extern __shared__ float tile[];
    int lane = threadIdx.x, count = blockDim.x * 32;
    long long base = (long long)blockIdx.x * count;
    float* result = tile + padded(count + w);
    for (int i = lane; i < count + w; i += blockDim.x) {
        long long j = base + i - w / 2;
        tile[padded(i)] = x[j < 0 ? 0 : (j >= n ? n - 1 : j)];
    }
    __syncthreads();
    int start = lane * 32;
    double s = 0.0, inv = 1.0 / w;
    for (int i = start; i < start + w; i++) s += (double)tile[padded(i)];
    for (int i = start; i < start + 32; i++) {
        result[padded(i)] = (float)(s * inv);
        s += (double)tile[padded(i + w)] - (double)tile[padded(i)];
    }
    __syncthreads();
    for (int i = lane; i < count && base + i < n; i += blockDim.x)
        out[base + i] = result[padded(i)];
}

extern "C" __global__ void box_mean(const float* x, long long n, int w, int lo, int per, float* out) {
    long long i0 = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * per;
    if (i0 >= n) return;
    double s = 0.0;
    for (int k = 0; k < w; k++) {
        long long j = i0 - lo + k;
        j = j < 0 ? 0 : (j >= n ? n - 1 : j);
        s += (double)x[j];
    }
    double inv = 1.0 / w;
    for (int t = 0; t < per && i0 + t < n; t++) {
        out[i0 + t] = (float)(s * inv);
        long long a = i0 + t - lo, b = a + w;
        a = a < 0 ? 0 : (a >= n ? n - 1 : a);
        b = b < 0 ? 0 : (b >= n ? n - 1 : b);
        s += (double)x[b] - (double)x[a];
    }
}
'''
_MOD = None


def module():
    global _MOD
    if _MOD is None:
        _MOD = cp.RawModule(code=_SRC, options=("--use_fast_math",))
    return _MOD


_DUMMY = None


def _optional(array):
    """A device pointer for an optional array whose reads are guarded by a kernel flag."""
    global _DUMMY
    if array is not None:
        return array
    if _DUMMY is None:
        _DUMMY = cp.zeros(1, dtype=cp.float32)
    return _DUMMY


def frame_geometry(r_f, th_f, center, lamp, k0, theta_ref=0.0):
    """(F, 8) float32 on the card: see rh_geo."""
    F = int(np.size(r_f))
    g = cp.empty(F * 8, dtype=cp.float32)
    module().get_function("rh_geo")(((F + 127) // 128,), (128,),
                                    (cp.asarray(r_f, dtype=cp.float64), cp.asarray(th_f, dtype=cp.float64), np.int32(F),
                                     np.float64(theta_ref), np.float64(center[0]), np.float64(center[1]),
                                     np.float64(lamp[0]), np.float64(lamp[1]), np.float64(lamp[2]), np.float64(k0), g))
    return g


def field(g, F, t_mm, pstart, pj, phi, pt, w, half_row, ex_lo, ex_hi, eye_z, k0, rho0, prof=None, n_prof=0):
    """H, P (cupy float32, F * 1488) of F frames; pstart: (F + 1,) int32 global pair offsets of these frames.
    prof: (N * n_prof,) float32 view profiles of the points (None: every point the same towards every eye).
    With phi=None only demand P is needed for scaling; no fringe buffer or phase sums."""
    n = F * FRAME_BITS
    H = cp.empty(n, dtype=cp.float32) if phi is not None else None
    P = cp.empty(n, dtype=cp.float32)
    module().get_function("rh_field")(((n + 255) // 256,), (256,),
                                      (g, np.int32(F), np.float32(t_mm), pstart, pj, _optional(phi), pt, w, np.float32(half_row),
                                       np.float32(ex_lo), np.float32(ex_hi), np.float32(eye_z), np.float32(k0),
                                       np.float32(rho0), _optional(prof), np.int32(n_prof if prof is not None else 0),
                                       _optional(H), P, np.int32(phi is None)))
    return H, P


def back(g, lev, f0, pf, p0, n, pj, pt, half_row, ex_lo, ex_hi, eye_z, k0, rho0, t_mm, Vre, Vim, K2, prof=None,
         n_prof=0, out_base=0):
    """V and K2 of the pairs p0 .. p0 + n - 1 (their frames among those of g / lev, numbered from f0), written at
    Vre[p - out_base] (out_base = p0: arrays of these pairs only)."""
    if n <= 0:
        return
    module().get_function("rh_back")(((n + 127) // 128,), (128,),
                                     (g, lev, np.int32(f0), pf, np.int32(p0), np.int32(n), pj, pt, np.float32(half_row),
                                      np.float32(ex_lo), np.float32(ex_hi), np.float32(eye_z), np.float32(k0),
                                      np.float32(rho0), np.float32(t_mm), _optional(prof),
                                      np.int32(n_prof if prof is not None else 0), np.int32(out_base), Vre, Vim, K2))


def grad(g, F, t_mm, pstart, pj, pt, half_row, ex_lo, ex_hi, eye_z, k0, rho0, beta_re, beta_im, prof=None,
         n_prof=0, beta_base=0, mode=None):
    """G (cupy float32, F * 1488) = sum_p Re{beta_p c_p(s)} over the pairs of each bit's frame (see rh_grad); beta
    of pair p at beta_re[p - beta_base]. With mode, return zero outside SGD's trainable bytes."""
    n = F * FRAME_BITS
    if mode is not None:
        if mode.shape != (F, 91):
            raise ValueError("Expected one mode per byte of each frame.")
        mode = cp.ascontiguousarray(mode, dtype=cp.uint8)
    G = cp.empty(n, dtype=cp.float32)
    module().get_function("rh_grad")(((n + 255) // 256,), (256,),
                                     (g, np.int32(F), np.float32(t_mm), pstart, pj, pt, np.float32(half_row),
                                      np.float32(ex_lo), np.float32(ex_hi), np.float32(eye_z), np.float32(k0),
                                      np.float32(rho0), _optional(prof), np.int32(n_prof if prof is not None else 0),
                                      np.int32(beta_base), beta_re, beta_im, G, _optional(mode), np.int32(mode is not None)))
    return G


BOX_PER_THREAD = 32


def box_mean(x, width):
    """Running mean over `width` samples (ends repeated), as dvdgrating.holo.post._box_mean."""
    if width <= 0:
        raise ValueError("The smoothing width must be positive.")
    x = cp.ascontiguousarray(x, dtype=cp.float32)
    out = cp.empty_like(x)
    m = x.size
    if not m:
        return out
    if width <= 256:
        block = 128
        count = block * BOX_PER_THREAD
        size = 2 * count + width
        module().get_function("box_tile")(((m + count - 1) // count,), (block,),
                                           (x, np.int64(m), np.int32(width), out), shared_mem=(size + size // 32) * 4)
        return out
    threads = (m + BOX_PER_THREAD - 1) // BOX_PER_THREAD
    module().get_function("box_mean")(((threads + 255) // 256,), (256,),
                                      (x, np.int64(m), np.int32(width), np.int32(width // 2), np.int32(BOX_PER_THREAD), out))
    return out


# ---------------------------------------------------------------- references (numpy, for the tests)
def bit_positions_ref(r, th, s, t_mm, center, theta_ref=0.0):
    """Exact (double) position of bit s of a frame starting at (r, th), relative to the patch centre."""
    phi = th - theta_ref + s * t_mm / r
    return r * np.sin(phi) - center[0], r * np.cos(phi) - center[1], r * np.sin(phi), r * np.cos(phi)
