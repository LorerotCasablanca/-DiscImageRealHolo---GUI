"""Optional CUDA renderer for MixedPicture.

Each thread applies MixedPicture's per-byte rule in float64 with the same operation order and without fused
multiply-adds. Only sin/cos may differ from NumPy by a few ulps, so samples whose result could change with a
perturbation many orders of magnitude larger are reported back and recomputed by the exact NumPy path.
"""
import os

import numpy as np

from dvdgrating import BITS_PER_SECTOR, dvd_chain
from classic.dis_classic.layout import PAYLOAD_CHANNEL_CENTRES

UNCERTAIN_CAPACITY = 1 << 20
VRAM_MARGIN_BYTES = 256 * 1024 * 1024
BYTES_PER_SECTOR = 2048 + 8

_SRC = r'''
#define EPS_PX 1e-6
#define EPS_MM 1e-9
#define EPS_TOTAL 1e-6
#define EPS_LUMINANCE 1e-3

struct Params {
    long long sectors, bits_per_sector, psn_offset;
    double t_mm, scale, half_w, half_h, threshold, strength255, bx0, bx1, by0, by1;
    int grid, width, height, binary, opaque, gray, has_box, dithered;
    unsigned int capacity;
};

__device__ __forceinline__ bool near_integer(double v) {
    return fabs(v - rint(v)) < EPS_PX;
}

// 0: unchanged, 1: painted, 2: uncertain (left for the CPU).
__device__ int paint_one(long long t, const Params& p, const long long* lba, const long long* offsets,
                         const double* L_grid, const double* r_grid, const double* theta_grid,
                         const unsigned int* packed, const unsigned char* blue, const double* adjusted,
                         const unsigned char* masks, unsigned char* rows) {
    long long i = t >> 11;
    int c = (int)(t & 2047);
    long long s = lba[i];
    long long bits = s * p.bits_per_sector + offsets[c];
    double L = (double)bits * p.t_mm;
    int lo = 0, hi = p.grid;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (L_grid[mid] <= L) lo = mid + 1; else hi = mid;
    }
    int k = lo - 1;
    if (k < 0) k = 0;
    if (k > p.grid - 2) k = p.grid - 2;
    double r0 = r_grid[k], r1 = r_grid[k + 1], L0 = L_grid[k];
    double frac = (L - L0) / (L_grid[k + 1] - L0);
    double r = sqrt(r0 * r0 + frac * (r1 * r1 - r0 * r0));
    double t0 = theta_grid[k];
    double theta = t0 + (theta_grid[k + 1] - t0) * (r - r0) / (r1 - r0);
    double x = r * sin(theta), y = r * cos(theta);
    double px = x * p.scale;
    px = px + p.half_w;
    double py = y * p.scale;
    py = p.half_h - py;
    double wm1 = (double)(p.width - 1), hm1 = (double)(p.height - 1);
    bool unsure = fabs(px) < EPS_PX || fabs(px - wm1) < EPS_PX || fabs(py) < EPS_PX || fabs(py - hm1) < EPS_PX;
    bool inbox = false;
    if (p.has_box) {
        unsure = unsure || fabs(x - p.bx0) < EPS_MM || fabs(x - p.bx1) < EPS_MM
                        || fabs(y - p.by0) < EPS_MM || fabs(y - p.by1) < EPS_MM;
        inbox = x >= p.bx0 && x <= p.bx1 && y >= p.by0 && y <= p.by1;
    }
    if (px < 0 || py < 0 || px > wm1 || py > hm1) return unsure ? 2 : 0;
    int lum;
    if (p.binary) {
        double ax = px + 0.5, ay = py + 0.5;
        unsure = unsure || near_integer(ax) || near_integer(ay);
        long long x0 = (long long)floor(ax), y0 = (long long)floor(ay);
        lum = blue[y0 * p.width + x0];
    } else {
        double fx = floor(px), fy = floor(py);
        unsure = unsure || near_integer(px) || near_integer(py);
        long long x0 = (long long)fx, y0 = (long long)fy;
        long long x1 = x0 + 1 < p.width - 1 ? x0 + 1 : p.width - 1;
        long long y1 = y0 + 1 < p.height - 1 ? y0 + 1 : p.height - 1;
        double h = px - fx, v = py - fy;
        double oh = 1.0 - h, ov = 1.0 - v;
        long long row0 = y0 * p.width, row1 = y1 * p.width;
        long long tap_row[4] = {row0, row0, row1, row1};
        long long tap_col[4] = {x0, x1, x0, x1};
        double first[4] = {oh, h, oh, h};
        double second[4] = {ov, ov, v, v};
        double tot = 0.0, wb = 0.0, wg = 0.0, wr = 0.0;
        for (int j = 0; j < 4; ++j) {
            double w = first[j] * second[j];
            unsigned int pix = packed[tap_row[j] + tap_col[j]];
            double wa = p.opaque ? w * 255.0 : w * (double)(pix >> 24);
            tot = tot + wa;
            double sv = wa * (double)((pix >> 16) & 255u);
            wb = wb + sv;
            if (!p.gray) {
                sv = wa * (double)((pix >> 8) & 255u);
                wg = wg + sv;
                sv = wa * (double)(pix & 255u);
                wr = wr + sv;
            }
        }
        if (tot <= 0.0) return unsure ? 2 : 0;
        unsure = unsure || fabs(tot - 0.5) < EPS_TOTAL;
        double alpha = fmin(fmax(rint(tot), 0.0), 255.0);
        double inv = 1.0 / tot;
        wb = wb * inv;
        if (p.gray) {
            wr = wb * 0.2126;
            wg = wb * 0.7152;
            wr = wr + wg;
            wg = wb * 0.0722;
            wr = wr + wg;
        } else {
            wg = wg * inv;
            wr = wr * inv;
            wr = wr * 0.2126;
            wg = wg * 0.7152;
            wr = wr + wg;
            wb = wb * 0.0722;
            wr = wr + wb;
        }
        unsure = unsure || fabs(wr - floor(wr) - 0.5) < EPS_LUMINANCE / tot;
        if (unsure) return 2;
        if (alpha <= 0.0) return 0;
        lum = (int)fmin(fmax(rint(wr), 0.0), 255.0);
    }
    if (unsure) return 2;
    if (inbox) return 0;
    bool white;
    if (p.dithered) {
        unsigned int value = (unsigned int)(s * 2048 + c);
        value *= 2654435761u;
        value ^= value >> 16;
        value *= 0x7FEB352Du;
        value ^= value >> 15;
        value *= 0x846CA68Bu;
        value ^= value >> 16;
        double phase = (double)value / 4294967296.0;
        double shifted = p.threshold + p.strength255 * (phase - 0.5);
        white = adjusted[lum] >= shifted;
    } else {
        white = lum >= 128;
    }
    unsigned char q = white ? 0x92 : 0xA5;
    rows[t] = q ^ masks[(((s + p.psn_offset) >> 4) & 15) * 2048 + c];
    return 1;
}

extern "C" __global__ void mixed_paint(Params p, const long long* lba, const long long* offsets,
                                       const double* L_grid, const double* r_grid, const double* theta_grid,
                                       const unsigned int* packed, const unsigned char* blue,
                                       const double* adjusted, const unsigned char* masks, unsigned char* rows,
                                       unsigned long long* painted, long long* uncertain,
                                       unsigned int* n_uncertain) {
    __shared__ unsigned int block_painted;
    if (threadIdx.x == 0) block_painted = 0;
    __syncthreads();
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int state = 0;
    if (t < p.sectors * 2048)
        state = paint_one(t, p, lba, offsets, L_grid, r_grid, theta_grid, packed, blue, adjusted, masks, rows);
    if (state == 1) atomicAdd(&block_painted, 1u);
    if (state == 2) {
        unsigned int slot = atomicAdd(n_uncertain, 1u);
        if (slot < p.capacity) uncertain[slot] = t;
    }
    __syncthreads();
    if (threadIdx.x == 0 && block_painted) atomicAdd(painted, (unsigned long long)block_painted);
}
'''

_PARAMS = np.dtype([
    ("sectors", np.int64), ("bits_per_sector", np.int64), ("psn_offset", np.int64),
    ("t_mm", np.float64), ("scale", np.float64), ("half_w", np.float64), ("half_h", np.float64),
    ("threshold", np.float64), ("strength255", np.float64),
    ("bx0", np.float64), ("bx1", np.float64), ("by0", np.float64), ("by1", np.float64),
    ("grid", np.int32), ("width", np.int32), ("height", np.int32), ("binary", np.int32),
    ("opaque", np.int32), ("gray", np.int32), ("has_box", np.int32), ("dithered", np.int32),
    ("capacity", np.uint32),
], align=True)

_kernel = None


def cupy_module():
    """CuPy when a CUDA device can run kernels here, unless DDSTUDIO_GPU=0 switched the card off."""
    if os.environ.get("DDSTUDIO_GPU", "1") == "0":
        return None
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            return None
        return cp
    except Exception:
        return None


def _compiled(cp):
    global _kernel
    if _kernel is None:
        # No fast math and no FMA contraction: the arithmetic must round like NumPy's separate ufuncs.
        module = cp.RawModule(code=_SRC, options=("--fmad=false",))
        _kernel = module.get_function("mixed_paint")
    return _kernel


class GpuPainter:
    """Holds the picture's raster and lookup tables on the card for the duration of one ISO write."""

    def __init__(self, cp, picture, eng):
        raster, tone, spiral = picture.raster, picture.tone, eng.spiral
        binary = bool(raster.has_binary_grayscale_palette)
        image = raster._blue if binary else raster._packed
        free, _ = cp.cuda.runtime.memGetInfo()
        pool = cp.get_default_memory_pool()
        free += pool.free_bytes()
        self.batch_sectors = int((free - image.nbytes - VRAM_MARGIN_BYTES) // (BYTES_PER_SECTOR * 2))
        if self.batch_sectors < 1024:
            raise MemoryError(f"only {free / 2**20:.0f} MiB of graphics memory are free")
        self.batch_sectors = min(self.batch_sectors, 1 << 16)
        self.cp = cp
        self.kernel = _compiled(cp)
        self.image = cp.asarray(image)
        self.placeholder = cp.zeros(1, dtype=cp.uint32 if binary else cp.uint8)
        self.offsets = cp.asarray(np.ascontiguousarray(PAYLOAD_CHANNEL_CENTRES[:2048], dtype=np.int64))
        self.L_grid = cp.asarray(spiral.L_grid)
        self.r_grid = cp.asarray(spiral.r_grid)
        self.theta_grid = cp.asarray(spiral.theta_grid)
        self.masks = cp.asarray(np.ascontiguousarray(dvd_chain.SCRAMBLER_MASKS, dtype=np.uint8))
        adjusted = tone._adjusted if tone.dithered else np.zeros(256)
        self.adjusted = cp.asarray(np.ascontiguousarray(adjusted, dtype=np.float64))
        self.uncertain = cp.empty(UNCERTAIN_CAPACITY, dtype=cp.int64)
        self.painted = cp.zeros(1, dtype=cp.uint64)
        self.n_uncertain = cp.zeros(1, dtype=cp.uint32)
        params = np.zeros((), dtype=_PARAMS)
        box = picture.box
        params["bits_per_sector"] = BITS_PER_SECTOR
        params["psn_offset"] = eng.preset.psn_offset
        params["t_mm"] = eng.t_mm
        params["scale"] = (min(raster.width, raster.height) - 1) / (2.0 * eng.preset.outer_mm)
        params["half_w"] = (raster.width - 1) / 2.0
        params["half_h"] = (raster.height - 1) / 2.0
        params["threshold"] = tone.threshold
        params["strength255"] = tone._strength255 if tone.dithered else 0.0
        if box is not None:
            params["bx0"], params["bx1"], params["by0"], params["by1"] = box
        params["grid"] = spiral.L_grid.size
        params["width"], params["height"] = raster.width, raster.height
        params["binary"] = binary
        params["opaque"] = raster.is_opaque
        params["gray"] = raster.is_gray
        params["has_box"] = box is not None
        params["dithered"] = tone.dithered
        params["capacity"] = UNCERTAIN_CAPACITY
        self.params = params
        self.binary = binary

    def paint(self, buf, s0, active):
        """Paint rows ``active - s0`` of ``buf`` (``active`` non-empty and increasing).

        Returns (painted count, uncertain samples as sector index in ``active`` * 2048 + column); the
        uncertain samples are left untouched. (None, None) means the list overflowed: nothing was written
        and the caller must render these sectors on the CPU."""
        cp = self.cp
        first, last = int(active[0] - s0), int(active[-1] - s0)
        contiguous = last - first + 1 == active.size
        host_rows = buf[first:last + 1] if contiguous else buf[active - s0]
        rows = cp.asarray(host_rows)
        lba = cp.asarray(active)
        self.painted.fill(0)
        self.n_uncertain.fill(0)
        params = self.params.copy()
        params["sectors"] = active.size
        threads = 256
        blocks = (active.size * 2048 + threads - 1) // threads
        packed, blue = (self.placeholder, self.image) if self.binary else (self.image, self.placeholder)
        self.kernel((blocks,), (threads,),
                    (params[()], lba, self.offsets, self.L_grid, self.r_grid, self.theta_grid, packed, blue,
                     self.adjusted, self.masks, rows, self.painted, self.uncertain, self.n_uncertain))
        count = int(self.n_uncertain.get()[0])
        if count > UNCERTAIN_CAPACITY:
            return None, None
        painted = int(self.painted.get()[0])
        uncertain = self.uncertain[:count].get()
        if contiguous:
            rows.get(out=host_rows)
        else:
            buf[active - s0] = rows.get()
        return painted, uncertain
