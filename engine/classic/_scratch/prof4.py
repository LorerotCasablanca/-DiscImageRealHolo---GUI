import time, numpy as np
from dis_classic.raster import RasterImage
from dis_classic.writer import DvdStreamingOptions, BlockGenerator
from dis_classic.tone import ToneProfile
G = dict(inner=23.991460627731737, outer=57.964893657925366, T=2297888, nm=133.3,
         l=-3.9256854319227684e-05, q=6.964795915429256e-05, c=-4.670918950137523e-05)
opts = DvdStreamingOptions(G['T'], G['inner'], G['outer'], pitch_linear=G['l'], pitch_quadratic=G['q'], pitch_cubic=G['c'], tone=ToneProfile(0.75))
img = RasterImage.load("_scratch/gray.png")
gen = BlockGenerator(img, opts)
g = gen.geometry
lba = 50000*16
arc = ((lba*38688) + gen._centres).astype(np.float64) * gen.bit_length_mm
radius, ang = g.at_arc_length_fast_array(arc, monotonic=True)
polar = -1.0*ang
x = radius*np.cos(polar); y = radius*np.sin(polar)
def T(label, f, reps=100):
    t0=time.perf_counter()
    for _ in range(reps): r=f()
    print(f"{label:12s} {(time.perf_counter()-t0)/reps*1000:.3f} ms"); return r
px, py, inside = T("coords", lambda: img._pixel_coordinates(x, y, gen.sampling_radius))
fx0 = T("floor", lambda: np.floor(px))
x0 = T("astype", lambda: fx0.astype(np.intp))
off = x0 + x0*img.width
T("take", lambda: np.take(img._packed, off))
T("fancy", lambda: img._packed[off])
pix = np.take(img._packed, off).view(np.uint8).reshape(-1,4)
w = px - fx0
T("mul u8 strided", lambda: np.multiply(w, pix[:,3]))
a = np.ascontiguousarray(pix[:,3])
T("mul u8 contig", lambda: np.multiply(w, a))
af = a.astype(np.float64)
T("mul f64", lambda: np.multiply(w, af))
T("u8->f64", lambda: pix[:,3].astype(np.float64))
T("bilinear", lambda: img._bilinear(px, py))
T("all()", lambda: inside.all())
