import time, numpy as np, cProfile, pstats
from dis_classic.raster import RasterImage
from dis_classic.writer import DvdStreamingOptions, BlockGenerator
from dis_classic.tone import ToneProfile
G = dict(inner=23.991460627731737, outer=57.964893657925366, T=2297888, nm=133.3,
         l=-3.9256854319227684e-05, q=6.964795915429256e-05, c=-4.670918950137523e-05)
opts = DvdStreamingOptions(G['T'], G['inner'], G['outer'], pitch_linear=G['l'], pitch_quadratic=G['q'], pitch_cubic=G['c'], tone=ToneProfile(0.75))
img = RasterImage.load("_scratch/gray.png")
gen = BlockGenerator(img, opts)
lba = 50000*16
arc = ((lba*38688) + gen._centres).astype(np.float64) * gen.bit_length_mm
radius, ang = gen.geometry.at_arc_length_fast_array(arc, monotonic=True)
x = radius*np.cos(-ang); y = radius*np.sin(-ang)
px, py, inside = img._pixel_coordinates(x, y, gen.sampling_radius)
count = px.shape[0]
fx0 = np.floor(px); x0 = fx0.astype(np.intp); fy0=np.floor(py); y0=fy0.astype(np.intp)
off = y0*img.width + x0
w = px - fx0
pixels = np.take(img._packed, off).view(np.uint8).reshape(count, 4)
wa = np.empty(count); s = np.empty(count); tot = np.zeros(count)
def T(label, f, reps=200):
    t0=time.perf_counter()
    for _ in range(reps): r=f()
    print(f"{label:14s} {(time.perf_counter()-t0)/reps*1000:.4f} ms"); return r
T("mul out", lambda: np.multiply(w, pixels[:, 3], out=wa))
T("iadd", lambda: tot.__iadd__(wa))
T("mul wa*u8", lambda: np.multiply(wa, pixels[:, 2], out=s))
T("valid", lambda: tot > 0)
T("rint", lambda: np.rint(tot))
T("clip out", lambda: np.clip(tot.copy(), 0, 255, out=None))
T("where", lambda: np.where(tot>0, tot, 0).astype(np.uint8))
def errs():
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1.0/tot
T("errstate div", errs)
cProfile.run("for _ in range(50): img._bilinear(px, py)", "_scratch/p.out")
pstats.Stats("_scratch/p.out").sort_stats("tottime").print_stats(8)
