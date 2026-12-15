import time, numpy as np, math
from dis_classic.raster import RasterImage
from dis_classic.writer import DvdStreamingOptions, BlockGenerator
from dis_classic.tone import ToneProfile, phase_array
from dis_classic import layout
G = dict(inner=23.991460627731737, outer=57.964893657925366, T=2297888, nm=133.3,
         l=-3.9256854319227684e-05, q=6.964795915429256e-05, c=-4.670918950137523e-05)
opts = DvdStreamingOptions(G['T'], G['inner'], G['outer'], pitch_linear=G['l'], pitch_quadratic=G['q'], pitch_cubic=G['c'], tone=ToneProfile(0.75))
img = RasterImage.load("_scratch/gray.png")
gen = BlockGenerator(img, opts)
n=4
lbas = (50000 + np.arange(n, dtype=np.int64)) * 16
def T(label, f, reps=20):
    t0=time.perf_counter()
    for _ in range(reps): r=f()
    print(f"{label:12s} {(time.perf_counter()-t0)/reps/n*1000:.3f} ms/block"); return r
cb = T("chbits", lambda: ((lbas * 38688)[:, None] + gen._centres[None, :]).reshape(-1).astype(np.float64) * gen.bit_length_mm)
arc = cb
ra = T("geometry", lambda: gen.geometry.at_arc_length_fast_array(arc))
radius, ang = ra
polar = T("polar", lambda: gen.start_angle_radians + (-1.0 * ang))
x = T("cos", lambda: radius*np.cos(polar))
y = T("sin", lambda: radius*np.sin(polar))
la = T("sample", lambda: img.sample_disc(x, y, gen.sampling_radius, True))
idx = ((lbas * 2048)[:, None] + gen._payload_index[None, :]).reshape(-1)
T("tone", lambda: gen.tone.white_for_writer(la[0], idx))
T("phase", lambda: phase_array(idx))
T("generate", lambda: gen.generate(50000, n), reps=5)
