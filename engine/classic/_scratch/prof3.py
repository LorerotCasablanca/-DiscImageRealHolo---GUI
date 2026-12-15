import time, numpy as np
from dis_classic.raster import RasterImage
from dis_classic.writer import DvdStreamingOptions, BlockGenerator
from dis_classic.tone import ToneProfile, phase_array
G = dict(inner=23.991460627731737, outer=57.964893657925366, T=2297888, nm=133.3,
         l=-3.9256854319227684e-05, q=6.964795915429256e-05, c=-4.670918950137523e-05)
opts = DvdStreamingOptions(G['T'], G['inner'], G['outer'], pitch_linear=G['l'], pitch_quadratic=G['q'], pitch_cubic=G['c'], tone=ToneProfile(0.75))
img = RasterImage.load("_scratch/gray.png")
gen = BlockGenerator(img, opts)
g = gen.geometry
# exactness monotonic vs gathered over many blocks incl. segment boundaries
bad = 0; multi = 0
starts = g._arr_arc_start * g._length_scale
for b in list(range(0, 143618, 997)) + [143617]:
    lba = b*16
    arc = ((lba*38688) + gen._centres).astype(np.float64) * gen.bit_length_mm
    r1, a1 = g.at_arc_length_fast_array(arc)
    r2, a2 = g.at_arc_length_fast_array(arc, monotonic=True)
    bad += int(np.count_nonzero((r1 != r2) | (a1 != a2)))
# blocks straddling segment boundaries
for k in range(1, 256, 5):
    b = int(starts[k] / (16*38688*gen.bit_length_mm))
    lba=b*16
    arc = ((lba*38688) + gen._centres).astype(np.float64) * gen.bit_length_mm
    r1, a1 = g.at_arc_length_fast_array(arc)
    r2, a2 = g.at_arc_length_fast_array(arc, monotonic=True)
    u = arc / g._length_scale
    if np.searchsorted(g._arr_arc_start, u[0], 'right') != np.searchsorted(g._arr_arc_start, u[-1], 'right'): multi += 1
    bad += int(np.count_nonzero((r1 != r2) | (a1 != a2)))
print("monotonic mismatches", bad, "straddling blocks", multi)
lba = 50000*16
def T(label, f, reps=50):
    t0=time.perf_counter()
    for _ in range(reps): r=f()
    print(f"{label:12s} {(time.perf_counter()-t0)/reps*1000:.3f} ms/block"); return r
arc = T("chbits", lambda: ((lba*38688) + gen._centres).astype(np.float64) * gen.bit_length_mm)
radius, ang = T("geometry", lambda: g.at_arc_length_fast_array(arc, monotonic=True))
polar = T("polar", lambda: gen.start_angle_radians + (-1.0 * ang))
x = T("cos", lambda: radius*np.cos(polar))
y = T("sin", lambda: radius*np.sin(polar))
la = T("sample", lambda: img.sample_disc(x, y, gen.sampling_radius, True))
idx = (lba * 2048) + gen._payload_index
T("tone", lambda: gen.tone.white_for_writer(la[0], idx))
T("phase", lambda: phase_array(idx))
T("generate", lambda: gen.generate(50000, 1), reps=20)
img2 = RasterImage.load("_scratch/binary.png"); gen2 = BlockGenerator(img2, opts)
T("gen binary", lambda: gen2.generate(50000, 1), reps=20)
