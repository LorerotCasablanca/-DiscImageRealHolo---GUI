import time, numpy as np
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
for parts in (1, 2, 4, 8, 16, 32):
    n = 32768 // parts
    t0 = time.perf_counter()
    for _ in range(50):
        for i in range(parts):
            img._bilinear(px[i*n:(i+1)*n], py[i*n:(i+1)*n])
    print(parts, n, (time.perf_counter()-t0)/50*1000, "ms per 32768")
