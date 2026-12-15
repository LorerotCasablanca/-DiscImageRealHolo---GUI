import time, numpy as np
from dis_classic.raster import RasterImage
from dis_classic.writer import DvdStreamingOptions, BlockGenerator
from dis_classic.tone import ToneProfile
G = dict(inner=23.991460627731737, outer=57.964893657925366, T=2297888, nm=133.3,
         l=-3.9256854319227684e-05, q=6.964795915429256e-05, c=-4.670918950137523e-05)
opts = DvdStreamingOptions(G['T'], G['inner'], G['outer'], pitch_linear=G['l'], pitch_quadratic=G['q'], pitch_cubic=G['c'], tone=ToneProfile(0.75))
img = RasterImage.load("_scratch/gray.png")
gen = BlockGenerator(img, opts)
for sb in (1, 2, 4):
    t0=time.perf_counter()
    for _ in range(3): gen.generate(50000, 16, sub_blocks=sb)
    print(sb, (time.perf_counter()-t0)/48*1000, "ms/block")
