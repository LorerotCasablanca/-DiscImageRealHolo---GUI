import time, os, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
from dis_classic.raster import RasterImage
from dis_classic.writer import DvdStreamingOptions, BlockGenerator
from dis_classic.tone import ToneProfile
G = dict(inner=23.991460627731737, outer=57.964893657925366, T=2297888, nm=133.3,
         l=-3.9256854319227684e-05, q=6.964795915429256e-05, c=-4.670918950137523e-05)
img = RasterImage.load("_scratch/colour.png")
opts = DvdStreamingOptions(G['T'], G['inner'], G['outer'], pitch_linear=G['l'], pitch_quadratic=G['q'], pitch_cubic=G['c'], tone=ToneProfile(0.75))
for ss in (2048, 4096, 8192, 32768):
    gen = BlockGenerator(img, opts, slice_size=ss)
    for w in (1, 16):
        nb = 64 if w == 1 else 1024
        t0 = time.perf_counter()
        with ThreadPoolExecutor(w) as ex:
            list(ex.map(lambda b: gen.generate(50000 + b, 16), range(0, nb, 16)))
        dt = time.perf_counter() - t0
        print(ss, w, f"{dt/nb*1000:.3f} ms/block -> full {dt/nb*143618:.0f}s")
