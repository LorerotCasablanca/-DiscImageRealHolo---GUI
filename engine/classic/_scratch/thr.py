import time, os, numpy as np
from dis_classic.raster import RasterImage
from dis_classic.writer import DvdStreamingOptions, write_iso
from dis_classic.tone import ToneProfile
G = dict(inner=23.991460627731737, outer=57.964893657925366, T=2297888, nm=133.3,
         l=-3.9256854319227684e-05, q=6.964795915429256e-05, c=-4.670918950137523e-05)
img = RasterImage.load("_scratch/gray.png")
for workers in (1, 8, 16):
    opts = DvdStreamingOptions(G['T'], G['inner'], G['outer'], pitch_linear=G['l'], pitch_quadratic=G['q'], pitch_cubic=G['c'], tone=ToneProfile(0.75), usable_sectors=16*2048 if workers>1 else 16*256)
    t0 = time.perf_counter()
    res = write_iso(img, opts, "_scratch/t.iso", workers=workers, verify=False)
    dt = time.perf_counter() - t0
    print(workers, res.blocks, f"{dt:.2f}s", f"{dt/res.blocks*1000:.3f} ms/block", "full est", dt/res.blocks*143618)
os.remove("_scratch/t.iso")
