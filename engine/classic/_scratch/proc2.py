import time, os, sys
from dis_classic.raster import RasterImage
from dis_classic.writer import DvdStreamingOptions
from dis_classic.parallel import write_iso_processes
from dis_classic.tone import ToneProfile
G = dict(inner=23.991460627731737, outer=57.964893657925366, T=2297888, nm=133.3,
         l=-3.9256854319227684e-05, q=6.964795915429256e-05, c=-4.670918950137523e-05)
img = RasterImage.load("_scratch/colour.png")
opts = DvdStreamingOptions(G['T'], G['inner'], G['outer'], pitch_linear=G['l'], pitch_quadratic=G['q'], pitch_cubic=G['c'], tone=ToneProfile(0.75), usable_sectors=16*20000)
out = os.path.abspath("_scratch/out")
for w, ss in ((16, 8192), (16, 32768), (12, 8192), (16, 4096)):
    t0=time.perf_counter(); r = write_iso_processes(img, opts, out + "/b.iso", workers=w, slice_size=ss); dt=time.perf_counter()-t0
    print(w, ss, f"{dt:.2f}s {dt/20000*1000:.3f} ms/block full~{dt/20000*143618:.0f}s", r.sha256[:12])
    os.remove(out + "/b.iso")
