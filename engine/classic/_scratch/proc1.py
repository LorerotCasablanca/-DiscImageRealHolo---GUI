import time, os, sys, hashlib
from dis_classic.raster import RasterImage
from dis_classic.writer import DvdStreamingOptions, write_iso
from dis_classic.parallel import write_iso_processes
from dis_classic.tone import ToneProfile
G = dict(inner=23.991460627731737, outer=57.964893657925366, T=2297888, nm=133.3,
         l=-3.9256854319227684e-05, q=6.964795915429256e-05, c=-4.670918950137523e-05)
img = RasterImage.load("_scratch/colour.png")
opts = DvdStreamingOptions(G['T'], G['inner'], G['outer'], pitch_linear=G['l'], pitch_quadratic=G['q'], pitch_cubic=G['c'], tone=ToneProfile(0.75), usable_sectors=16*8000)
out = os.path.abspath("_scratch/out")
os.makedirs(out, exist_ok=True)
t0=time.perf_counter(); r1 = write_iso(img, opts, out + "/a.iso", workers=16); print("threads", r1.sha256, r1.controlled_words, time.perf_counter()-t0)
t0=time.perf_counter(); r2 = write_iso_processes(img, opts, out + "/b.iso", workers=15); print("procs", r2.sha256, r2.controlled_words, time.perf_counter()-t0)
print("equal", r1.sha256 == r2.sha256, hashlib.sha256(open(out + "/b.iso","rb").read()).hexdigest() == r2.sha256)
print(os.listdir(out))
