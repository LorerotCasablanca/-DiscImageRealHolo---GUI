import time, numpy as np
from dis_classic.raster import RasterImage
from dis_classic.writer import DvdStreamingOptions, BlockGenerator
from dis_classic.tone import ToneProfile
from dis_classic.dotnet_random import DotNetRandom
import scalar_reference as ref
G = dict(inner=23.991460627731737, outer=57.964893657925366, T=2297888, nm=133.3,
         l=-3.9256854319227684e-05, q=6.964795915429256e-05, c=-4.670918950137523e-05)
rng = np.random.default_rng(7)
cases = [("colour", ToneProfile(0.75), {}), ("gray", ToneProfile(0.5, 2, 10, True), {}), ("binary", None, {}),
         ("gray", None, {"pitch_linear":0,"pitch_quadratic":0,"pitch_cubic":0}), ("colour", ToneProfile(0.0), {"start_angle_degrees": 37.5, "usable_sectors": 16*100000})]
for name, tone, extra in cases:
    kw = dict(pitch_linear=G['l'], pitch_quadratic=G['q'], pitch_cubic=G['c'], tone=tone); kw.update(extra)
    opts = DvdStreamingOptions(G['T'], G['inner'], G['outer'], **kw)
    img = RasterImage.load(f"_scratch/{name}.png")
    gen = BlockGenerator(img, opts); geom = opts.sampler_geometry()
    bad = 0; checked = 0
    for b in list(rng.integers(0, gen.total_blocks, 12)) + [0, gen.total_blocks - 1]:
        b = int(b)
        data, ctl, ch = gen.generate(b, 1)
        filler = DotNetRandom(1 + b * 1_000_003 if 1 + b*1_000_003 < 2**31 else ((1 + b*1_000_003 + 2**31) % 2**32) - 2**31).next_bytes(32768)
        for p in list(rng.integers(0, 32768, 300)) + [0, 32767]:
            p = int(p)
            exp = ref.payload_byte(img, opts, geom, b, p, filler)
            checked += 1
            if exp != data[0, p]: bad += 1
    t0 = time.perf_counter(); gen.generate(50000, 8); dt = (time.perf_counter()-t0)/8
    print(name, extra, "checked", checked, "bad", bad, f"{dt*1000:.2f} ms/block")
