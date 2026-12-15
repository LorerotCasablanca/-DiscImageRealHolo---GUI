import time, numpy as np
from PIL import Image
# test images
h, w = 900, 1200
yy, xx = np.mgrid[0:h, 0:w]
rgba = np.zeros((h, w, 4), np.uint8)
rgba[..., 0] = (xx * 255 // (w - 1)).astype(np.uint8)
rgba[..., 1] = (yy * 255 // (h - 1)).astype(np.uint8)
rgba[..., 2] = ((xx + yy) % 256).astype(np.uint8)
rgba[..., 3] = 255
rgba[:200, :300, 3] = 0
rgba[200:400, :300, 3] = 128
Image.fromarray(rgba, "RGBA").save("_scratch/colour.png")
g = (((xx // 40) + (yy // 40)) % 2 * 255).astype(np.uint8)
Image.fromarray(g[:800, :800], "L").save("_scratch/binary.png")
# grey photo-ish
gr = (128 + 127*np.sin(xx/50.0)*np.cos(yy/70.0)).astype(np.uint8)
Image.fromarray(gr[:1000,:1000], "L").save("_scratch/gray.png")
from dis_classic.raster import RasterImage
from dis_classic.writer import DvdStreamingOptions, BlockGenerator
from dis_classic.tone import ToneProfile
G = dict(inner=23.991460627731737, outer=57.964893657925366, T=2297888, nm=133.3,
         l=-3.9256854319227684e-05, q=6.964795915429256e-05, c=-4.670918950137523e-05)
opts = DvdStreamingOptions(G['T'], G['inner'], G['outer'], pitch_linear=G['l'], pitch_quadratic=G['q'], pitch_cubic=G['c'], tone=ToneProfile(0.75))
for name in ("colour", "binary", "gray"):
    img = RasterImage.load(f"_scratch/{name}.png")
    gen = BlockGenerator(img, opts)
    t0 = time.perf_counter()
    for b in (0, 50000, 143000):
        data, ctl, ch = gen.generate(b, 32)
    dt = (time.perf_counter() - t0) / 96
    print(name, img.has_binary_grayscale_palette, "per block ms", dt*1000, "full single-thread s", dt*gen.total_blocks, ctl)
