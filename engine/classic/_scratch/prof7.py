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
acc = {}
def tick(name, t):
    now = time.perf_counter(); acc[name] = acc.get(name, 0) + now - t; return now
self = img
for _ in range(50):
    t = time.perf_counter()
    width = self.width
    fx0 = np.floor(px); fy0 = np.floor(py)
    x0 = fx0.astype(np.intp); y0 = fy0.astype(np.intp)
    x1 = x0 + 1; np.minimum(x1, width - 1, out=x1)
    y1 = y0 + 1; np.minimum(y1, self.height - 1, out=y1)
    t = tick("ints", t)
    horizontal = px - fx0; vertical = py - fy0
    one_h = 1 - horizontal; one_v = 1 - vertical
    row0 = y0; row0 *= width; row1 = y1; row1 *= width
    corners = ((row0 + x0, one_h * one_v), (row0 + x1, horizontal * one_v),
               (row1 + x0, one_h * vertical), (row1 + x1, horizontal * vertical))
    t = tick("weights", t)
    count = px.shape[0]
    total_alpha = np.zeros(count); weighted_blue = np.zeros(count); weighted_green = np.zeros(count); weighted_red = np.zeros(count)
    weighted_alpha = np.empty(count); scratch = np.empty(count)
    t = tick("alloc", t)
    for offset, weight in corners:
        pixels = np.take(self._packed, offset).view(np.uint8).reshape(count, 4)
        t = tick("take", t)
        np.multiply(weight, pixels[:, 3], out=weighted_alpha)
        total_alpha += weighted_alpha
        t = tick("alpha", t)
        np.multiply(weighted_alpha, pixels[:, 2], out=scratch); weighted_blue += scratch
        np.multiply(weighted_alpha, pixels[:, 1], out=scratch); weighted_green += scratch
        np.multiply(weighted_alpha, pixels[:, 0], out=scratch); weighted_red += scratch
        t = tick("rgb", t)
    valid = total_alpha > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse_alpha = 1.0 / total_alpha
        weighted_blue *= inverse_alpha; weighted_green *= inverse_alpha; weighted_red *= inverse_alpha
        t = tick("div", t)
        alpha = np.rint(total_alpha); np.clip(alpha, 0, 255, out=alpha)
        alpha = np.where(valid, alpha, 0).astype(np.uint8)
        t = tick("alphaout", t)
        lum = weighted_red; lum *= 0.2126
        np.multiply(weighted_green, 0.7152, out=scratch); lum += scratch
        np.multiply(weighted_blue, 0.0722, out=scratch); lum += scratch
        np.rint(lum, out=lum); np.clip(lum, 0, 255, out=lum)
        lum = np.where(valid, lum, 0).astype(np.uint8)
        t = tick("lum", t)
for k, v in acc.items(): print(f"{k:10s} {v/50*1000:.3f} ms")
