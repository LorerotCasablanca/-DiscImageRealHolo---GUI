import time, sys
from dis_classic.raster import RasterImage
from dis_classic.writer import DvdStreamingOptions
from dis_classic.tone import ToneProfile
from dis_classic import preview, compose
geo = dict(total_sectors=2297888, inner_radius_mm=23.991460627731737, outer_radius_mm=57.964893657925366,
           channel_bit_length_nm=133.3, pitch_linear=-3.9256854319227684e-05, pitch_quadratic=6.964795915429256e-05,
           pitch_cubic=-4.670918950137523e-05)
usable = (2297888 - 608) // 16 * 16
opts = DvdStreamingOptions(**geo, tone=ToneProfile(0.75, 2, 0.0, False), usable_sectors=usable, start_angle_degrees=30)
opts.validate()
print("outer", opts.output_outer_radius_mm, opts.sampling_outer_radius_mm)
t = time.perf_counter()
img = compose.compose("_scratch/colour.png", compose.Placement(rotation_deg=20, offset_x_mm=5, scale=0.9, background="white"), opts.output_outer_radius_mm, 2048)
print("compose", time.perf_counter() - t, img.width, img.height)
preview.save_png(img.rgba, "_scratch/out/canvas.png")
t = time.perf_counter()
sim = preview.render_simulated(img, opts, 512, 8)
print("sim", time.perf_counter() - t)
preview.save_png(sim, "_scratch/out/sim.png")
t = time.perf_counter()
preview.save_png(preview.render_target(img, opts, 512), "_scratch/out/target.png")
preview.save_png(preview.render_layout(img, opts, 512), "_scratch/out/layout.png")
print("tl", time.perf_counter() - t)
