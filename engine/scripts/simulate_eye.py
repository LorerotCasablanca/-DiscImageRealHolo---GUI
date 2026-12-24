"""What the eyes will see: the written image pushed through the whole DVD chain (ID, EDC, scrambler, PI/PO,
EFMPlus), then the eye model at several positions.

    python scripts/simulate_eye.py --iso out/cubes/cubes_hologram.iso
    python scripts/simulate_eye.py --iso ... --led            # + a red LED, 20 nm wide (every 4th turn)
    python scripts/simulate_eye.py --iso ... --white          # + a white LED (430-690 nm; design the hologram for 560 nm)
    python scripts/simulate_eye.py --iso ... --stride 4       # every 4th turn only (4x faster preview)
    python scripts/simulate_eye.py --iso disc.iso --meta disc.holograms/02/patch.json   # one of several holograms

Writes next to the image (with --meta: next to that file): sim_eye<dx>.png (simulated | ideal), sim_stereo.png
(left | right, for parallel viewing), sim_parallax.gif (the head moving across the viewing zone), sim_metrics.json,
and the section "Simulation" of VIEWING_KEY.md. A hologram written away from 12 o'clock is seen as from the disc
turned until it is at 12 o'clock; the other holograms of the disc are not simulated.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dvdgrating.geometry import preset_from_meta                       # noqa: E402
from realholo.chain import IsoReader                                    # noqa: E402
from realholo.config import Design                                      # noqa: E402
from realholo.engine import Patch, dark_sector_q                        # noqa: E402
from realholo.eye import led_sample_count, led_samples, white_led_samples, white_sample_count  # noqa: E402
from realholo.media import medium_of                                   # noqa: E402
from realholo.report import add_simulation                             # noqa: E402
from realholo.simulate import ideal, image_window, iso_levels, marker_ratio, metrics, montage, render, to_png  # noqa: E402

YBIN_MM = 0.05
LED_FWHM_NM = 20.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iso", required=True)
    ap.add_argument("--meta", default=None,
                    help="the patch's description (default: the image's sidecar, ISO.json); for an image of several "
                         "holograms, one patch's patch.json: the views and the figures are written next to it")
    ap.add_argument("--eyes", default="-32.5,0,32.5", help="eye positions (mm sideways) for the still images")
    ap.add_argument("--parallax", type=int, default=7, help="frames of the parallax animation (0: none)")
    ap.add_argument("--stride", type=int, default=1, help="simulate one turn in n (drawn at random)")
    ap.add_argument("--px", type=float, default=0.04, help="image pixel on the disc, mm")
    ap.add_argument("--led", action="store_true", help="also simulate a red LED (20 nm FWHM)")
    ap.add_argument("--white", action="store_true",
                    help="also simulate a phosphor white LED (430-690 nm, weighted by the eye's sensitivity)")
    ap.add_argument("--keep-stills", action="store_true",
                    help="keep the still images and their figures (sim_metrics.json): redo the animation and the LEDs only")
    a = ap.parse_args()
    t0 = time.time()
    meta_path = a.meta or a.iso + ".json"
    base = os.path.dirname(os.path.abspath(meta_path))
    with open(meta_path, encoding="utf-8") as fh:
        meta = json.load(fh)
    if meta.get("patches") and not a.meta:
        raise SystemExit("this image holds several holograms: give one of them with --meta <its folder>/patch.json")
    d = Design.from_json(meta["design"])
    preset = preset_from_meta(meta)
    cloud = dict(np.load(os.path.join(base, meta.get("cloud", "cloud.npz"))))
    patch = Patch(d, preset, cloud)
    if meta.get("clipped_frames"):
        frames = np.load(os.path.join(base, meta["frame_numbers"]))
        patch.retain_frames(np.isin(patch.f, frames))
        if patch.F != meta["frames"] or patch.clipped_frames != meta["clipped_frames"]:
            raise ValueError("The saved frames do not match this clipped hologram.")
    medium = medium_of(meta)
    reader = IsoReader(a.iso, preset.psn_offset, background_q=dark_sector_q(), sector_info=medium.sector_information)
    lev = iso_levels(patch, reader)
    (xr, yr) = image_window(patch, margin_mm=1.0)
    nx = int(round((xr[1] - xr[0]) / a.px))
    aspect = YBIN_MM / a.px
    eyes = [float(v) for v in a.eyes.split(",")]
    say = print
    say(f"{patch.F} frames, image {xr[1] - xr[0]:.1f} x {yr[1] - yr[0]:.1f} mm")
    out = {"iso": os.path.basename(a.iso), "stride": a.stride, "laser": {}}
    metrics_path = os.path.join(base, "sim_metrics.json")
    if a.keep_stills:
        with open(metrics_path, encoding="utf-8") as fh:
            out = json.load(fh)
        eyes = []
    imgs = {}
    if eyes:
        imgs, _ = render(patch, lev, eyes, (None,), nx=nx, ybin_mm=YBIN_MM, turn_stride=a.stride, window=(xr, yr), say=say)
    scale = max([np.percentile(v, 99.8) for v in imgs.values()] or [1.0])
    stills = []
    for ex in eyes:
        img = imgs[(ex, None)]
        ref = ideal(patch, ex, (xr, yr), nx, img.shape[0], blur_px=1.0)
        out["laser"][f"{ex:+.1f}"] = metrics(img, ref)
        mk = meta.get("marker")
        if mk and abs(ex) < 1e-6:
            out["marker"] = marker_ratio(img, ref, (xr, yr), (d.center_mm[0] + mk["x_mm"], d.center_mm[1] + mk["y_mm"]),
                                         mk["side_mm"])
        ps = os.path.join(base, f"_sim{ex:+.0f}.png")
        pr = os.path.join(base, f"_ref{ex:+.0f}.png")
        to_png(img, ps, gamma=0.55, scale=scale, aspect_y=aspect,
               label=f"simulated, laser {d.wavelength_nm:.0f} nm, eye {ex:+.1f} mm")
        to_png(ref, pr, gamma=0.6, aspect_y=aspect, label="target")
        montage([ps, pr], os.path.join(base, f"sim_eye{ex:+.0f}.png"), 2)
        stills.append(ps)
        os.remove(pr)
    if len(stills) >= 2:
        montage([stills[0], stills[-1]], os.path.join(base, "sim_stereo.png"), 2)
    for p in stills:
        os.remove(p)
    del imgs
    if a.parallax > 1:
        from PIL import Image
        half = 0.5 * d.eyebox_mm - 5
        seq = list(np.linspace(-half, half, a.parallax))
        pimgs, _ = render(patch, lev, seq, (None,), nx=nx, ybin_mm=YBIN_MM, turn_stride=max(a.stride, 4),
                          window=(xr, yr), say=say)
        sc = max(np.percentile(v, 99.8) for v in pimgs.values())
        frames = []
        for ex in seq + seq[::-1][1:-1]:
            p = os.path.join(base, "_p.png")
            to_png(pimgs[(ex, None)], p, gamma=0.55, scale=sc, aspect_y=aspect, label=f"head {ex:+.0f} mm")
            with Image.open(p) as im:
                frames.append(im.convert("P").resize((im.width // 2, im.height // 2)))
        frames[0].save(os.path.join(base, "sim_parallax.gif"), save_all=True, append_images=frames[1:], duration=260, loop=0)
        os.remove(os.path.join(base, "_p.png"))
        del pimgs
    if a.led:
        n_lam = led_sample_count(d, float(np.abs(cloud["d"]).max()), LED_FWHM_NM)
        lam, wts = led_samples(d.wavelength_nm, LED_FWHM_NM, n_lam)
        say(f"LED: {n_lam} wavelengths, {lam[0]:.1f}..{lam[-1]:.1f} nm")
        limgs, _ = render(patch, lev, [0.0], (None,), wavelengths=lam, weights=wts, nx=nx, ybin_mm=YBIN_MM,
                          turn_stride=max(a.stride, 4), window=(xr, yr), say=say)
        img = limgs[(0.0, None)]
        ref = ideal(patch, 0.0, (xr, yr), nx, img.shape[0], blur_px=1.0)
        out["led_20nm"] = {"+0.0": metrics(img, ref)}
        to_png(img, os.path.join(base, "sim_eye+0_led.png"), gamma=0.55, aspect_y=aspect,
               label=f"simulated, LED {d.wavelength_nm:.0f} nm FWHM {LED_FWHM_NM:.0f} nm ({n_lam} wavelengths), eye 0")
    if a.white:
        n_lam = white_sample_count(d, float(np.abs(cloud["d"]).max()))
        lam, wts = white_led_samples(n_lam)
        say(f"white LED: {n_lam} wavelengths, {lam[0]:.0f}..{lam[-1]:.0f} nm")
        wimgs, _ = render(patch, lev, [0.0], (None,), wavelengths=lam, weights=wts, nx=nx, ybin_mm=YBIN_MM,
                          turn_stride=max(a.stride, 4), window=(xr, yr), say=say)
        img = wimgs[(0.0, None)]
        ref = ideal(patch, 0.0, (xr, yr), nx, img.shape[0], blur_px=1.0)
        out["white_led"] = {"+0.0": metrics(img, ref)}
        to_png(img, os.path.join(base, "sim_eye+0_white.png"), gamma=0.55, aspect_y=aspect,
               label=f"simulated, white LED ({n_lam} wavelengths), design {d.wavelength_nm:.0f} nm, eye 0")
    out["seconds"] = round(time.time() - t0, 1)
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
    key = os.path.join(base, "VIEWING_KEY.md")
    if os.path.exists(key):
        add_simulation(key, out, d, medium)


if __name__ == "__main__":
    main()
