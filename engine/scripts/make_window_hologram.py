"""A whole-disc window hologram: a path-traced Mitsuba scene seen through the entire disc, written into a DVD image.

    python scripts/make_window_hologram.py --scene "...\\scenes\\window_dragon_bunny.xml" --out out\\window

Scene and hologram are thought of on the full circle, hub included, and only the recordable ring is written: every
eye sees the scene through the part of the disc its lines of sight cross, as through an analogue hologram with its
middle covered (realholo.window). The scene is taken at true scale: its camera is the central eye, the disc is the
window --eye-distance in front of it, centred on its axis (scripts/build_window_scene.py writes such a scene). What
the scene has behind the disc is seen inside it; what it has between the eye and the disc comes out of it
(scripts/hologram_wizard.py builds either scene and runs this script).

Steps: the lamp angle for the widest window -> path tracing through the window from eye positions across the eyebox
(realholo.scene.trace_window) -> the frames and (point, frame) pairs of the whole spiral, block by block
(realholo.disc.DiscEngine) -> passes that move the points' amplitudes, the EFMPlus Viterbi search as the projection
-> the image of the whole disc with the dark filler of every zone, the PO parity steered, sampled blocks checked
against the exact chain (realholo.disc_iso) -> sidecar, viewing key, target views.

--ring R0 R1 writes the scene only between two radii (the rest of the disc dark): a quick trial of the whole chain.

--radial TARGETS SHARK_GLB, instead of --scene: five subjects (dragon, icosahedron, shark, tesseract, bunny), each
upright in its own sector of the disc, seen one at a time by rotating the DVD until it is at twelve o'clock; --side
puts them behind the disc or in front of it (scripts/build_radial_scene.py).
"""
import argparse
import dataclasses
import json
import os
import shutil
import sys
import time
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dvdgrating.holo.channel import FRAME_BITS                       # noqa: E402
from realholo import calibrations, radial, window                    # noqa: E402
from realholo.config import Design                                   # noqa: E402
from realholo.iso import file_sha256                                 # noqa: E402
from realholo.media import DEFAULT, MEDIA                            # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--scene", help="Mitsuba scene .xml at true scale (see the text above)")
    src.add_argument("--radial", nargs=2, metavar=("TARGETS", "SHARK_GLB"), help="five independently rotated views")
    src.add_argument("--radiale", dest="radial", nargs=2, default=argparse.SUPPRESS, help=argparse.SUPPRESS)  # earlier name
    from build_window_scene import add_side_option
    add_side_option(ap, "front", "depth placement for --radial: behind the disc or in front of it")
    ap.add_argument("--out")
    ap.add_argument("--name", default=None, help="image name (default: <scene>_window)")
    ap.add_argument("--describe", default=None, help="what the scene shows, for the viewing key (English)")
    ap.add_argument("--preset", default="verbatim-dvd-r-azo-43533",
                    help="disc calibration, as scripts/make_cube_hologram.py: it must belong to the discs to be burned")
    ap.add_argument("--twist", type=float, default=0.0, metavar="DEG_PER_MM",
                    help="angular drift of the burned track seen on a test disc, degrees per mm of radius, positive "
                         "clockwise outwards seen from the read side; the layout follows it")
    ap.add_argument("--media", choices=sorted(MEDIA), default=DEFAULT)
    ap.add_argument("--media-id", action="append", default=None, help="manufacturer code (MID) of the discs")
    ap.add_argument("--wavelength", type=float, default=650.0)
    ap.add_argument("--eye-distance", type=float, default=400.0)
    ap.add_argument("--eyebox", type=float, default=100.0)
    ap.add_argument("--lamp-distance", type=float, default=800.0)
    ap.add_argument("--u-lo", type=float, default=0.19,
                    help="the window ends where |u| falls below this (0.19: the Viterbi search still puts 39 %% of "
                         "the light of the best periods on the fringes)")
    ap.add_argument("--thickness", type=float, default=0.15, help="height of a point's row on the disc, mm")
    ap.add_argument("--spacing", type=float, default=0.10, help="spacing of the points across the disc, mm")
    ap.add_argument("--mm-per-unit", type=float, default=1000.0, help="the scene's unit (1000: metres)")
    ap.add_argument("--max-depth", type=float, default=150.0, help="points deeper than this behind the disc are left out, mm")
    ap.add_argument("--max-front", type=float, default=100.0,
                    help="points farther than this in front of the disc are left out, mm; what the scene has between "
                         "the eye and the disc comes out of the disc (a real image)")
    ap.add_argument("--eye-samples", type=int, default=21)
    ap.add_argument("--sample-eyes", type=int, default=5)
    ap.add_argument("--spp", type=int, default=16)
    ap.add_argument("--channel", choices=("r", "g", "b", "y"), default="r")
    ap.add_argument("--max-bounces", type=int, default=6)
    ap.add_argument("--deal", type=int, default=3,
                    help="classes of turns the points are dealt out to; odd, so that every point meets all the 32 "
                         "grey levels of the lit decision (they repeat every 4 blocks of 8 turns)")
    ap.add_argument("--amp-iters", type=int, default=5, help="passes that move the points' amplitudes")
    ap.add_argument("--early-stop", type=float, default=0.0, metavar="TOL",
                    help="stop the amplitude passes once the fit error has not improved by this relative amount for "
                         "--patience passes (0: run every pass)")
    ap.add_argument("--patience", type=int, default=3, help="passes without improvement before an early stop")
    ap.add_argument("--stop-file", default=None,
                    help="if this file appears, finish after the current pass and keep the best pass so far")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ring", type=float, nargs=2, default=None, metavar=("R0", "R1"),
                    help="write the scene only between these radii, mm (a trial)")
    ap.add_argument("--reuse-cloud", action="store_true", help="take cloud.npz and design.json of an earlier run in --out")
    ap.add_argument("--no-iso", action="store_true", help="design only (no image)")
    ap.add_argument("--verify-blocks", type=int, default=24, help="ECC blocks checked against the exact chain")
    ap.add_argument("--keep-work", action="store_true", help="keep the pairs and the frames' bytes (out\\..\\_work)")
    return ap.parse_args()


def target_views(d, preset, band, cloud, path, half=60.0):
    """What the left eye, the central eye and the right eye should see on the disc: the points with the light they
    send to that eye, faded as the window fades, the recordable ring drawn over them. One pixel per row of points."""
    from PIL import Image, ImageDraw
    from realholo.simulate import ideal, montage, to_png
    px = int(round(2 * half / d.row_mm))
    eta = window.support(d, preset, band, cloud["x"], cloud["d"], cloud["ycr"], cloud["eyes"])
    view = types.SimpleNamespace(design=d, cloud={**cloud, "L": np.asarray(cloud["L"]) * eta})
    win = ((-half, half), (-half, half))
    paths = []
    for ex, lab in ((-32.5, "left eye"), (0.0, "centre"), (32.5, "right eye")):
        p = f"{path}_{ex:+.0f}.png"
        to_png(ideal(view, ex, win, px, px), p, gamma=0.6, label=f"target, {lab}")
        im = Image.open(p).convert("RGB")
        dr = ImageDraw.Draw(im)
        s, c = px / (2 * half), px / 2
        for r in (preset.inner_mm, preset.outer_mm):
            dr.ellipse([c - r * s, c - r * s, c + r * s, c + r * s], outline=(90, 90, 110))
        im.save(p)
        paths.append(p)
    montage(paths, path, 3)
    for p in paths:
        os.remove(p)


def radial_map(d, preset, cloud, path):
    """Map of intended central views, not five objects visible at once."""
    from PIL import Image, ImageChops, ImageDraw
    from realholo.simulate import ideal
    size, half = 800, 62
    im = Image.new("L", (size, size))
    for i, angle in enumerate(radial.DEGREES):
        c = radial.local_cloud(cloud, i)
        img = ideal(types.SimpleNamespace(design=d, cloud=c), 0, ((-half, half), (-half, half)), size, size)
        scale = np.percentile(img[img > 0], 98)
        tile = Image.fromarray((255 * np.clip(img / scale, 0, 1) ** 0.6).astype("uint8"))
        im = ImageChops.lighter(im, tile.rotate(-angle, Image.Resampling.BICUBIC))
    dr = ImageDraw.Draw(im)
    for r in (7.5, preset.inner_mm, preset.outer_mm, 60):
        a = (1 - r / half) * size / 2
        dr.ellipse((a, a, size - a, size - a), outline=95)
    dr.text((12, 8), "Map of the recorded side - bring the chosen figure to 12 o'clock", fill=225)
    im.save(path)


def main():
    a = parse()
    a.radial = getattr(a, "radial", None)
    a.out = a.out or os.path.join(ROOT, "out", f"radial_{a.side}" if a.radial else "window")
    os.makedirs(a.out, exist_ok=True)
    say = print
    t0 = time.time()
    if a.radial and (a.reuse_cloud or a.mm_per_unit != 1000):
        raise SystemExit("--radial builds its own true-scale scenes; --reuse-cloud and a different --mm-per-unit do not apply")
    if a.scene and not os.path.isfile(a.scene):
        raise SystemExit(f"--scene: no file {a.scene}")
    preset = calibrations.resolve(a.preset)
    medium = MEDIA[a.media]
    entry = calibrations.entry_for(preset.id)
    say(f"calibration {preset.id}: {preset.inner_mm:.4f}..{preset.outer_mm:.4f} mm, {preset.total_sectors} sectors")
    if a.twist:
        preset = dataclasses.replace(preset, twist_deg_per_mm=a.twist)
        say(f"twist {a.twist:+.3f} deg/mm: {a.twist * (preset.outer_mm - preset.inner_mm):+.1f} deg from the inner "
            f"to the outer radius")
    if entry and entry["media"] != medium.id:
        raise SystemExit(f"the calibration {preset.id} was measured on {MEDIA[entry['media']].label} discs; a "
                         f"{medium.label} has another spiral: give its calibration with --preset")
    media_ids = a.media_id or (entry or {}).get("mids")
    if not media_ids:
        raise SystemExit(f"which discs does the calibration {preset.id} belong to? Give their MID with --media-id")
    say(f"for {medium.label} discs with MID {', '.join(media_ids)}")
    stem = f"radial_{a.side}" if a.radial else os.path.splitext(os.path.basename(a.scene))[0]
    a.name = a.name or (stem if a.radial else f"{stem}_window")
    cloud_path, design_path = os.path.join(a.out, "cloud.npz"), os.path.join(a.out, "design.json")

    d = Design(wavelength_nm=a.wavelength, center_mm=(0.0, 0.0), eye_distance_mm=a.eye_distance, eyebox_mm=a.eyebox,
               lamp_distance_mm=a.lamp_distance, carrier_u=0.5, row_mm=a.thickness, spacing_mm=a.spacing)
    band = window.Band.of(d, preset, a.u_lo)
    d = window.fit_carrier(d, preset, band)
    fans = window.fan_angles(d, band)
    T = preset.channel_bit_nm
    say(f"lamp {d.lamp_angle_deg:.1f} deg right of the line of sight; |u| {band.u_lo:.3f}..{band.u_hi:.3f} (periods "
        f"{a.wavelength / band.u_hi / T:.1f}T..{a.wavelength / band.u_lo / T:.1f}T); the window's fans end "
        f"{fans['far_side']['ends_deg']:.0f}..{fans['lamp_side']['ends_deg']:.0f} deg from 12 and 6 o'clock for the central "
        f"eye (full brightness to {fans['far_side']['full_deg']:.0f}..{fans['lamp_side']['full_deg']:.0f} deg)")
    scene_info = None
    if a.reuse_cloud and os.path.isfile(cloud_path) and os.path.isfile(design_path):
        with open(design_path, encoding="utf-8") as fh:
            old = Design.from_json(json.load(fh))
        if old.to_json() != d.to_json():
            raise SystemExit(f"--reuse-cloud: {design_path} was made with another viewing geometry")
        cloud = dict(np.load(cloud_path))
        say(f"cloud of {cloud['x'].size} points from {cloud_path}")
    else:
        from realholo import scene as sc
        opt = sc.SceneOptions(max_depth_mm=a.max_depth, max_front_mm=a.max_front, eye_samples=a.eye_samples,
                              sample_eyes=a.sample_eyes, spp=a.spp, channel=a.channel, max_bounces=a.max_bounces,
                              seed=a.seed)
        if a.radial:
            from build_radial_scene import build
            scenes = build(a.out, *a.radial, a.side, d, preset, band)
            parts, scene_info = [], []
            for i, path in enumerate(scenes):
                part, info = sc.trace_window(path, d, preset, band, opt, say=say)
                part["sector"] = np.full(part["x"].size, i, dtype=np.uint8)
                parts.append(part)
                scene_info.append(info)
            cloud = {k: (parts[0][k] if k == "eyes" else np.concatenate([p[k] for p in parts])) for k in parts[0]}
        else:
            cloud, scene_info = sc.trace_window(a.scene, d, preset, band, opt, a.mm_per_unit, say=say)
        np.savez(cloud_path, **cloud)
        with open(os.path.join(a.out, "scene_fit.json"), "w", encoding="utf-8") as fh:
            json.dump(scene_info, fh, indent=1)
        import gc
        gc.collect()
        sc.dr.flush_malloc_cache()
    d.save(design_path)
    text = a.describe or f"the scene “{stem}”"
    text += (f", through the whole disc (Mitsuba path tracing: {cloud['x'].size} points with their light towards "
             f"{len(cloud['eyes'])} eye positions)")
    say(f"target: {text}; depth {cloud['d'].min():.1f}..{cloud['d'].max():.1f} mm")
    if a.radial:
        radial_map(d, preset, cloud, os.path.join(a.out, "map.png"))
    else:
        target_views(d, preset, band, cloud, os.path.join(a.out, "target_views.png"))

    from realholo.disc import DiscEngine
    from realholo import disc_iso
    from realholo.report import draw_window_layout, write_window_key
    work = os.path.join(a.out, "_work")
    eng = DiscEngine(d, preset, cloud, band, work, deal=a.deal, seed=a.seed, say=say)
    eng.prepare(a.ring)
    if eng.F == 0:
        raise SystemExit("no sync frame carries the scene")
    from realholo.stopping import EarlyStop
    bytes_path, history = eng.optimize(amp_iters=a.amp_iters,
                                       stopper=EarlyStop(a.early_stop, a.patience, a.stop_file, say=say))
    np.save(os.path.join(a.out, "point_power.npy"), eng.point_power)
    with open(os.path.join(a.out, "gs_history.json"), "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=1)
    if not a.radial:
        draw_window_layout(eng, os.path.join(a.out, "setup.png"))

    extra = {"method": "points", "optimizer": "amplitudes", "target_kind": "radial" if a.radial else "window",
             "target": [os.path.basename(p) for p in scenes] if a.radial else os.path.abspath(a.scene),
             "target_text": text, "cloud": "cloud.npz",              "scene_fit": "scene_fit.json" if os.path.isfile(os.path.join(a.out, "scene_fit.json")) else None,
             "depth_mm": [round(float(cloud["d"].min()), 2), round(float(cloud["d"].max()), 2)],
             "u_band": [round(band.u_lo, 4), round(band.u_hi, 4)], "media": medium.id, "media_ids": media_ids,
             "ring_mm": list(a.ring) if a.ring else None, "blocks": len(eng.blocks)}
    if a.radial:
        counts = np.zeros(len(radial.NAMES), dtype=np.int64)
        for start in range(0, eng.F, eng.block_frames):
            _, theta = eng.spiral.locate(eng.frames[start:start + eng.block_frames] * FRAME_BITS * eng.t_mm)
            counts += np.bincount(radial.sector(theta), minlength=len(counts))
        extra["sectors_clockwise"] = [
            {"target": name, "degrees": angle, "frames": int(n)} for name, angle, n in zip(radial.NAMES, radial.DEGREES, counts)]
        if not counts.all():
            raise SystemExit(f"missing targets in the encoded sectors: {counts.tolist()}")
    if not a.no_iso:
        iso = os.path.join(a.out, a.name + ".iso")
        t1 = time.time()
        zone, dead = disc_iso.frame_flags(eng)
        say(f"dark filler: {100 * float((zone == 0).mean()):.0f} % of the disc's frames in zone 0 "
            f"({' '.join(f'{b:02X}' for b in window.ZONE_CYCLES[0])}), the rest in zone 1 "
            f"({' '.join(f'{b:02X}' for b in window.ZONE_CYCLES[1])}); {100 * float(dead.mean()):.0f} % in the dark wedges "
            f"({time.time() - t1:.0f} s)")
        disc_iso.write_iso(iso, eng, bytes_path, zone, say=say)
        plan = disc_iso.po_plan(eng, dead)
        extra["po_steering"] = disc_iso.steer_iso(iso, eng, bytes_path, zone, plan, say=say)
        check = disc_iso.verify_iso(iso, eng, bytes_path, zone, plan, a.verify_blocks, meta=extra, say=say)
        with open(os.path.join(a.out, "verify_iso.json"), "w", encoding="utf-8") as fh:
            json.dump(check, fh, indent=1)
        if not check["ok"]:
            raise SystemExit("the image does not go through the exact chain as planned: do not burn it "
                             f"(see {os.path.join(a.out, 'verify_iso.json')})")
        say("hashing the image ...")
        sha = file_sha256(iso)
        check["sha256"] = sha
        with open(os.path.join(a.out, "verify_iso.json"), "w", encoding="utf-8") as fh:
            json.dump(check, fh, indent=1)
        if a.ring:
            # a trial is not a disc to burn: without "sha256" the burn scripts do not take it
            extra["trial_sha256"] = sha
            disc_iso.write_sidecar(iso + ".json", eng, history, extra)
            say(f"trial image (the scene between {a.ring[0]:g} and {a.ring[1]:g} mm only): not for burning")
        else:
            extra["sha256"] = sha
            meta = disc_iso.write_sidecar(iso + ".json", eng, history, extra)
            key = os.path.join(a.out, "VIEWING_KEY.md")
            if a.radial:
                with open(key, "w", encoding="utf-8") as fh:
                    fh.write(f"# Five-sector DVD\n\n![Map of the recorded side](map.png)\n\n"
                             f"Bunny at 11 o'clock, dragon at 1 o'clock, icosahedron at 3 o'clock, shark at 6 o'clock, "
                             f"tesseract at 9 o'clock. Bring one figure at a time to 12 o'clock by rotating the DVD in "
                             f"its plane: its bottom faces the hub, its top the rim. The map shows the positions, not a "
                             f"simultaneous view.\n\n"
                             f"Eyes {d.eye_distance_mm/10:g} cm in front of the centre; red point source "
                             f"({d.wavelength_nm:g} nm) at {d.lamp_distance_mm/10:g} cm, {d.lamp_angle_deg:.1f} degrees "
                             f"to the right. Keep eyes and source still. Avoid the direct beam and the specular reflection.\n\n"
                             f"Burn `{os.path.basename(iso)}` as an image, with its sidecar, on {medium.label} "
                             f"({', '.join(media_ids)}), calibration `{preset.id}`.\n\nSHA-256: `{sha}`\n")
            else:
                write_window_key(eng, meta, key, iso)
        say(f"sha256 {sha}")
    if not a.keep_work:
        shutil.rmtree(work, ignore_errors=True)
    say(f"done in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
