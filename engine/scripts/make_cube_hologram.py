"""Design a laser hologram of wireframe cubes, of a line set or of a path-traced Mitsuba scene, and write it into a DVD
image (DVD-R, or rewritable DVD-RW / DVD+RW).

    python scripts/make_cube_hologram.py --out out/cubes                 # the largest cubes the disc holds
    python scripts/make_cube_hologram.py --out out/cubes --simulate      # + what the eyes see, from the image
    python scripts/make_cube_hologram.py --out out/small --outer 8 --method points
    python scripts/make_cube_hologram.py --out out/cubes_rw --media dvd-rw --preset "My DVD-RW" --media-id "MID"
    python scripts/make_cube_hologram.py --out out/pentagon --target pentagon.json         # a line set, as large as fits
    python scripts/make_cube_hologram.py --out out/lab --target "...\\scenes\\lab_scene.xml"  # a Mitsuba scene

Steps for the cubes and line sets: an Astarita-style line set -> wires (--method wire, the default: one zone plate per
frame, realholo.wire) or a point cloud (--method points: superposed points, realholo.engine) -> weighted
Gerchberg-Saxton with the EFMPlus Viterbi search as its projection (or, --method points --optimizer sgd, the binary
SGD of realholo.sgd; or --method points --optimizer mpgs, the experimental layer-based multi-plane Gerchberg-Saxton
of realholo.multiplane, which constrains one depth layer per pass) -> the image (.iso, no file system), PO parity
steered, with its sidecar, viewing key, set-up drawing and target views.

Steps for a scene (--target *.xml, realholo.scene): its camera's view fitted into the disc's one static frame (the
largest that fits, depth compressed when it is too deep) -> Mitsuba path tracing from eye positions across the
eyebox: points on the visible surfaces (virtual image points behind mirrors and lenses) with their radiance towards
every eye (shading, occlusion) -> realholo.engine.SceneEngine -> the binary SGD of realholo.sgd, as for the DMD frames
of Binary Path Tracing: amplitudes, then the bits with the Viterbi search in the loop, intensity loss against the
path-traced targets, sequential compensation along the spiral -> the image as above.

--outer 0 (the default) makes the target as large as the recordable ring allows; the lamp angle is set so that the
grating periods the hologram needs sit in the middle of the band a burner can write.

A rewritable disc (--media dvd-rw / dvd+rw) takes the same hologram, but its spiral is its own: it needs a
calibration measured on those discs (--preset) and their code (--media-id, read by scripts\\media_id.ps1).

--preset disc reads the disc and the burner in the drive and takes the calibration scripts\\calibration.ps1 chooses
for them (data/calibrations.json, or a disc-probe measurement), with the disc's kind and code:

    python scripts/make_cube_hologram.py --out out/cubes_mydisc --preset disc
"""
import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from realholo import calibrations, fit, target                      # noqa: E402
from realholo.config import Design                                  # noqa: E402
from realholo.engine import Engine, Patch, SceneEngine              # noqa: E402
from realholo.iso import file_sha256, steer_iso, write_iso, write_sidecar  # noqa: E402
from realholo.media import DEFAULT, MEDIA                           # noqa: E402
from realholo.report import draw_layout, write_key                  # noqa: E402
from realholo.simulate import ideal, image_window, montage, to_png  # noqa: E402
from realholo.wire import WireEngine                                # noqa: E402

MARKER_DEPTH_MM = 2.0             # the reference square sits just behind the disc: it hardly moves with the head


def target_kind(spec):
    """cubes, lineset (.json) or scene (.xml) from --target; the path resolved (as given, else from the project)."""
    if spec.strip().casefold() == "cubes":
        return "cubes", None
    path = spec if os.path.isfile(spec) else os.path.join(ROOT, spec)
    if not os.path.isfile(path):
        raise SystemExit(f"--target: no file {spec} (and not 'cubes')")
    ext = os.path.splitext(path)[1].casefold()
    if ext not in (".json", ".xml"):
        raise SystemExit("--target takes cubes, a line set .json or a Mitsuba scene .xml")
    return ("lineset" if ext == ".json" else "scene"), os.path.abspath(path)


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "out", "cubes"))
    ap.add_argument("--name", default=None, help="image name (default: cubes_hologram, <file>_hologram)")
    ap.add_argument("--target", default="cubes",
                    help="what the disc shows: cubes (two wireframe cubes, the default), a line set .json (Astarita's "
                         "points and lines, as target_lineset.json writes them) or a Mitsuba scene .xml (path traced: "
                         "its camera's view, with shading, occlusion, mirrors and lenses; needs mitsuba)")
    ap.add_argument("--method", choices=("wire", "points"), default=None,
                    help="cubes and line sets: wire (the default) or points; a scene is always a point cloud")
    ap.add_argument("--preset", default="verbatim-dvd-r-azo-43533",
                    help="disc calibration: a built-in preset id, a DiscImageStudio preset id/name, a .discproj, a "
                         "preset .json (disc-probe's disexport), auto (the newest DiscImageStudio preset), or disc "
                         "(the one scripts\\calibration.ps1 chooses for the disc and the burner in the drive). It "
                         "must belong to the discs to be burned")
    ap.add_argument("--media", choices=sorted(MEDIA), default=DEFAULT,
                    help="kind of disc the calibration was measured on and the image is for; the burn script accepts "
                         "no other kind, and erases / overwrites a used rewritable disc only after a confirmation")
    ap.add_argument("--media-id", action="append", default=None,
                    help="manufacturer code (MID) of the discs the calibration belongs to, e.g. 'MCC 03RG20' "
                         "(repeatable); data/calibrations.json knows it for its calibrations")
    ap.add_argument("--wavelength", type=float, default=650.0,
                    help="design wavelength, nm (650: laser pointer; 560: a white LED torch, see --simulate --white "
                         "in simulate_eye.py)")
    ap.add_argument("--outer", type=float, default=0.0,
                    help="size of the target, mm: the outer cube's edge, a line set's longest side, a scene's width "
                         "(0: the largest that fits)")
    ap.add_argument("--inner-ratio", type=float, default=0.45, help="inner cube edge / outer (0: none)")
    ap.add_argument("--near", type=float, default=6.0,
                    help="depth of the nearest point behind the disc, mm; negative: that far in front of the disc (a "
                         "relief: the target comes out of the disc; with --method wire it lies wholly in front)")
    ap.add_argument("--yaw", type=float, default=None, help="turn of the cubes / line set about the vertical, deg "
                                                            "(default 35 for the cubes, 0 for a line set)")
    ap.add_argument("--pitch", type=float, default=None, help="turn about the horizontal, deg (25 for the cubes, 0)")
    ap.add_argument("--radius", type=float, default=0.0, help="patch centre from the hub, mm (0: fitted, or 40)")
    ap.add_argument("--angle", type=float, default=0.0,
                    help="where the patch is on the disc, degrees clockwise from 12 o'clock (90: 3 o'clock). It is "
                         "designed as at 12 o'clock and seen by turning the disc until it is there")
    ap.add_argument("--eye-distance", type=float, default=400.0)
    ap.add_argument("--eyebox", type=float, default=100.0)
    ap.add_argument("--lamp-distance", type=float, default=800.0)
    ap.add_argument("--carrier-u", type=float, default=0.0, help="lamp angle as sin (0: centred in the usable band)")
    ap.add_argument("--thickness", type=float, default=0.15, help="thickness of a line on the disc, mm")
    ap.add_argument("--marker", type=float, default=2.5, help="side of the bright reference square, mm (0: none)")
    ap.add_argument("--spacing", type=float, default=0.10, help="points method: spacing along the lines, mm")
    ap.add_argument("--iterations", type=int, default=5, help="WGS iterations after the random-superposition pass")
    ap.add_argument("--gamma", type=float, default=0.0, help="WGS step exponent (0: 0.8 for wires, 0.5 for points)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-iso", action="store_true",
                    help="design only (no image): the patch's frames and bytes stay in --out (frames.npy, "
                         "frame_bytes.npy, patch.json) for realholo.multi to put several patches on one disc")
    ap.add_argument("--layout-only", action="store_true",
                    help="build and validate the patch geometry without pairing points or optimising any bytes")
    ap.add_argument("--simulate", action="store_true", help="simulate the eye views from the written image")
    sc = ap.add_argument_group("scene targets (--target *.xml, realholo.scene)")
    sc.add_argument("--max-depth", type=float, default=40.0,
                    help="deepest point behind the disc, mm (negative: the farthest point that far in front of it)")
    sc.add_argument("--center-depth", action="store_true",
                    help="centre the scene on the disc plane; --near and --max-depth must be opposite limits")
    sc.add_argument("--depth-scale", type=float, default=0.0,
                    help="depth / width of the scene on the disc against the original (0: auto, 1 when the scene "
                         "fits within --max-depth, else compressed down to 0.1 before it is made smaller; "
                         "1: proportions kept)")
    sc.add_argument("--eye-samples", type=int, default=21,
                    help="eye positions across the eyebox at which every point's radiance is path traced")
    sc.add_argument("--sample-eyes", type=int, default=5,
                    help="of which these look for points (centre, edges, quarters: what the sides see behind edges)")
    sc.add_argument("--spp", type=int, default=16, help="paths per point and eye position")
    sc.add_argument("--channel", choices=("r", "g", "b", "y"), default="r",
                    help="the scene's RGB channel a red laser sees (y: luminance)")
    sc.add_argument("--max-bounces", type=int, default=6, help="path length of the nested path tracer")
    sc.add_argument("--deal", default="auto",
                    help="classes of turns the points are dealt out to (auto: by the number of point-frame pairs)")
    op = ap.add_argument_group("optimisation")
    op.add_argument("--optimizer", choices=("auto", "sgd", "wgs", "mpgs"), default="auto",
                    help="sgd: binary SGD as for the DMD frames (realholo.sgd; the default for scenes); wgs: weighted "
                         "Gerchberg-Saxton (the default for cubes and line sets, the only one for wires); mpgs: "
                         "layer-based multi-plane Gerchberg-Saxton (experimental, points only: realholo.multiplane)")
    op.add_argument("--layers", type=int, default=4,
                    help="mpgs: depth layers the points are grouped into (one layer is constrained per pass)")
    op.add_argument("--amp-iters", type=int, default=4, help="SGD: full passes moving the points' amplitudes")
    op.add_argument("--complex-iters", type=int, default=0, help="SGD: complex-loss iterations per group of frames")
    op.add_argument("--intensity-iters", type=int, default=6, help="SGD: intensity-loss iterations per group")
    op.add_argument("--group", type=int, default=10000, help="SGD: sync frames per group (sequential compensation)")
    op.add_argument("--alpha", type=float, default=1.0, help="SGD: error diffusion into the later groups (0: none)")
    op.add_argument("--lr", type=float, default=0.05, help="SGD: Adam step on the per-bit logits")
    op.add_argument("--w-eff", type=float, default=0.0, help="SGD: weight of the efficiency term")
    op.add_argument("--intensity-gamma", type=float, default=1.0, help="SGD: the intensity loss compares I^gamma")
    op.add_argument("--brightness", type=float, default=1.0, help="SGD: factor on the fixed intensity target")
    op.add_argument("--early-stop", type=float, default=0.0, metavar="TOL",
                    help="stop the WGS / amplitude passes once the figure of merit has not improved by this relative "
                         "amount for --patience passes (0: run every pass)")
    op.add_argument("--patience", type=int, default=3, help="passes without improvement before an early stop")
    op.add_argument("--stop-file", default=None,
                    help="if this file appears, finish after the current pass and keep the best pass so far")
    return ap.parse_args()


def main():
    a = parse()
    os.makedirs(a.out, exist_ok=True)
    say = print
    t0 = time.time()
    chosen = None
    if a.preset == "disc":
        chosen = calibrations.from_drive(say)
        a.preset, a.media = chosen["Preset"], chosen["Media"]
        a.media_id = a.media_id or [chosen["Mid"]]
    preset = calibrations.resolve(a.preset)
    medium = MEDIA[a.media]
    entry = calibrations.entry_for(preset.id)
    say(f"calibration {preset.id}: {preset.inner_mm:.4f}..{preset.outer_mm:.4f} mm, {preset.total_sectors} sectors")
    if entry and entry["media"] != medium.id:
        raise SystemExit(f"the calibration {preset.id} was measured on {MEDIA[entry['media']].label} discs "
                         f"({', '.join(entry['mids'])}); a {medium.label} has another spiral: calibrate those "
                         f"discs and give that calibration with --preset, their code with --media-id")
    media_ids = a.media_id or (entry or {}).get("mids")
    if not media_ids:
        raise SystemExit(f"which discs does the calibration {preset.id} belong to? Give their MID with --media-id "
                         f"(scripts\\media_id.ps1 reads it from a disc in the burner)")
    say(f"for {medium.label} discs with MID {', '.join(media_ids)}")
    d = Design(wavelength_nm=a.wavelength, center_mm=(0.0, a.radius or 40.0), eye_distance_mm=a.eye_distance,
               eyebox_mm=a.eyebox, lamp_distance_mm=a.lamp_distance, carrier_u=a.carrier_u or 0.45,
               row_mm=a.thickness, spacing_mm=a.spacing, angle_deg=a.angle % 360.0)
    kind, path = target_kind(a.target)
    stem = os.path.splitext(os.path.basename(path))[0] if path else "cubes"
    a.name = a.name or f"{stem}_hologram"
    if kind == "scene":
        if a.method == "wire":
            raise SystemExit("a scene is a point cloud: --method wire is for cubes and line sets")
        a.method = "points"
    a.method = a.method or "wire"
    optimizer = a.optimizer if a.optimizer != "auto" else ("sgd" if kind == "scene" else "wgs")
    if optimizer in ("sgd", "mpgs") and a.method == "wire":
        raise SystemExit(f"the wire engine levels shares of lit turns (wgs): for the {optimizer.upper()} use "
                         "--method points")
    yaw = (35.0 if kind == "cubes" else 0.0) if a.yaw is None else a.yaw
    pitch = (25.0 if kind == "cubes" else 0.0) if a.pitch is None else a.pitch

    def num(v):
        return f"{v:.4g}"

    marker = scene_info = None
    pts = lines = None
    if kind == "scene":
        from realholo import scene as sc
        opt = sc.SceneOptions(near_mm=a.near, max_depth_mm=a.max_depth, depth_scale=a.depth_scale, size_mm=a.outer,
                              eye_samples=a.eye_samples, sample_eyes=a.sample_eyes, spp=a.spp, channel=a.channel,
                              max_bounces=a.max_bounces, seed=a.seed, center_depth=a.center_depth)
        cloud, d, scene_info = sc.trace_scene(path, d, preset, opt, say=say)
        if a.radius:
            d = dataclasses.replace(d, center_mm=(0.0, a.radius))
        k = scene_info["map"]["depth_scale"]
        text = (f"the scene “{stem}” (Mitsuba path tracing: {len(cloud['x'])} points with their light towards "
                f"{len(cloud['eyes'])} eye positions" + (f", depth scaled by {num(k)}" if k < 1 else "")
                + ")")
        with open(os.path.join(a.out, "scene_fit.json"), "w", encoding="utf-8") as fh:
            json.dump(scene_info, fh, indent=1)
    else:
        # a wire stays on one side of the disc: in front of it, the whole drawing in front
        far = -d.d_min_mm if a.method == "wire" and a.near < 0 else None
        if kind == "cubes":
            edge = a.outer
            if edge <= 0:
                edge, yc = fit.fit_cubes(d, preset, a.inner_ratio, yaw, pitch, a.near, far_mm=far)
                d = dataclasses.replace(d, center_mm=(0.0, a.radius or yc))
                say(f"largest outer cube: edge {edge} mm, patch centre {d.center_mm[1]} mm from the hub")
            pts, lines = fit.cubes_lineset(edge, a.inner_ratio, yaw, pitch, a.near)
            inner = edge * a.inner_ratio
            text = (f"two concentric wireframe cubes (edges {num(edge)} and {num(inner)} mm)" if a.inner_ratio > 0
                    else f"a wireframe cube (edge {num(edge)} mm)") + f", rotated by {num(yaw)}° (yaw) and {num(pitch)}° (pitch)"
        else:
            raw, lines = fit.load_lineset(path)
            size = a.outer
            if size <= 0:
                size, yc = fit.fit_lineset(d, preset, raw, lines, yaw, pitch, a.near, far_mm=far)
                d = dataclasses.replace(d, center_mm=(0.0, a.radius or yc))
                say(f"largest line set: {size} mm on its longest side, patch centre {d.center_mm[1]} mm from the hub")
            pts = fit.place_lineset(raw, size, yaw, pitch, a.near)
            text = f"the wire drawing “{stem}” ({len(lines)} lines, {num(size)} mm on its longest side)"
        if far is not None and -float(pts[:, 2].min()) > far:
            raise SystemExit(f"with --near {a.near:g} the wires reach {-float(pts[:, 2].min()):+.1f} mm (behind the "
                             f"disc); the wire method keeps a drawing wholly in front ({far:+.1f} mm at most): make "
                             f"it smaller (--outer), bring --near farther out, or use --method points")
        if a.method == "wire":
            wires = target.lineset_to_wires(pts, lines, a.thickness)
            if a.marker > 0:
                cube_cloud = target.wires_cloud(wires, d.eye_distance_mm, 0.1)
                mx, my, gap = fit.marker_place(cube_cloud, a.marker)
                wires = target.merge_wires(wires, target.marker_wires(mx, my, a.marker, MARKER_DEPTH_MM,
                                                                      d.eye_distance_mm, a.thickness))
                marker = {"x_mm": round(mx, 2), "y_mm": round(my, 2), "side_mm": a.marker, "depth_mm": MARKER_DEPTH_MM,
                          "gap_to_lines_mm": round(gap, 2)}
            cloud = target.wires_cloud(wires, d.eye_distance_mm, 0.05)
        else:
            cloud = target.sample_lineset(pts, lines, d.eye_distance_mm, d.spacing_mm, d.d_min_mm)
    if not a.carrier_u:
        d, _, _ = fit.centre_carrier(d, cloud, preset)
    depth = cloud["d"][cloud["line"] < len(lines)] if lines is not None else cloud["d"]
    say(f"target: {text}; depth {depth.min():+.1f}..{depth.max():+.1f} mm, drawing "
        f"{cloud['xcr'].max() - cloud['xcr'].min():.1f} x {cloud['ycr'].max() - cloud['ycr'].min():.1f} mm")
    if pts is not None:
        with open(os.path.join(a.out, "target_lineset.json"), "w", encoding="utf-8") as fh:
            json.dump({"format": "Astarita line set: points (N, 3) mm, design frame x right, y up, z towards the viewer",
                       "points": pts.round(6).tolist(), "lines": lines.tolist(), "description": text,
                       "marker": marker}, fh, indent=1)
    np.savez(os.path.join(a.out, "cloud.npz"), **cloud)

    if a.layout_only:
        eng = Patch(d, preset, cloud, say=say)
    elif a.method == "wire":
        eng = WireEngine(d, preset, wires, cloud, seed=a.seed, say=say)
    elif kind == "scene":
        eng = SceneEngine(d, preset, cloud, deal=a.deal if a.deal == "auto" else int(a.deal), seed=a.seed, say=say)
    else:
        eng = Engine(d, preset, cloud, say=say)
    lo, hi = eng.u_range()
    b_lo, b_hi = fit.band_limits(d.wavelength_nm, preset.channel_bit_nm)
    T = preset.channel_bit_nm
    say(f"lamp {d.lamp_angle_deg:.1f} deg right of the line of sight; u {lo:.3f}..{hi:.3f} of the usable "
        f"{b_lo:.3f}..{b_hi:.3f} (periods {a.wavelength / hi / T:.1f}T..{a.wavelength / lo / T:.1f}T); "
        f"ring clearance {eng.ring_clearance[0]:.2f} mm inside, {eng.ring_clearance[1]:.2f} mm outside")
    if lo < b_lo or hi > b_hi:
        raise SystemExit("the hologram needs grating periods outside the usable band: make the eyebox or the target "
                         "smaller, or the viewing distance longer")
    arcs = fit.filler_lines(d, cloud, preset)
    for name, a_ in arcs.items():
        gaps = ", ".join("not on the disc" if v is None else f"{v:.1f} mm" for v in a_["gap_mm"])
        b = a_["on_drawing_beyond_eyebox"]
        say(f"dark filler's {name} line (u {a_['u']}): from the drawing, for an eye at the left edge, the centre, the "
            f"right edge of the eyebox: {gaps}"
            + (f"; on the drawing {b['mm']:.0f} mm beyond the {b['side']} edge" if b else ""))
    if any(v is not None and v < 2.0 for a_ in arcs.values() for v in a_["gap_mm"]):
        raise SystemExit("a line of the dark filler shows on the drawing inside the eyebox: make the eyebox narrower")
    d.save(os.path.join(a.out, "design.json"))
    if a.layout_only:
        return
    from realholo.stopping import EarlyStop
    stopper = EarlyStop(a.early_stop, a.patience, a.stop_file, say=say)
    if a.method == "wire":
        data, history = eng.run(iterations=a.iterations, seed=a.seed, gamma=a.gamma or 0.8, stopper=stopper)
        np.savez(os.path.join(a.out, "wires.npz"), **wires, share_of_lit_turns=eng.q, light=eng.light,
                 stretch_wire=eng.bin_wire, stretch_mm=eng.bin_len)
    elif optimizer == "wgs":
        tj = getattr(eng, "targets", None)
        data, history = eng.run(iterations=a.iterations, seed=a.seed, gamma=a.gamma or 0.5, targets=tj,
                                w0=getattr(eng, "w0", None), stopper=stopper)
        np.save(os.path.join(a.out, "point_power.npy"), eng.point_power)
    elif optimizer == "mpgs":
        from realholo import multiplane
        data, history = multiplane.run_layers(eng, layers=a.layers, iterations=a.iterations, seed=a.seed,
                                              gamma=a.gamma or 0.5, targets=getattr(eng, "targets", None),
                                              w0=getattr(eng, "w0", None), stopper=stopper)
        np.save(os.path.join(a.out, "point_power.npy"), eng.point_power)
    else:
        import cupy as cp
        from realholo import sgd
        rng = np.random.default_rng(a.seed)
        tj = eng.targets if kind == "scene" else np.ones(eng.n_points)
        w0 = eng.w0 if kind == "scene" else np.ones(eng.n_points)
        phi = cp.asarray(rng.uniform(-np.pi, np.pi, max(eng.n_pairs, 1)).astype(np.float32))
        data, history = sgd.optimize(eng, cp.asarray(w0.astype(np.float32)), phi, tj, amp_iters=a.amp_iters,
                                     complex_iters=a.complex_iters, intensity_iters=a.intensity_iters, group=a.group,
                                     alpha=a.alpha, lr=a.lr, w_eff=a.w_eff, gamma=a.intensity_gamma,
                                     brightness=a.brightness, say=say, stopper=stopper)
        np.save(os.path.join(a.out, "point_power.npy"), eng.point_power)
        with open(os.path.join(a.out, "sgd_groups.json"), "w", encoding="utf-8") as fh:
            json.dump(getattr(eng, "sgd_groups", []), fh)
    with open(os.path.join(a.out, "gs_history.json"), "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=1)

    win = image_window(eng)
    nx = 720
    ny = int(round(nx * (win[1][1] - win[1][0]) / (win[0][1] - win[0][0])))
    paths = []
    for ex, lab in ((-32.5, "left eye"), (0.0, "centre"), (32.5, "right eye")):
        p = os.path.join(a.out, f"_t{ex:+.0f}.png")
        to_png(ideal(eng, ex, win, nx, ny), p, gamma=0.6, label=f"target, {lab}")
        paths.append(p)
    montage(paths, os.path.join(a.out, "target_views.png"), 3)
    for p in paths:
        os.remove(p)
    draw_layout(eng, os.path.join(a.out, "setup.png"))

    extra = {"method": a.method, "optimizer": "wgs" if a.method == "wire" else optimizer, "target_kind": kind,
             "target": path or "cubes", "target_text": text, "lineset": "target_lineset.json" if pts is not None else None,
             "cloud": "cloud.npz", "scene_fit": "scene_fit.json" if scene_info else None,
             "marker": marker, "cube_depth_mm": [round(float(depth.min()), 2), round(float(depth.max()), 2)],
             "u_range": [round(lo, 4), round(hi, 4)], "u_band": [round(b_lo, 4), round(b_hi, 4)],
             "filler_lines": arcs, "media": medium.id, "media_ids": media_ids,
             "ring_clearance_mm": [round(v, 3) for v in eng.ring_clearance]}
    if optimizer == "mpgs":
        extra["multiplane"] = getattr(eng, "layer_info", None)
    if chosen:
        extra["calibration_choice"] = {k: chosen.get(k) for k in ("Recorder", "Firmware", "Mid", "Source", "Match", "Note")}
    if a.no_iso:
        from realholo.multi import save_part
        save_part(a.out, eng, data, history, extra)
    else:
        iso = os.path.join(a.out, a.name + ".iso")
        total = write_iso(iso, eng, data, say=say)
        extra["po_steering"] = steer_iso(iso, eng, data, total, say=say)
        say("hashing the image ...")
        extra["sha256"] = file_sha256(iso)
        meta = write_sidecar(iso + ".json", eng, total, history, extra)
        write_key(eng, meta, os.path.join(a.out, "VIEWING_KEY.md"), iso)
        say(f"sha256 {extra['sha256']}")
    say(f"done in {time.time() - t0:.0f} s -> {a.out}")
    if a.simulate and not a.no_iso:
        import subprocess
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "simulate_eye.py"), "--iso", iso], check=True)


if __name__ == "__main__":
    main()
