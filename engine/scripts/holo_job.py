"""The application's hologram worker: one hologram job of the GUI, computed by the command-line engines.

    holo_job.py --request REQUEST.json [--stop-file PATH]   compute the job; with "preview": true in the request,
                                                            stop where the optimisation would start and draw the
                                                            target and the set-up instead
    holo_job.py --simulate SIDECAR.iso.json [--eyes LIST]   what the eyes see, simulated from a computed image

It speaks the worker protocol of docs/JOB_FORMAT.md (@progress, @result, @error lines on stdout). The engine script
(make_cube_hologram.py for a patch, make_window_hologram.py for the whole disc) runs unchanged in this process: the
worker hands it the calibration as a preset file and a one-entry calibration table, follows its stages through the
functions it calls, has it write its sidecar under a temporary name and, as the very last step, completes that sidecar
with the application's fields (app_job, calibration, size_bytes, image_sectors, previews, placement, parameters).

The request (UTF-8 JSON, written by the GUI):
    engine        "patch" (make_cube_hologram.py) or "window" (make_window_hologram.py)
    out, name     output folder and job name: <out>/<name>.iso and <out>/<name>.iso.json
    calibration   {"id", "media", "mids": [...], "recorders": [...], "twist_deg_per_mm",
                   "preset": a DiscImageStudio DVD preset (id, innerRadiusMm, outerRadiusMm, totalSectors, ...)}
    args          the engine script's own options (see its --help)
    passes        the most optimiser passes those options allow (for the progress bar)
    preview       true: stop before optimising
    app_job, placement, parameters   copied into the sidecar
    patches       several holograms on one disc (engine "patch" only): [{"label", "angle_deg" (clockwise from
                  12 o'clock), "args", "passes", "id" (returned as is)}, ...]; each is computed on its own in
                  <out>/<name>.holograms/NN and realholo.multi writes them into one image (the top-level args and
                  passes are then unused). parameters.hologram_priority: true lets earlier entries claim shared
                  recording frames; otherwise any overlap blocks the job.
"""
import argparse
from contextlib import ExitStack
import datetime
import glob
import json
import math
import os
import re
import runpy
import sys
import time
import traceback
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCRIPTS = {"patch": "make_cube_hologram.py", "window": "make_window_hologram.py"}
FORMAT, VERSION = "discimagerealholo-job", 1

# progress ranges (start, end) of the stages, per engine and target
STAGES = {
    "patch": {"setup": (0.0, 0.04), "engine": (0.04, 0.10), "optimise": (0.10, 0.84), "image": (0.84, 0.90),
              "steer": (0.90, 0.95), "hash": (0.95, 0.99)},
    "patch-scene": {"setup": (0.0, 0.02), "trace": (0.02, 0.30), "engine": (0.30, 0.36), "optimise": (0.36, 0.84),
                    "image": (0.84, 0.90), "steer": (0.90, 0.95), "hash": (0.95, 0.99)},
    "window": {"setup": (0.0, 0.02), "trace": (0.02, 0.22), "engine": (0.22, 0.34), "optimise": (0.34, 0.80),
               "image": (0.80, 0.86), "steer": (0.86, 0.91), "verify": (0.91, 0.95), "hash": (0.95, 0.99)},
}


def say(line):
    print(line, flush=True)


def progress(fraction, text):
    say(f"@progress {fraction:.4f} {text}")


def result(data):
    say("@result " + json.dumps(data))


def fail(message):
    say(f"@error {message}")
    return 1


class Ready(Exception):
    """Raised in preview mode where the optimisation would start."""


class Tracker:
    def __init__(self, stages, passes):
        self.stages = stages
        self.passes = max(int(passes or 1), 1)
        self.group_work = 0
        self.engine = None
        self.sidecar_part = None
        self.fitted = None
        self.span = (0.0, 1.0)                   # the share of the whole job the stages fill (one of several patches)
        self.prefix = ""
        self.on_patch = None                     # after geometry, before pairing points/wires with frames

    def configure_passes(self, args, passes):
        self.passes = max(int(passes or 1), 1)
        self.group_work = 0
        if "--amp-iters" in args:
            # SGD starts with a full Viterbi pass, then the amplitude passes, then per-group projections.
            self.passes = 1 + int(args[args.index("--amp-iters") + 1])
            options = dict(zip(args, args[1:]))
            iterations = int(options.get("--complex-iters", 0)) + int(options.get("--intensity-iters", 6))
            self.group_work = iterations + 1 if iterations else 0

    def group_progress(self, done, total):
        self.done = None  # the field evaluations in this phase are not more amplitude passes
        fraction = (self.passes + self.group_work * done / max(1, total)) / (self.passes + self.group_work)
        self.at("optimise", f"Optimising binary SGD: {done} of {total} frame groups", fraction)

    def at(self, stage, text, part=0.0):
        a, b = self.stages.get(stage, (0.0, 0.0))
        lo, hi = self.span
        progress(lo + (hi - lo) * (a + (b - a) * min(max(part, 0.0), 1.0)), self.prefix + text)


def hook(owner, name, before=None, after=None):
    """Wrap owner.name (a module function or a class method): before(args) runs first, after(args, value) last."""
    original = getattr(owner, name)

    def wrapper(*args, **kw):
        if before:
            before(args)
        value = original(*args, **kw)
        if after:
            after(args, value)
        return value
    wrapper.__wrapped__ = original
    wrapper.__name__ = getattr(original, "__name__", name)
    wrapper.__doc__ = getattr(original, "__doc__", None)
    setattr(owner, name, wrapper)


def write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    os.replace(tmp, path)


def remove(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def install_hooks(engine, scene, preview, t, mixture=None, usable=None):
    from realholo import iso, stopping

    def stage(name, text, part=0.0):
        return lambda args: t.at(name, text, part)

    def remember(args, _):
        t.engine = args[0]

    init, update = stopping.EarlyStop.__init__, stopping.EarlyStop.update
    t.done, t.seconds, t.started, t.shown = None, [], time.monotonic(), -1

    def pass_text():
        if not t.seconds:
            return ""
        typical = t.seconds[1:] or t.seconds
        return f", about {sum(typical) / len(typical):.0f} s per pass"

    def stop_init(self, *a, **k):
        init(self, *a, **k)
        self._passes = 0
        if preview and engine == "patch":
            raise Ready()
        if engine == "patch" and t.engine.clipped_frames and not t.engine.n_pairs:
            raise ValueError(t.prefix + "Priority left no visible part of the target. Move or resize the holograms.")
        if mixture and not hasattr(t, "picture"):
            from mixed_picture import MixedPicture
            t.picture = MixedPicture(mixture, t.engine, usable)
        t.done, t.seconds, t.started, t.shown = 0, [], time.monotonic(), -1
        t.at("optimise", f"Optimising: pass 1 of at most {t.passes} (GPU setup / first kernel compilation may take "
                         "longer)")

    def stop_update(self, value):
        stop = update(self, value)
        self._passes = getattr(self, "_passes", 0) + 1
        now = time.monotonic()
        t.seconds.append(now - t.started)
        t.started, t.done, t.shown = now, self._passes, -1
        best = "" if self.best == math.inf else f"; best figure of merit {self.best:.4g}"
        t.at("optimise", f"Optimising: {self._passes} of at most {t.passes} passes done{pass_text()}{best}",
             self._passes / (t.passes + t.group_work))
        return stop
    stopping.EarlyStop.__init__ = stop_init
    stopping.EarlyStop.update = stop_update

    def frame_progress(done, total):
        if t.done is None or getattr(t, "scaling", False):
            return
        part = min(done / max(int(total), 1), 1.0)
        tenth = int(part * 10)
        if tenth != t.shown:
            t.shown = tenth
            t.at("optimise", f"Optimising: pass {t.done + 1} of at most {t.passes}, {int(part * 100)}% of the "
                             f"frames{pass_text()}", (t.done + part) / (t.passes + t.group_work))

    def within_pass(args):
        # _field runs before the chunk: only earlier chunks are complete.
        eng, a = args[0], args[1]
        frame_progress(a, eng.F)

    def scaling(on):
        return lambda *args: setattr(t, "scaling", on)

    hook(iso, "file_sha256", stage("hash", "Checking the image (SHA-256)"))

    def feed(owner, name, report):
        """Hand owner.name a progress(done, total) callback unless its caller passes one."""
        original = getattr(owner, name)

        def wrapper(*args, **kw):
            kw.setdefault("progress", report)
            return original(*args, **kw)
        wrapper.__wrapped__ = original
        wrapper.__name__ = getattr(original, "__name__", name)
        setattr(owner, name, wrapper)

    feed(iso, "file_sha256", lambda done, n: t.at("hash", f"Checking the image (SHA-256): {done / 1e9:.2f} / "
                                                          f"{n / 1e9:.2f} GB", done / max(n, 1)))

    def redirect(module):
        original = module.write_sidecar

        def write_sidecar(path, *a, **k):
            t.sidecar_part = path + ".part"
            return original(t.sidecar_part, *a, **k)
        module.write_sidecar = write_sidecar

    if scene:
        from realholo import scene as sc
        name = "trace_window" if engine == "window" else "trace_scene"
        hook(sc, name, stage("trace", "Path tracing the scene from the eye positions"))
        feed(sc, "evaluate", lambda k, n: t.at("trace", f"Path tracing the scene: eye position {k} of {n}",
                                               0.15 + 0.85 * k / max(n, 1)))
        if engine == "patch":
            import numpy as np

            def scene_side(args, value):
                ext = np.ptp(np.asarray(args[2]), axis=0)
                t.scene_side = float(max(ext[0], ext[1]))

            def scene_size(args, value):
                scale = (value[2].get("map") or {}).get("mm_per_scene_unit")
                if scale and getattr(t, "scene_side", None):
                    depth = value[0]["d"]
                    t.fitted = {"size_mm": round(float(scale) * t.scene_side, 3),
                                "radius_mm": round(float(value[1].center_mm[1]), 3)}
                    if len(depth):
                        t.fitted["depth_mm"] = [float(depth.min()), float(depth.max())]
            hook(sc, "fit_scene", after=scene_side)
            hook(sc, "trace_scene", after=scene_size)
    if engine == "patch":
        from realholo import engine as eng_mod, fit, sgd, wire
        feed(sgd, "optimize", t.group_progress)

        def fitted(args, value):
            t.fitted = {"size_mm": round(float(value[0]), 3), "radius_mm": round(float(value[1]), 3)}

        def restrict_patch(args, _):
            if t.on_patch is not None:
                t.engine = args[0]
                t.on_patch(t.engine)

        hook(eng_mod.Patch, "__init__", after=restrict_patch)
        hook(fit, "fit_cubes", after=fitted)
        hook(fit, "fit_lineset", after=fitted)
        for cls in (wire.WireEngine, eng_mod.Engine, eng_mod.SceneEngine):
            hook(cls, "__init__", stage("engine", "Laying out the hologram's frames and points"), remember)
        wire_run = wire.WireEngine.run

        def run_wire(self, *args, **kwargs):
            kwargs.setdefault("progress", frame_progress)
            return wire_run(self, *args, **kwargs)
        wire.WireEngine.run = run_wire
        hook(eng_mod.Engine, "_field", within_pass)
        hook(eng_mod.Engine, "estimate_s_full", scaling(True), scaling(False))
        if mixture and not preview:
            original_write = iso.write_iso

            def mixed_write(path, eng, data, **kw):
                from mixed_picture import ensure_free_space
                total = t.picture.output_sectors(eng, iso.sectors_needed(eng))
                ensure_free_space(path, total * 2048)
                def report(done, count):
                    t.at("image", f"Writing photos and patch ({t.picture.renderer}): {done:,} / {count:,} sectors",
                         done/count)
                with t.picture.writer_context():
                    written = original_write(path, eng, data, picture=t.picture, progress=report, **kw)
                if not t.picture.painted:
                    raise ValueError("No Classic pixels remain in the writable ring outside the hologram.")
                return written
            iso.write_iso = mixed_write
        hook(iso, "write_iso", stage("image", "Writing the mixed DVD image" if mixture else "Writing the disc image"))
        hook(iso, "steer_iso", stage("steer", "Steering the PO parity of the image"))
        if not mixture:
            feed(iso, "write_iso", lambda done, n: t.at("image", f"Writing the disc image: {done:,} / {n:,} sectors",
                                                        done / max(n, 1)))
        feed(iso, "steer_iso", lambda done, n: t.at("steer", f"Steering the PO parity: {done:,} / {n:,} ECC blocks",
                                                    done / max(n, 1)))
        redirect(iso)
    else:
        from realholo import disc, disc_iso

        def disc_engine(args):
            if preview:
                raise Ready()
            t.at("engine", "Laying out the frames of the whole disc")
        hook(disc.DiscEngine, "__init__", disc_engine, remember)
        hook(disc.DiscEngine, "prepare", stage("engine", "Pairing the points with the frames, block by block", 0.3))
        hook(disc_iso, "write_iso", stage("image", "Writing the disc image"))
        hook(disc_iso, "steer_iso", stage("steer", "Steering the PO parity of the image"))
        hook(disc_iso, "verify_iso", stage("verify", "Checking sample blocks against the exact recording chain"))
        redirect(disc_iso)


def run_script(script, argv):
    """Run an engine script as __main__; None when it ends normally, else the message for the user."""
    sys.argv = [script] + [str(x) for x in argv]
    say("engine: " + " ".join(sys.argv))
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as e:
        if e.code in (None, 0):
            return None
        return e.code if isinstance(e.code, str) else f"the engine stopped with code {e.code}"
    return None


def patch_preview(t, out):
    """Target views and set-up drawing of the patch engine built for the job, as make_cube_hologram.py draws them."""
    from realholo import fit
    from realholo.report import draw_layout
    from realholo.simulate import ideal, image_window, montage, to_png
    eng = t.engine
    win = image_window(eng)
    nx = 720
    ny = int(round(nx * (win[1][1] - win[1][0]) / (win[0][1] - win[0][0])))
    parts = []
    for ex, lab in ((-32.5, "left eye"), (0.0, "centre"), (32.5, "right eye")):
        p = os.path.join(out, f"_t{ex:+.0f}.png")
        to_png(ideal(eng, ex, win, nx, ny), p, gamma=0.6, label=f"target, {lab}")
        parts.append(p)
    views = os.path.join(out, "target_views.png")
    montage(parts, views, 3)
    for p in parts:
        os.remove(p)
    setup = os.path.join(out, "setup.png")
    draw_layout(eng, setup)
    d = eng.design
    lo, hi = eng.u_range()
    b_lo, b_hi = fit.band_limits(d.wavelength_nm, eng.preset.channel_bit_nm)
    return {"previews": {"target": views, "layout": setup}, "fitted": t.fitted,
            "box_canvas_mm": [round(float(v), 4) for v in eng.box],
            "design": d.to_json(), "u_range": [round(lo, 4), round(hi, 4)], "u_band": [round(b_lo, 4), round(b_hi, 4)],
            "in_band": bool(b_lo <= lo and hi <= b_hi),
            "ring_clearance_mm": [round(float(v), 3) for v in eng.ring_clearance]}


def window_preview(out):
    previews = {}
    for key, name in (("target", "target_views.png"), ("target", "map.png")):
        p = os.path.join(out, name)
        if os.path.isfile(p):
            previews[key] = p
    info = {"previews": previews}
    design = os.path.join(out, "design.json")
    if os.path.isfile(design):
        with open(design, encoding="utf-8") as fh:
            info["design"] = json.load(fh)
    return info


def compute(request_path, stop_file):
    with open(request_path, encoding="utf-8") as fh:
        req = json.load(fh)
    engine = req.get("engine")
    if engine not in SCRIPTS:
        return fail(f"unknown hologram engine {engine!r}")
    out, name = os.path.abspath(req["out"]), req["name"]
    preview = bool(req.get("preview"))
    args = [str(x) for x in req.get("args", [])]
    cal = req["calibration"]
    os.makedirs(out, exist_ok=True)
    iso_path = os.path.join(out, name + ".iso")
    if req.get("pictures") and (os.path.exists(iso_path) or os.path.exists(iso_path + ".json")):
        return fail("A job already exists here. Choose a different name for the mixed disc.")
    for p in (iso_path + ".json", iso_path + ".json.part", iso_path):
        remove(p)

    # the calibration, as the engine reads it: a preset file and a table that ties it to its discs and burners
    preset_path = os.path.join(out, name + ".calibration.json")
    write_json(preset_path, {"preset": cal["preset"], "media": cal["media"], "mids": cal.get("mids", [])})
    table = os.path.join(out, name + ".calibrations.json")
    write_json(table, {"format": "realholo calibration table (one entry, written by the application)",
                       "calibrations": [{"calibration": cal["preset"]["id"], "media": cal["media"],
                                         "mids": cal.get("mids", []), "recorders": cal.get("recorders", []),
                                         "preset": preset_path, "note": "from the application's calibration "
                                                                        f"{cal['id']}"}]})
    os.environ["REALHOLO_CALIBRATIONS"] = table
    sys.path.insert(0, ROOT)
    sys.path.insert(0, HERE)
    if req.get("patches") or req.get("pictures"):
        if engine != "patch":
            return fail("Several holograms on one disc need the patch engine.")
        with ExitStack() as stack:
            mix = None
            if req.get("pictures"):
                from mixed_disc import MixedDisc
                from realholo import calibrations
                mix = MixedDisc(req, calibrations.resolve(preset_path), stack, progress)
            return compute_multi(req, stop_file, cal, preset_path, preview, mix)

    target = args[args.index("--target") + 1] if "--target" in args else ""
    scene = engine == "window" or target.lower().endswith(".xml")
    t = Tracker(STAGES["patch-scene" if engine == "patch" and scene else engine], req.get("passes"))
    if engine == "patch":
        t.configure_passes(args, req.get("passes"))
    t.at("setup", "Preparing the design" + (" (loading the path tracer)" if scene else ""))
    mixture = (req.get("parameters") or {}).get("classic_mix")
    if mixture and (engine != "patch" or not scene or cal["media"] != "dvd-r" or cal.get("twist_deg_per_mm")):
        return fail("Mixed pictures require a DVD-R path-traced patch and a calibration without radial twist.")
    install_hooks(engine, scene, preview, t, mixture, cal["preset"].get("usableSectors"))

    argv = ["--out", out, "--name", name, "--preset", preset_path, "--media", cal["media"]]
    for mid in cal.get("mids", []):
        argv += ["--media-id", mid]
    if engine == "window" and cal.get("twist_deg_per_mm"):
        argv += ["--twist", cal["twist_deg_per_mm"]]
    if stop_file and not preview:
        argv += ["--stop-file", stop_file]
    argv += args
    t0 = time.time()
    try:
        message = run_script(os.path.join(HERE, SCRIPTS[engine]), argv)
    except Ready:
        info = patch_preview(t, out) if engine == "patch" else window_preview(out)
        if engine == "patch" and scene:
            from mixed_picture import reserved_box
            info["reserved_box_mm"] = reserved_box(t.engine)
        info.update({"preview": True, "seconds": round(time.time() - t0, 1)})
        progress(1.0, "Preview ready")
        result(info)
        return 0
    if message:
        return fail(message)
    if preview:
        return fail("the engine finished without reaching the optimisation (nothing to preview)")

    part = t.sidecar_part
    if not part or not os.path.isfile(part) or not os.path.isfile(iso_path):
        return fail("the engine finished without writing an image (was --no-iso given?)")
    with open(part, encoding="utf-8") as fh:
        meta = json.load(fh)
    if mixture:
        meta["reserved_box_mm"] = t.picture.box
        meta["background"] = "Classic monochrome pictures outside the reserved patch; dark filler elsewhere."
    previews = {}
    for key, file in (("layout", "setup.png"), ("target", "target_views.png"), ("target", "map.png")):
        if os.path.isfile(os.path.join(out, file)) and key not in previews:
            previews[key] = file
    if mixture:
        from mixed_preview import render

        rel = os.path.join(name + ".previews", "preview.png")
        try:
            os.makedirs(os.path.join(out, name + ".previews"), exist_ok=True)
            geometry = meta["geometry"]
            render(os.path.join(out, "setup.png"), os.path.join(out, rel), t.picture.raster,
                   geometry["inner_mm"], geometry["outer_mm"], t.picture.box)
        except (OSError, ValueError) as exc:
            say(f"WARNING: The combined preview could not be saved: {exc}")
        else:
            previews["preview"] = rel
    box = getattr(t.engine, "box", None) if engine == "patch" else None
    return finish(req, cal, iso_path, meta, previews, part, t0,
                  {"fitted": t.fitted, "box_canvas_mm": [round(float(v), 4) for v in box] if box is not None else None,
                   "design": meta.get("design"), "reserved_box_mm": meta.get("reserved_box_mm")})


def finish(req, cal, iso_path, meta, previews, part, t0, details):
    """Complete the sidecar with the application's fields, write it (the job is then finished) and report."""
    out, name = os.path.dirname(iso_path), req["name"]
    size = os.path.getsize(iso_path)
    ids = meta.get("media_ids") or cal.get("mids") or []
    app_job = {"format": FORMAT, "version": VERSION, "mode": "hologram", "effect": req.get("engine"),
               "engine": "realholo", "engine_version": "realholo (DiscImageRealHoloDMD)",
               "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "name": name}
    app_job.update({k: v for k, v in (req.get("app_job") or {}).items() if k not in ("format", "version")})
    meta.update({"app_job": app_job, "calibration": cal["id"], "media": cal["media"],
                 "media_ids": [ids] if isinstance(ids, str) else list(ids), "size_bytes": size,
                 "image_sectors": size // 2048, "previews": previews, "placement": req.get("placement") or {},
                 "parameters": req.get("parameters") or {}})
    if (meta.get("geometry") or {}).get("total_sectors") and size // 2048 > meta["geometry"]["total_sectors"]:
        return fail("the image is larger than the disc of the calibration")
    sidecar = iso_path + ".json"
    write_json(sidecar, meta)
    remove(part)
    progress(1.0, "Done")
    histories = [meta.get("gs_history") or []] + [e.get("gs_history") or [] for e in meta.get("patches") or []]
    early = next((h.get("early_stop") for hist in histories for h in reversed(hist)
                  if isinstance(h, dict) and h.get("early_stop")), None)
    result({"iso": iso_path, "sidecar": sidecar, "previews": {k: os.path.join(out, v) for k, v in previews.items()},
            **details, "trial": bool(meta.get("trial_sha256") and not meta.get("sha256")), "early_stop": early,
            "seconds": round(time.time() - t0, 1)})
    return 0


def release(t):
    """Let go of the engine of a finished patch and of the graphics card's memory it held."""
    import gc
    t.engine = None
    gc.collect()
    try:
        import cupy
        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:                                             # noqa: BLE001 - nothing to free without CuPy
        pass


def compute_multi(req, stop_file, cal, preset_path, preview, mix=None):
    """Several holograms on one disc (realholo.multi): every patch computed on its own at its angle
    (make_cube_hologram.py --no-iso --angle, in <out>/<name>.holograms/NN), then one image of all of them."""
    import numpy as np
    from realholo import calibrations, multi
    from realholo.config import clock

    out, name = os.path.abspath(req["out"]), req["name"]
    patches = req.get("patches", [])
    n = len(patches)
    priority = (req.get("parameters") or {}).get("hologram_priority") is True
    if (req.get("parameters") or {}).get("classic_mix"):
        return fail("Classic photos cannot be mixed with several holograms on one disc yet.")
    scenes = [str(dict(zip(a, a[1:])).get("--target", "")).lower().endswith(".xml")
              for a in ([str(x) for x in p.get("args", [])] for p in patches)]
    t = Tracker(STAGES["patch"], 1)
    if patches:
        install_hooks("patch", any(scenes), preview, t)
    preset = calibrations.resolve(preset_path)
    root = os.path.join(out, name + ".holograms")
    if os.path.isdir(root):
        import shutil
        shutil.rmtree(root)
    taken = np.zeros(preset.total_sectors * multi.FRAMES_PER_SECTOR, dtype=np.uint8)
    overlaps, parts, infos = [], [], []
    span = 1.0 if preview else STAGES["patch"]["optimise"][1]
    patch_start = 0.35 if mix and mix.dds and preview else 0
    patch_end = span * 0.65 if mix and mix.dds and not preview else span
    t0 = time.time()
    for i, p in enumerate(patches):
        label = str(p.get("label") or f"Hologram {i + 1}")
        angle = float(p.get("angle_deg", 0.0)) % 360.0
        where = clock(angle)
        folder = os.path.join(root, f"{i + 1:02d}")
        os.makedirs(folder, exist_ok=True)
        stages = STAGES["patch-scene" if scenes[i] else "patch"]
        t.stages = {k: (a / span, b / span) for k, (a, b) in stages.items() if b <= span + 1e-9}
        length = (patch_end - patch_start) / n
        t.span = (patch_start + length * i, patch_start + length * (i + 1))
        t.prefix = f"Hologram {i + 1} of {n} ({label}, {where}): "
        t.configure_passes(p.get("args", []), p.get("passes"))
        t.engine, t.fitted, t.done = None, None, None

        def claim(eng, i=i, label=label, where=where):
            if mix:
                mix.layer.check(eng.f, f"{label} ({where})")
            keep, shared = multi.claim_frames(taken, eng.f, i + 1)
            infos[i].update(frame_count=eng.F, shared=shared)
            if not shared:
                return
            text = "; ".join(f"{label} ({where}) and {infos[j - 1]['label']} ({infos[j - 1]['clock']}) share "
                             f"{count:,} sync frames" for j, count in shared.items())
            overlaps.append(text)
            if not priority:
                if not preview:
                    raise ValueError(f"Holograms overlap on the disc: {text}. Resize them or enable priority.")
            elif not keep.any():
                infos[i]["covered"] = True
                if not preview:
                    raise ValueError(t.prefix + "Completely covered by earlier holograms. Move or resize it.")
            else:
                eng.retain_frames(keep)
                say(t.prefix + f"Priority: {eng.clipped_frames:,} frames reserved by earlier holograms.")

        t.on_patch = claim
        infos.append({"id": p.get("id"), "label": label, "angle_deg": angle, "clock": where,
                      "folder": os.path.relpath(folder, out).replace(os.sep, "/")})
        t.at("setup", "Preparing the design" + (" (loading the path tracer)" if scenes[i] else ""))
        argv = ["--out", folder, "--name", f"{name}_{i + 1:02d}", "--preset", preset_path, "--media", cal["media"]]
        for mid in cal.get("mids", []):
            argv += ["--media-id", mid]
        if stop_file and not preview:
            argv += ["--stop-file", stop_file]
        argv += [str(x) for x in p.get("args", [])] + ["--angle", angle, "--no-iso"]
        # Only a potentially clipped target needs a pairing check for visibility during layout.
        if preview and (not priority or i == 0):
            argv.append("--layout-only")
        try:
            message = run_script(os.path.join(HERE, SCRIPTS["patch"]), argv)
        except Ready:
            message = None
        if message:
            return fail(f"Hologram {i + 1} ({label}, {where}): {message}")
        if preview:
            info = patch_preview(t, folder)
            info.update(infos[i])
            if t.engine.clipped_frames and not t.engine.n_pairs:
                info["covered"] = True
            infos[i] = info
            release(t)
            continue
        infos[i].update({"fitted": t.fitted, "design": t.engine.design.to_json(),
                         "box_canvas_mm": [round(float(v), 4) for v in t.engine.box]})
        release(t)
        parts.append(multi.load_part(folder, label))

    if mix and not preview:
        mix.prepare(patch_end if n else 0, span)
    return assemble_disc(req, preset, infos, parts, overlaps, t0, mix)


def assemble_disc(req, preset, infos, parts, overlaps, t0, mix=None):
    """Render one layout and publish one image using the prepared picture layer and disjoint patches."""
    import numpy as np
    from realholo import multi
    from realholo.config import Design
    from realholo.report import draw_disc
    from realholo.simulate import montage

    cal, name, out = req["calibration"], req["name"], os.path.abspath(req["out"])
    root = os.path.join(out, name + ".holograms")
    iso_path = os.path.join(out, name + ".iso")
    # one drawing of the disc with every hologram, and the patches' target views one under the other
    drawn = []
    for info in infos:
        folder = os.path.join(out, info["folder"])
        with open(os.path.join(folder, "design.json"), encoding="utf-8") as fh:
            d = Design.from_json(json.load(fh))
        drawn.append((d, dict(np.load(os.path.join(folder, "cloud.npz"))), info["label"]))
    os.makedirs(root, exist_ok=True)
    layout = os.path.join(name + ".holograms", "layout.png")
    draw_disc(os.path.join(out, layout), preset, drawn)
    targets = [os.path.join(out, x["folder"], "target_views.png") for x in infos]
    target = os.path.join(name + ".holograms", "target_views.png")
    previews = {"layout": layout}
    if targets:
        montage([p for p in targets if os.path.isfile(p)], os.path.join(out, target), 1)
        previews["target"] = target
    if mix:
        mix.draw(os.path.join(out, layout), previews)
        req.setdefault("app_job", {}).update(mode="mixed", effect="mixed", engine="realholo + pictures")
        req.setdefault("placement", {})["pictures"] = [item["placement"] for item in mix.items]
        req.setdefault("parameters", {})["pictures"] = [
            dict(item["parameters"], mode=item["mode"], effect=item["effect"], images=len(item["inputs"]))
            for item in mix.items]
    if req.get("preview"):
        progress(1.0, "Preview ready")
        result({"preview": True, "patches": infos, "overlaps": overlaps,
                "previews": {k: os.path.join(out, v) for k, v in previews.items()},
                "seconds": round(time.time() - t0, 1)})
        return 0
    part = iso_path + ".json.part"
    mids = (parts and parts[0].meta.get("media_ids")) or cal.get("mids") or []
    t = Tracker(STAGES["patch"], 1)
    meta = multi.compose(iso_path, parts, preset, extra={"media": cal["media"], "media_ids": mids}, sidecar=part,
                         say=say, stage=t.at, pictures=mix.layer if mix else None)
    return finish(req, cal, iso_path, meta, previews, part, t0,
                  {"fitted": None, "box_canvas_mm": None, "design": None, "reserved_box_mm": None, "patches": infos,
                   "overlaps": overlaps})


def stack_labelled(paths, labels, out):
    """Pictures one under the other, each under a line of text."""
    from PIL import Image, ImageDraw
    ims = [Image.open(p).convert("RGB") for p in paths]
    bar = 24
    m = Image.new("RGB", (max(i.width for i in ims), sum(i.height + bar for i in ims)), (40, 40, 40))
    dr, y = ImageDraw.Draw(m), 0
    for im, text in zip(ims, labels):
        dr.text((8, y + 6), text, fill=(255, 220, 120))
        m.paste(im, (0, y + bar))
        y += bar + im.height
    m.save(out)


class SimProgress:
    """The simulation's progress, for the bar: patch holograms through realholo.simulate.render (simulate_eye.py's
    stills, head movement and LED), whole-disc windows from tile progress across all eyes."""
    ALL_EYES = re.compile(r"^\s*all eyes: (\d+) %")
    EYE = re.compile(r"^\s*eye ([+-]?\d+(?:\.\d+)?) mm: (\d+) %")
    EYE_DONE = re.compile(r"^\s*eye ([+-]?\d+(?:\.\d+)?) mm: \d+ tiles")
    EYES = re.compile(r"^image .* eyes \[(.*)\]")

    def __init__(self, eyes, led, white=False):
        n = len(eyes.split(",")) if eyes else 3
        # cost of simulate_eye.py's render calls: stills (every turn), 7 head positions, the LED (one turn in 4)
        # and the white LED (one turn in 4, about 25 wavelengths)
        self.plan = [float(n), 7 / 4] + ([8 / 4] if led else []) + ([25 / 4] if white else [])
        self.names = ("still views", "head movement") + (("LED",) if led else ()) + (("white LED",) if white else ())
        self.begin(0.0, 1.0, "")

    def begin(self, base, span, text):
        self.base, self.span, self.text = base, span, text
        self.call, self.shown, self.eyes, self.seen = 0, -1.0, 1, []

    def report(self, part, detail):
        f = self.base + self.span * min(max(part, 0.0), 1.0)
        if f >= self.shown + 0.002:
            self.shown = f
            progress(f, f"{self.text}Simulating what the eyes see: {detail}")

    def wrap(self, render):
        def tracked(engine, levels, eye_dx=(0.0,), *args, **kw):
            k = min(self.call, len(self.plan) - 1)
            self.call += 1
            before, total = sum(self.plan[:k]), sum(self.plan)
            what = self.names[min(k, len(self.names) - 1)]

            def step(done, n):
                self.report((before + self.plan[k] * done / max(n, 1)) / total, f"{what}, {done} of {n}")

            def chunk_step(fraction):
                self.report((before + self.plan[k] * fraction) / total, f"{what}, {fraction:.0%}")

            kw.setdefault("progress", step)
            kw.setdefault("chunk_progress", chunk_step)
            return render(engine, levels, eye_dx, *args, **kw)
        tracked.__wrapped__ = render
        return tracked

    def line(self, text):
        m = self.ALL_EYES.match(text)
        if m:
            self.report(int(m[1]) / 100, f"all eyes, {m[1]}%")
            return
        m = self.EYES.match(text)
        if m:
            self.eyes = max(1, len([v for v in m.group(1).split(",") if v.strip()]))
            return
        m = self.EYE.match(text) or self.EYE_DONE.match(text)
        if not m:
            return
        eye = m.group(1)
        if eye not in self.seen:
            self.seen.append(eye)
        i = self.seen.index(eye)
        part = 1.0 if m.re is self.EYE_DONE else int(m.group(2)) / 100
        self.report((i + part) / self.eyes, f"eye {i + 1} of {self.eyes}, {int(part * 100)}%")


class LineWatch:
    """sys.stdout that also hands every complete line to watch(line), except the job's own @ lines."""
    def __init__(self, stream, watch):
        self.stream, self.watch, self.rest = stream, watch, ""

    def write(self, s):
        n = self.stream.write(s)
        *lines, self.rest = (self.rest + s).split("\n")
        for line in lines:
            if not line.startswith("@"):
                self.watch(line)
        return n

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def simulate(sidecar, eyes, led=False, white=False):
    with open(sidecar, encoding="utf-8") as fh:
        meta = json.load(fh)
    iso_path = sidecar[:-5] if sidecar.lower().endswith(".iso.json") else sidecar
    if not os.path.isfile(iso_path):
        return fail(f"{iso_path} is missing")
    window = meta.get("target_kind") in ("window", "radial")
    script = os.path.join(HERE, "simulate_window.py" if window else "simulate_eye.py")
    sys.path.insert(0, ROOT)
    sys.path.insert(0, HERE)
    base = os.path.dirname(os.path.abspath(iso_path))
    order = ("sim_stereo.png", "sim_views.png", "sim_whole.png")
    track = SimProgress(eyes, led and not window, white and not window)
    if window:
        sys.stdout = LineWatch(sys.stdout, track.line)
    else:
        from realholo import simulate as sim_mod
        sim_mod.render = track.wrap(sim_mod.render)

    def run(folder, extra, text):
        before = {p: os.path.getmtime(p) for p in glob.glob(os.path.join(folder, "sim_*.png"))}
        argv = (["--iso", iso_path] + extra + (["--eyes", eyes] if eyes else [])
                + (["--led"] if led and not window else []) + (["--white"] if white and not window else []))
        message = run_script(script, argv)
        if message:
            raise ValueError(text + message)
        images = sorted(p for p in glob.glob(os.path.join(folder, "sim_*.png"))
                        if p not in before or os.path.getmtime(p) > before[p])
        images.sort(key=lambda p: (os.path.basename(p) not in order, order.index(os.path.basename(p))
                                   if os.path.basename(p) in order else 0, p))
        return images

    images = []
    entries = meta.get("patches") or []
    if entries:
        # one simulation per hologram, each as seen with that hologram turned to 12 o'clock
        firsts, labels = [], []
        for i, e in enumerate(entries):
            text = f"Hologram {i + 1} of {len(entries)} ({e.get('label')}, {e.get('clock')}): "
            progress(i / len(entries), text + "simulating what the eyes see (this can take several minutes)")
            track.begin(i / len(entries), 1 / len(entries), text)
            folder = os.path.join(base, e["folder"])
            made = run(folder, ["--meta", os.path.join(folder, "patch.json")], text)
            images += made
            if made:
                firsts.append(made[0])
                labels.append(f"{i + 1}. {e.get('label')} at {e.get('clock')} (turn the disc to bring it to "
                              "12 o'clock to see it)")
        if firsts:
            stem = os.path.splitext(os.path.basename(iso_path))[0]
            combined = os.path.join(base, stem + ".holograms", "sim_holograms.png")
            stack_labelled(firsts, labels, combined)
            images.insert(0, combined)
    else:
        progress(0.0, "Simulating what the eyes see (this can take several minutes)")
        images = run(base, [], "")
    progress(1.0, "Simulation done")
    result({"images": images})
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--request", help="the job request (JSON) written by the application")
    what.add_argument("--simulate", metavar="SIDECAR", help="simulate the eyes' views of a computed image")
    ap.add_argument("--stop-file", default=None, help="finish after the current pass when this file appears")
    ap.add_argument("--eyes", default=None, help="with --simulate: eye positions, mm sideways (e.g. -32.5,0,32.5)")
    ap.add_argument("--led", action="store_true", help="with --simulate (patch holograms): also a red LED, 20 nm wide")
    ap.add_argument("--white", action="store_true", help="with --simulate (patch holograms): also a white LED")
    a = ap.parse_args()
    try:
        return compute(a.request, a.stop_file) if a.request else simulate(a.simulate, a.eyes, a.led, a.white)
    except Exception as e:                                        # noqa: BLE001 - reported to the user, with the trace
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        text = str(e) or type(e).__name__
        if "out of memory" in text.lower():
            text += " (the graphics card ran out of memory: close other programs, or lower the scene's samples)"
        return fail(f"{type(e).__name__}: {text}")


if __name__ == "__main__":
    sys.exit(main())
