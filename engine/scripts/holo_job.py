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
"""
import argparse
import datetime
import glob
import json
import math
import os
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
        self.engine = None
        self.sidecar_part = None
        self.fitted = None

    def at(self, stage, text, part=0.0):
        a, b = self.stages.get(stage, (0.0, 0.0))
        progress(a + (b - a) * min(max(part, 0.0), 1.0), text)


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

    passes = t.passes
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
        if mixture and not hasattr(t, "picture"):
            from mixed_picture import MixedPicture
            t.picture = MixedPicture(mixture, t.engine, usable)
        t.done, t.seconds, t.started, t.shown = 0, [], time.monotonic(), -1
        t.at("optimise", f"Optimising: pass 1 of at most {passes} (GPU setup / first kernel compilation may take longer)")

    def stop_update(self, value):
        stop = update(self, value)
        self._passes = getattr(self, "_passes", 0) + 1
        now = time.monotonic()
        t.seconds.append(now - t.started)
        t.started, t.done, t.shown = now, self._passes, -1
        best = "" if self.best == math.inf else f"; best figure of merit {self.best:.4g}"
        t.at("optimise", f"Optimising: {self._passes} of at most {passes} passes done{pass_text()}{best}",
             self._passes / passes)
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
            t.at("optimise", f"Optimising: pass {t.done + 1} of at most {passes}, {int(part * 100)}% of the "
                             f"frames{pass_text()}", (t.done + part) / passes)

    def within_pass(args):
        # _field runs before the chunk: only earlier chunks are complete.
        eng, a = args[0], args[1]
        frame_progress(a, eng.F)

    def scaling(on):
        return lambda *args: setattr(t, "scaling", on)

    hook(iso, "file_sha256", stage("hash", "Checking the image (SHA-256)"))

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
        if engine == "patch":
            import numpy as np

            def scene_side(args, value):
                ext = np.ptp(np.asarray(args[2]), axis=0)
                t.scene_side = float(max(ext[0], ext[1]))

            def scene_size(args, value):
                scale = (value[2].get("map") or {}).get("mm_per_scene_unit")
                if scale and getattr(t, "scene_side", None):
                    t.fitted = {"size_mm": round(float(scale) * t.scene_side, 3),
                                "radius_mm": round(float(value[1].center_mm[1]), 3)}
            hook(sc, "fit_scene", after=scene_side)
            hook(sc, "trace_scene", after=scene_size)
    if engine == "patch":
        from realholo import engine as eng_mod, fit, wire

        def fitted(args, value):
            t.fitted = {"size_mm": round(float(value[0]), 3), "radius_mm": round(float(value[1]), 3)}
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
                    t.at("image", f"Writing photos and patch: {done:,} / {count:,} sectors", done/count)
                written = original_write(path, eng, data, picture=t.picture, progress=report, **kw)
                if not t.picture.painted:
                    raise ValueError("No Classic pixels remain in the writable ring outside the hologram.")
                return written
            iso.write_iso = mixed_write
        hook(iso, "write_iso", stage("image", "Writing the mixed DVD image" if mixture else "Writing the disc image"))
        hook(iso, "steer_iso", stage("steer", "Steering the PO parity of the image"))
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

    target = args[args.index("--target") + 1] if "--target" in args else ""
    scene = engine == "window" or target.lower().endswith(".xml")
    t = Tracker(STAGES["patch-scene" if engine == "patch" and scene else engine], req.get("passes"))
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
    size = os.path.getsize(iso_path)
    if mixture:
        meta["reserved_box_mm"] = t.picture.box
        meta["background"] = "Classic monochrome pictures outside the reserved patch; dark filler elsewhere."
    ids = meta.get("media_ids") or cal.get("mids") or []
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
    app_job = {"format": FORMAT, "version": VERSION, "mode": "hologram", "effect": engine, "engine": "realholo",
               "engine_version": "realholo (DiscImageRealHoloDMD)",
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
    box = getattr(t.engine, "box", None) if engine == "patch" else None
    result({"iso": iso_path, "sidecar": sidecar, "previews": {k: os.path.join(out, v) for k, v in previews.items()},
            "fitted": t.fitted, "box_canvas_mm": [round(float(v), 4) for v in box] if box is not None else None,
            "design": meta.get("design"), "reserved_box_mm": meta.get("reserved_box_mm"),
            "trial": bool(meta.get("trial_sha256") and not meta.get("sha256")),
            "early_stop": next((h.get("early_stop") for h in reversed(meta.get("gs_history") or [])
                                if isinstance(h, dict) and h.get("early_stop")), None),
            "seconds": round(time.time() - t0, 1)})
    return 0


def simulate(sidecar, eyes, led=False):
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
    before = {p: os.path.getmtime(p) for p in glob.glob(os.path.join(base, "sim_*.png"))}
    progress(-1, "Simulating what the eyes see (this can take several minutes)")
    argv = ["--iso", iso_path] + (["--eyes", eyes] if eyes else []) + (["--led"] if led and not window else [])
    message = run_script(script, argv)
    if message:
        return fail(message)
    images = sorted(p for p in glob.glob(os.path.join(base, "sim_*.png"))
                    if p not in before or os.path.getmtime(p) > before[p])
    order = ("sim_stereo.png", "sim_views.png", "sim_whole.png")
    images.sort(key=lambda p: (os.path.basename(p) not in order, order.index(os.path.basename(p))
                               if os.path.basename(p) in order else 0, p))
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
    a = ap.parse_args()
    try:
        return compute(a.request, a.stop_file) if a.request else simulate(a.simulate, a.eyes, a.led)
    except Exception as e:                                        # noqa: BLE001 - reported to the user, with the trace
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        text = str(e) or type(e).__name__
        if "out of memory" in text.lower():
            text += " (the graphics card ran out of memory: close other programs, or lower the scene's samples)"
        return fail(f"{type(e).__name__}: {text}")


if __name__ == "__main__":
    sys.exit(main())
