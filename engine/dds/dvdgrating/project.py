"""Project files: one disc as a list of objects, each a preset applied to some images.

A project is a JSON file (*.ddstudio.json; *.holo.json is also read); paths in it are relative to the file. Version 1:

    {"version": 1,
     "calibration": "auto",
     "objects": [
       {"slot": 12, "preset": "animation", "frames": ["head/0.png", ...], "converge": {"mm_per_frame": 0.3}},
       {"slot": 6,  "preset": "color",     "frames": ["c/0.png", ...], "mask_edges": true},
       {"slot": 9,  "preset": "flip",      "a": "closed.png", "b": "open.png",
        "tint": {"view": 2, "mask": "iris.png", "color": "from_image"}},
       {"slot": 3,  "preset": "stereo",    "left": "L.png", "right": "R.png"}]}

"calibration": "auto" (the newest calibration in DiscImageStudio's user presets), the path of a *.discproj, a
preset id, or the numbers themselves: {"inner_mm": ..., "outer_mm": ..., "total_sectors": ..., "pitch_linear":
..., "pitch_quadratic": ..., "pitch_cubic": ..., "source": "where they are from"}.

Every object: "slot" (12, 3, 6 or 9 o'clock) or "center_mm": [x, y] (anywhere; experimental), "preset" and its
images (see presets.py), and optionally "name", "size_mm" (any size: what lies outside the recordable ring is not
written), "rotation" (90, 180 or 270: the picture turned counter-clockwise on the disc, designed for the place
it has once the disc is turned until it is upright) or "arrow_deg" (any angle: the direction from the picture to
the viewer, counter-clockwise from 3 o'clock, the picture's bottom edge facing it; 270 is upright; with it
"size_mm" is the picture's own width and height; see presets.Place), "cell_mm", "crop" [left, top, right, bottom as fractions
of the image], "converge" (mm per frame, or {"shift_mm": [...]}), "mask_edges", "sampling" ("cells" or
"source", see frames.py), "brightness", "tint" (without "mask": the coloured part of that view's own picture,
frames.local_colour; the importer adds it with "auto": true), "design" {"u_cyclopean": ...}. Instead of a preset an object
may list its "views": [{"image": ..., "u": ..., "nm": ...}, ...] or with an explicit "carrier" ("0x92", "12.02T").

Experimental: "periods" gives an animation or colour object its own
carrier periods at its centre, a list or {"from": 20.4, "to": 7.5, "spacing": "geometric" | "equal_u"}; periods
outside 8T .. 17.24T also need "untested_periods": true; a colour object with "periods" may say at which
wavelength an eye sees a trio's green carrier ("green_nm", default 535). "drawn_for": 6 on an object at slot 3 designs and draws
it for 6 o'clock and lays it on its side at 3: turn the disc a quarter turn and it is an upright 6 o'clock picture.
"stagger": 5 (0 to 31; absent or 0: off) moves the threshold number of a view's turns on by that much per
view, so that the views an eye sees together are not lit and dark on the same turns (multiview.Picture.stagger).
"grid_variants": true takes an animation's period
variants from the string grid shared by all carriers, so that many frames need no long synthesis first.
An animation of more than 8 frames (up to presets.MAX_FRAMES) without "periods" does both by itself: the span of
the 8-frame one in equal steps of u, variants from the shared grid, and a stagger unless the object gives one.
"c_write": true (a stereo pair or a grey animation turned left and right, up to 64 frames) writes the picture the
stripe-free way (stripe-free writing) after the image is made (dvdgrating.holo, needs an NVIDIA card): every stretch of track carries all views, so
there are no horizontal lines.

The same project file, the same images and the same calibration give the same ISO, byte for byte.

    load / save / validate / build / preview / export / check
"""
import copy
import glob
import hashlib
import json
import os
import re
import time

import numpy as np

from . import frames, presets, strings
from .export import calibration_is_stale, describe_calibration, export_layout, file_sha256
from .geometry import DiscPreset, Spiral, resolve_preset
from .multiview import DiscLayout, with_partners
from .presets import Place, ProjectError

VERSION = 1
EXTENSION = ".ddstudio.json"                      # the program is Disc Diffraction Studio
OLD_EXTENSION = ".holo.json"                      # an older extension: still read
VIEWS_CACHE_DIR = "view_cache"                    # next to the project: 3D models' drawn views kept between exports
EXTENSIONS = (EXTENSION, OLD_EXTENSION)


def is_project_file(path):
    return str(path).lower().endswith(EXTENSIONS)


def stem(path):
    """A project file's name without its extension (either kind)."""
    name = os.path.basename(path)
    for ext in EXTENSIONS:
        if name.lower().endswith(ext):
            return name[:-len(ext)]
    return os.path.splitext(name)[0]
NOMINAL_RADII = (24.0, 58.0)                      # recordable area when no calibration is at hand
EDGE_MARGIN_MM = 0.5                              # kept free inside the outer radius
MIN_U_STEP = 0.00089                              # the closest neighbouring views tested (255 frames)
ON_DISC_FRAMES = (2, 8, 32, 64, 128, 255)         # tested frame counts of B&W animation
FACING_SNAP_DEG = 3.0                             # the arrow snaps to the best direction within this
FILLER_LINE_T = 32.0 / 3                          # the filler 0xA5 has a weak line at 10.67T
LEVELS = ("error", "experimental", "hint")
_IMAGE_KEYS = ("left", "right", "a", "b", "image", "depth")


class Project:
    """A loaded project: `data` is the JSON content, `base` the folder its paths are relative to."""

    def __init__(self, data=None, path=None):
        self.data = {"version": VERSION, "calibration": "auto", "objects": []} if data is None else data
        self.path = os.path.abspath(path) if path else None
        self.base = os.path.dirname(self.path) if self.path else os.getcwd()

    @property
    def objects(self):
        return self.data.setdefault("objects", [])

    def names(self):
        """Names of the objects: their "name", or A, B, C ... by position."""
        return [str(o.get("name") or _letter(k)) for k, o in enumerate(self.objects)]

    def resolved(self, index):
        """Object `index` with its image paths made absolute and frame patterns written out. The project's own
        picture adjustment ("adjust", applied to every object before the object's) comes along as "adjust_all"."""
        out = _resolve(self.objects[index], self.base)
        if self.data.get("adjust"):
            out["adjust_all"] = copy.deepcopy(self.data["adjust"])
        if self.data.get("viewing"):                       # the lamp distance and turning order of the whole project
            out["viewing_all"] = copy.deepcopy(self.data["viewing"])
        return out

    def materials(self):
        """Absolute paths of every image the project names, in order, without repeats."""
        out = []
        for k in range(len(self.objects)):
            try:
                specs = presets.material_specs(self.resolved(k))
            except ProjectError:
                continue
            for s in specs:
                p = frames.spec_path(s)
                if p not in out:
                    out.append(p)
        return out


def _letter(k):
    return chr(ord("A") + k) if k < 26 else f"O{k + 1}"


def _natural(text):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def _abs(spec, base):
    if isinstance(spec, dict):
        return {**spec, "file": _abs(spec["file"], base)}
    path, index = frames.split_spec(spec)
    path = os.path.normpath(path if os.path.isabs(path) else os.path.join(base, path))
    return path if index is None else f"{path}[{index}]"


def expand_frames(entry, base, count=None):
    """"frames" of an object: a list of images, or a pattern such as "head/*.png" (sorted the natural way,
    2 before 10). `count` picks that many, evenly spread, the first and the last included."""
    if isinstance(entry, str):
        pattern = entry if os.path.isabs(entry) else os.path.join(base, entry)
        found = sorted(glob.glob(pattern), key=lambda p: _natural(os.path.basename(p)))
        if not found:
            raise ProjectError(f"no image matches {entry!r}")
        entry = found
    entry = [_abs(s, base) for s in entry]
    if count and count != len(entry):
        if count > len(entry) or count < 1:
            raise ProjectError(f"count {count}: there are {len(entry)} frames")
        picks = [0] if count == 1 else [int(round(k * (len(entry) - 1) / (count - 1))) for k in range(count)]
        entry = [entry[k] for k in picks]
    return entry


def _resolve(obj, base):
    out = copy.deepcopy(obj)
    for key in _IMAGE_KEYS:
        if key in out:
            out[key] = _abs(out[key], base)
    if "frames" in out:
        out["frames"] = expand_frames(out["frames"], base, out.get("count"))
    if isinstance(out.get("tint"), dict) and "mask" in out["tint"]:
        out["tint"]["mask"] = _abs(out["tint"]["mask"], base)
    if isinstance(out.get("model"), dict) and isinstance(out["model"].get("path"), str):
        out["model"]["path"] = _abs(out["model"]["path"], base)
    # a 3D model's carriers are those of its band (presets.MODEL_BANDS), unless the file gives "periods"
    # of its own; "_model_band" says which band it was (a wrong band is reported by _validate_object)
    if isinstance(out.get("model"), dict) and out.get("periods") is None:
        band = out["model"].get("band") or "default"
        if band in presets.MODEL_BANDS:
            out["periods"] = dict(presets.MODEL_BANDS[band])
            out["untested_periods"] = True
            out["_model_band"] = band
    if isinstance(out.get("figure_layer"), dict):
        for key in ("image", "alpha", "shown"):
            if key in out["figure_layer"]:
                out["figure_layer"][key] = _abs(out["figure_layer"][key], base)
    for v in out.get("views", []):
        if "image" in v:
            v["image"] = _abs(v["image"], base)
    # where the picture it was made from is (turned.py: a photograph's views for the disc turned 90 degrees)
    src = out.get("source")
    if isinstance(src, dict) and isinstance(src.get("path"), (str, list)) and src["path"]:
        p = src["path"]
        out["_source_files"] = [_abs(x, base) for x in p] if isinstance(p, list) else _abs(p, base)
    return out


# ---------------------------------------------------------------- files
def load(path):
    with open(path, encoding="utf-8-sig") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("objects", []), list):
        raise ProjectError(f"{path}: not a project file (an object with a list \"objects\" is expected)")
    if data.get("version", VERSION) != VERSION:
        raise ProjectError(f"{path}: project version {data.get('version')!r}, this program reads version {VERSION}")
    return Project(data, path)


def save(project, path=None):
    path = path or project.path
    if not path:
        raise ProjectError("the project has no file name yet")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(project.data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)
    project.path = os.path.abspath(path)
    project.base = os.path.dirname(project.path)
    return project.path


# ---------------------------------------------------------------- calibration
def calibration(project):
    """(DiscPreset, where it comes from as text, True if DiscImageStudio holds a different newer one)."""
    c = project.data.get("calibration", "auto")
    if isinstance(c, dict):
        try:
            preset = DiscPreset(str(c.get("id", "project")), float(c["inner_mm"]), float(c["outer_mm"]), int(c["total_sectors"]),
                                pitch_linear=float(c.get("pitch_linear", 0.0)), pitch_quadratic=float(c.get("pitch_quadratic", 0.0)),
                                pitch_cubic=float(c.get("pitch_cubic", 0.0)))
        except (KeyError, TypeError, ValueError) as e:
            raise ProjectError(f"calibration: inner_mm, outer_mm and total_sectors are needed ({e})") from None
        # (the source as engine.cmd_read_calibration wrote it: "file, date, SHA-256 abcd…"; the fingerprint not shown)
        source = re.sub(r",?\s*SHA-256\s*\S*$", "", str(c.get("source") or "")).strip()
        text = "values set in the project file" + (f", from {source}" if source else "")
        return preset, text, calibration_is_stale(preset)
    name = str(c)
    if name.lower().endswith(".discproj") and not os.path.isabs(name):
        name = os.path.join(project.base, name)
    try:
        preset = resolve_preset(name)
    except (KeyError, OSError, ValueError) as e:
        # reported with its own message, not with resolve_preset's
        if name == "auto":
            raise ProjectError("No calibration has been made in DiscImageStudio yet: calibrate there first, then choose it with \"DIS calibration…\".") from None
        if name.lower().endswith(".discproj"):
            why = e.strerror if isinstance(e, OSError) and e.strerror else "it holds no usable calibration"
            raise ProjectError(f"Couldn't read the calibration file {os.path.basename(name)}: {why}. Choose one again with \"DIS calibration…\".") from None
        raise ProjectError(f"There is no calibration called \"{c}\": choose one again with \"DIS calibration…\".") from None
    return preset, describe_calibration(preset, name), calibration_is_stale(preset)


def calibration_lines(preset, text, stale):
    """Lines shown before an export: where the calibration is from and its six numbers."""
    from .export import calibration_notes
    lines = [f"Calibration: {text}",
             f"  inner radius {preset.inner_mm!r} mm, outer radius {preset.outer_mm!r} mm, {preset.total_sectors} sectors",
             f"  track-pitch coefficients {preset.pitch_linear!r}, {preset.pitch_quadratic!r}, {preset.pitch_cubic!r}"]
    # which calibration made in DiscImageStudio these numbers are, and the newest when it differs
    notes, _ = calibration_notes(preset)
    lines += notes
    return lines


# ---------------------------------------------------------------- validation
def _issue(level, obj, code, message):
    return {"level": level, "object": obj, "code": code, "message": message}


def _carrier_plan(obj, place):
    """Carriers an object will use, without touching its images: [(what, byte value or period in channel
    bits, u where it shows 550 nm), ...] for the views, then for the tint carriers."""
    plan = []
    if "views" in obj:
        for k, v in enumerate(obj["views"]):
            c = presets.parse_carrier(v["carrier"]) if "carrier" in v else presets.period_for(float(v["u"]), float(v.get("nm", 550.0)))
            plan.append((f"View {k + 1}", c, float(v["u"]) if "u" in v else presets.carrier_u(c)))
    else:
        preset = obj.get("preset")
        n_frames = len(obj["frames"]) if isinstance(obj.get("frames"), list) else 0
        if preset == "animation" and obj.get("periods") is not None:
            for k, p in enumerate(presets.animation_periods(obj, n_frames)):
                plan.append((f"View {k + 1}", p, presets.u_for(p)))
        elif preset == "animation" and isinstance(obj.get("frames"), list) and len(obj["frames"]) != 2:
            steps_mm, _ = presets.animation_eye_mm(obj, place)
            for k, u in enumerate(presets.animation_u(len(obj["frames"]), steps_mm)):
                plan.append((f"View {k + 1}", presets.period_for(u), u))
        elif preset == "color":
            for k, p in enumerate(presets.color_plan(obj, n_frames)[0]):
                plan.append((f"View {k + 1}", p, presets.u_for(p)))
        elif preset == "colorflip":
            for k, p in enumerate(presets.colorflip_plan()[0]):
                plan.append((f"View {k + 1}", p, presets.u_for(p)))
        elif preset == "single" and not place.sideways:
            plan.append(("View 1", 0x92, presets.U_BYTE[0x92]))
        elif preset == "stereo" and presets.stereo_eye_mm(obj, place) is not None:
            for k, u in enumerate(presets.animation_u(2, presets.stereo_eye_mm(obj, place))):
                plan.append((f"View {k + 1}", presets.period_for(u), u))
        else:
            plan += [("View 1", 0x92, presets.U_BYTE[0x92]), ("View 2", 0xB9, presets.U_BYTE[0xB9])]
    n_views = len(plan)
    t = obj.get("tint")
    if isinstance(t, dict):
        view = int(t.get("view", n_views)) - 1
        own = plan[view][1] if 0 <= view < n_views else None
        if isinstance(own, int):
            u = presets.U_BYTE[own]
            color = t.get("color", "from_image")
            if color == "from_image":
                periods = [presets.period_for(u, presets.TINT_NM[0]), presets.period_for(u, presets.TINT_NM[2])]
            elif isinstance(color, dict) and "carriers" in color:
                periods = [presets.parse_carrier(c) for c in color["carriers"]]
            elif isinstance(color, dict) and "nm" in color:
                periods = [presets.period_for(u, float(nm)) for nm in color["nm"]]
            else:
                periods = []
            plan += [(f"Tint carrier {k + 1}", p, None) for k, p in enumerate(periods)]
    return plan, n_views


def validate(project, preset=None, hints=True):
    """Problems of a project as a list of {"level", "object", "code", "message"}; level is "error" (it cannot be
    exported), "experimental" (it can, but it is untested) or "hint".
    preset: the calibration, for the recordable radii (default: the project's, or nominal radii)."""
    issues = []
    if preset is None:
        try:
            preset = calibration(project)[0]
        except ProjectError as e:
            issues.append(_issue("error", None, "calibration", str(e)))
    r_in, r_out = (preset.inner_mm, preset.outer_mm) if preset is not None else NOMINAL_RADII
    if not project.objects:
        issues.append(_issue("error", None, "empty", "The project has no objects yet."))
    if project.data.get("adjust") is not None:
        from .adjust import AdjustError, normalise
        try:
            normalise(project.data["adjust"])
        except AdjustError as e:
            issues.append(_issue("error", None, "adjust", f"Adjustments for all pictures: {e}"))
    if project.data.get("viewing") is not None:
        try:
            presets.viewing_of({"viewing_all": project.data["viewing"]})
        except ProjectError as e:
            issues.append(_issue("error", None, "viewing", str(e)))
    if project.data.get("writing") is not None:
        try:
            w = presets.writing_of(project.data["writing"])
        except ProjectError as e:
            issues.append(_issue("error", None, "writing", str(e)))
        else:
            if w["steer_po"]:
                issues.append(_issue("experimental", None, "steer-po",
                                     "Steer the parity bytes: needs an NVIDIA graphics card; generating the ISO takes about a minute longer."))
            if w["dark_bg"]:
                issues.append(_issue("experimental", None, "dark-bg",
                                     "Dark background: writes dark filler outside the pictures, so the background looks darker."))
    places = []
    for k, (name, raw) in enumerate(zip(project.names(), project.objects)):
        try:
            obj = project.resolved(k)
            place = Place(obj)
        except ProjectError as e:
            issues.append(_issue("error", name, "object", str(e)))
            places.append(None)
            continue
        places.append(place)
        issues += _validate_object(name, obj, place, r_in, r_out, hints)
    # pictures may overlap: the one later in the list, drawn above, is written there (cover()); only a
    # picture written cell by cell (a test chart) cannot have a part of it left out
    for a in range(len(places)):
        for b in range(a + 1, len(places)):
            if places[a] is None or places[b] is None:
                continue
            raw = project.objects[a] if isinstance(project.objects[a], dict) else {}
            if (raw.get("interleave", "cells" if raw.get("preset") == "chart" else "tracks") != "tracks"
                    and places[a].overlaps(places[b])):              # the turned rectangles, not the boxes around them
                issues.append(_issue("error", project.names()[a], "overlap",
                                     f"Partly covered by object {project.names()[b]}; a test chart must not be covered. Drag one of them aside a little."))
    names = project.names()
    for n in sorted({n for n in names if names.count(n) > 1}):
        issues.append(_issue("error", n, "name", f"{names.count(n)} objects are named {n}."))
    return issues


def _validate_object(name, obj, place, r_in, r_out, hints):
    out = []

    def add(level, code, message):
        out.append(_issue(level, name, code, message))

    preset = obj.get("preset")
    if "views" not in obj and preset not in presets.PRESETS:
        add("error", "preset", f"Unknown preset {preset!r}. Available: {', '.join(presets.PRESETS)}, or write views directly.")
        return out
    if place.nx < 8 or place.ny < 8:
        add("error", "size", f"Size {place.size[0]:g} × {place.size[1]:g} mm is too small.")
        return out
    # --- material ---
    try:
        specs = presets.material_specs(obj)
    except ProjectError as e:
        add("error", "material", str(e))
        return out
    missing = [os.path.basename(frames.spec_path(s)) for s in specs if not os.path.exists(frames.spec_path(s))]
    if missing:
        add("error", "material", "Media not found: " + ", ".join(missing))
    n_frames = len(obj["frames"]) if isinstance(obj.get("frames"), list) else None
    own_periods = preset in ("animation", "color") and obj.get("periods") is not None
    if preset == "animation" and not own_periods and not 2 <= (n_frames or 0) <= presets.MAX_FRAMES:
        add("error", "frames", f"B&W animation needs 2 to {presets.MAX_FRAMES} frames; it now has {n_frames}.")
        return out
    if preset == "animation" and own_periods and (n_frames or 0) < 2:
        add("error", "frames", "B&W animation needs at least 2 frames.")
        return out
    if preset == "color":
        # any number of frames up to the carriers, spread evenly over them
        try:
            most = presets.colour_carriers(obj, n_frames or 0)
        except ProjectError as e:
            add("error", "frames", str(e))
            return out
        if not 1 <= (n_frames or 0) <= most:
            add("error", "frames", f"Color animation needs 1 to {most} frames; it now has {n_frames}.")
            return out
    # --- the viewing distance an animation is designed for (only when the object asks for one) ---
    if obj.get("eye_distance_mm") is not None:
        try:
            eye_mm = presets.eye_distance_of(obj)
        except ProjectError as e:
            add("error", "distance", str(e))
            return out
        if preset == "animation" and (own_periods or n_frames != 2) and abs(eye_mm - presets.EYE_DISTANCE_MM) > 1e-9:
            add("experimental", "distance", f"B&W animation designed for {eye_mm / 10:g} cm is untested on real discs; all tested ones were designed for 50 cm.")
            if place.sideways and not own_periods and n_frames in presets.ANIMATION_STEPS:
                fit = presets.animation_fit(n_frames, eye_mm)
                if not fit["fits"]:
                    most = (f"use at most {fit['max_frames']} frames, or " if fit["max_frames"] else "")
                    add("hint", "distance",
                        f"Viewed from {eye_mm / 10:g} cm, {n_frames} frames don't fit in the tested "
                        f"range: the eyes would be about {fit['frames_apart']:.1f} frames apart, both "
                        "eyes see the picture over a narrower angle, and it jumps more at the ends "
                        f"of the turn. At this close range, {most}design for {np.ceil(fit['min_distance_mm'] / 10):.0f}"
                        " cm or more.")
        if preset == "stereo" and place.sideways and abs(eye_mm - presets.EYE_DISTANCE_MM) > 1e-9:
            add("experimental", "distance", f"Stereo designed for {eye_mm / 10:g} cm is untested on real discs; all tested ones were designed for 50 cm.")
            fit = presets.animation_fit(2, eye_mm)
            if not fit["fits"]:
                add("hint", "distance",
                    f"Viewed from {eye_mm / 10:g} cm, the two stereo pictures don't fit in the tested "
                    f"period range, so the eyes can't each see their own picture at once. Design for {np.ceil(fit['min_distance_mm'] / 10):.0f}"
                    " cm or more.")
    if preset == "color" and not place.sideways:
        add("error", "place", presets.COLOR_NEEDS_TURN)
    if preset == "colorflip" and place.sideways:
        add("error", "colorflip-place", presets.COLORFLIP_NEEDS_TILT)
    figure = presets.figure_layer(obj)
    grey_figure = figure is not None and figure.get("kind") == "bw"
    if figure is not None:
        # Floating figure with the figure written apart: an B&W animation whose figure cells are written by a Color animation of one picture,
        # or a Color animation of two frames whose figure cells are written by a B&W animation of one picture
        if preset != ("color" if grey_figure else "animation") or "image" not in figure or "alpha" not in figure:
            add("error", "figure", "A figure layer is only for Floating figure.")
            return out
        if not place.sideways:
            add("error", "figure-place", "A Floating figure with the figure or background in color must be viewed by turning the disc left and right; this viewing direction allows only tilting up and down. Set the arrow to \"Toward center\" or \"Away from center\".")
    src = obj.get("source") if isinstance(obj.get("source"), dict) else {}
    if isinstance(src.get("float"), dict):
        colour_figure = figure is not None and not grey_figure or figure is None and preset == "color"
        colour_back = preset == "color"
        if colour_figure and not colour_back:
            add("experimental", "figure", "Figure in color: the figure's colors are right only when you look straight at it; turning left or right changes them.")
        elif colour_back:
            add("experimental", "figure", ("Full color" if colour_figure else "Background in color") + ": the background "
                "only switches between the two eyes' positions; it looks best held still at one angle.")
    if obj.get("stagger"):
        try:
            presets.stagger_of(obj)
        except ProjectError as e:
            add("error", "stagger", str(e))
            return out
        if figure is not None or obj.get("tint") or obj.get("interleave", "cells" if preset == "chart" else "tracks") != "tracks":
            add("error", "stagger", presets.STAGGER_ONLY_PLAIN)
            return out
        add("experimental", "stagger", "Per-frame stagger has been tried on only two real discs.")
    if "grid_variants" in obj:
        try:
            on = presets.grid_variants_of(obj)
        except ProjectError as e:
            add("error", "grid-variants", str(e))
            return out
        if on and preset != "animation":
            add("error", "grid-variants", "\"grid_variants\" applies only to B&W animation.")
            return out
        if on:
            add("experimental", "grid-variants", "Period variants come from the shared byte strings; an object designed for 50 cm has been burned this way on only one real disc.")
    if obj.get("track_stagger") not in (None, False):
        try:
            presets.track_stagger_of(obj)
        except ProjectError as e:
            add("error", "track-stagger", str(e))
            return out
        if obj.get("tint") or obj.get("interleave", "cells" if preset == "chart" else "tracks") != "tracks":
            add("error", "track-stagger", "Stagger along the track only works on objects written one frame per revolution, without a tint.")
            return out
        add("experimental", "track-stagger", "Stagger along the track breaks the stripes into short dashes.")
    if obj.get("c_write") not in (None, False):
        try:
            presets.c_write_of(obj)
        except ProjectError as e:
            add("error", "c-write", str(e))
            return out
        # where it cannot be had the object is written turn by turn (presets.build_object): not an error
        if obj.get("c_write") is True and presets.c_write_problem(obj) is None:
            add("experimental", "c-write", "Stripe-free writing: generating the ISO takes half a "
                                           "minute to two minutes more per picture and needs an "
                                           "NVIDIA graphics card; without one, the picture is "
                                           "written one frame per revolution. The preview doesn't "
                                           "show the difference in stripes.")
    if isinstance(obj.get("model"), dict) and obj["model"].get("drawing") is not None:
        from .model3d import toon                          # grating mosaic
        try:
            toon.checked(obj["model"]["drawing"])
        except ValueError as e:
            add("error", "drawing", str(e))
            return out
        add("experimental", "drawing", "Grating mosaic: generating the ISO needs an NVIDIA graphics card.")
    if isinstance(obj.get("model"), dict) and obj["model"].get("lighting") is not None:
        from .model3d import lighting as lt                # Choose lighting
        try:
            lt.checked(obj["model"]["lighting"])
        except ValueError as e:
            add("error", "lighting", str(e))
            return out
        if not lt.is_default(obj["model"]["lighting"]):
            add("experimental", "lighting", "Custom lighting: " + lt.words(obj["model"]["lighting"]) + ". ")
    if (obj.get("c_write") is True and presets.c_write_problem(obj) is None) or isinstance(obj.get("model"), dict):
        # the stripe-free pass counts a picture's frames on one side of the hub (holo.post.pieces_of): checked here,
        # before the image is written
        from .holo.post import hub_problem
        why = hub_problem(place.bounds(), place.centre, r_in, name)
        if why:
            add("error", "hub", why)
            return out
    if "frames_by_place" in obj:
        try:
            on = presets.frames_by_place_of(obj)
        except ProjectError as e:
            add("error", "by-place", str(e))
            return out
        if on and preset != "animation":
            add("error", "by-place", "Frames by position (\"frames_by_place\") is only for B&W animation.")
            return out
    if "views" in obj and not all(("carrier" in v or "u" in v) and "image" in v for v in obj["views"]):
        add("error", "views", "Every view in views needs image, plus carrier or u.")
        return out
    # --- picture adjustments (the project's layer is checked once, in validate) ---
    from .adjust import AdjustError, normalise
    layers = []
    for key in ("adjust_all", "adjust"):
        try:
            layers.append(normalise(obj.get(key)))
        except AdjustError as e:
            if key == "adjust":                            # the project's layer is reported once, by validate
                add("error", "adjust", str(e))
    if any(layers) and obj.get("sampling") == "source":
        add("error", "adjust", "Adjustments only work on objects sampled by cells; this object is sampled at the original resolution.")
    # --- place ---
    lo, hi = place.radii()
    fit = presets.fit_report(obj, r_in, r_out - EDGE_MARGIN_MM)
    if not fit["inside_share"]:
        add("error", "area", f"The whole object is outside the recordable area: it spans radii {lo:.2f} to {hi:.2f} mm, but the usable range is {r_in:.2f} to {r_out - EDGE_MARGIN_MM:.2f} mm.")
        return out
    if lo < r_in or hi > r_out - EDGE_MARGIN_MM:
        add("hint", "area", f"{max(1, round(100 * (1 - fit['inside_share']))):.0f}% of the area lies "
                            f"outside the recordable area (radius {r_in:.2f} to {r_out - EDGE_MARGIN_MM:.2f}"
                            " mm); that part is not written.")
    face = presets.facing_report(obj)
    if face is not None and face["delta_deg"] > FACING_SNAP_DEG:
        clock = {12: "12", 6: "6", 3: "3", 9: "9"}[face["aim_slot"]]
        best = {12: "Toward center", 6: "Away from center"}.get(face["aim_slot"], "Along the circle")
        if face["sideways"]:
            cost = f"the difference between the eyes drops to about {100 * face['eyes_share']:.0f}%"
        else:
            cost = f"the two eyes do not switch at the same time; one eye switches first"
        # the arrow that suits the effect: one that keeps this way of looking, unless the
        # effect needs the other one (a stereo pair told to turn along the circle would lose its depth)
        need = presets.needed_view(preset)
        if need is not None and need != ("turn" if face["sideways"] else "tilt"):
            arrow = presets.arrow_for(preset, place.centre, face["arrow_deg"])
            fix = (f"{presets.EFFECT_WORDS[preset]} needs you to {presets.VIEW_WORDS[need]}: turn the "
                   f"arrow to {arrow:.0f}°, {presets.arrow_name(place.centre, arrow) or 'slanted'}.")
        else:
            fix = f"Turn the arrow to {face['best_arrow_deg']:.0f}°, {best}, to avoid these losses."
        add("hint", "facing", f"With the disc turned so the arrow points toward you, this picture is {face['delta_deg']:.0f}"
                              f"° off the {clock} o'clock line: {cost}, and the color in the middle "
                              f"shifts too. {fix}")
    if preset in ("stereo", "chart") and not place.sideways:
        add("hint", "place", "With this viewing direction, the picture can only be seen by tilting "
                             "the disc up and down; both eyes see the same thing, so there is no "
                             "depth. For stereo, turn the arrow to \"Toward center\" or \"Away from "
                             "center\".")
    if preset == "flip" and place.sideways:
        add("hint", "flip-place", "With this viewing direction, the picture is seen by turning the "
                                  "disc left and right: the two pictures go to the left and right "
                                  "eyes, and tilting the disc won't switch them. For B&W flip (two "
                                  "frames), turn the arrow to \"Along the circle\".")
    # (places off the clock positions, other sizes and radii are not flagged)
    # --- carriers ---
    try:
        plan, n_views = _carrier_plan(obj, place)
        if figure is not None and place.sideways:          # the figure layer's carriers reach as far as the object's
            plan = list(plan) + [(f"the figure layer's {what}", c, x) for what, c, x in _carrier_plan(presets.figure_object(obj), place)[0]]
    except (ProjectError, KeyError, TypeError, ValueError) as e:
        add("error", "carrier", str(e))
        return out
    strings_used = [(what, c) for what, c, _ in plan if not isinstance(c, int)]
    lo, hi = presets.PERIOD_WRITABLE
    untested = []
    for what, p in strings_used:
        if presets.PERIOD_MIN - 1e-9 <= p <= presets.PERIOD_MAX + 1e-9:
            continue
        if obj.get("untested_periods") and lo - 1e-9 <= p <= hi + 1e-9:
            untested.append(f"{what} {p:.2f}T")
        elif obj.get("untested_periods"):
            add("error", "period", f"The carrier period of {what} is {p:.2f}T, outside the writable range of {lo:g}T to {hi:g}T.")
        else:
            add("error", "period", f"The carrier period of {what} is {p:.2f}T, not between {presets.PERIOD_MIN:g}T and {presets.PERIOD_MAX:g}T.")
    is_model = isinstance(obj.get("model"), dict)
    if is_model:
        # a 3D model: 20.4T..7.5T is its default band; "full" and periods of the file's own are experimental
        try:
            presets.model_band(obj)
        except ProjectError as e:
            add("error", "model", str(e))
        band = obj.get("_model_band")
        if band == "full":                                 # (presets.MODEL_BANDS["full"]: 22T..6.4T)
            add("experimental", "periods", "The 3D model's carrier range is set to \"Full\", which "
                                           "hasn't been tried on a real disc. The short-period end "
                                           "gets washed out; the long-period end is darker, with "
                                           "ghosting.")
        elif band is None and own_periods:
            add("experimental", "periods", "The project file sets custom carrier periods for this 3D model; not yet tried on a real disc.")
    elif untested:
        add("experimental", "period", ", ".join(untested) + f" (outside the {presets.PERIOD_MIN:g}T–{presets.PERIOD_MAX:g}"
                                                            "T range tested on real discs): periods "
                                                            "longer than 16T grow darker and darker, "
                                                            "with ghosting; periods shorter than 8T "
                                                            "are drowned out by light from the "
                                                            "filler bytes.")
    if own_periods and not is_model:
        add("experimental", "periods", "Custom carrier periods have been tested on only one real disc.")
    # --- how far it reaches from the clock line it is designed for ---
    periods = [p for _, p in strings_used]
    if periods:
        fit = presets.fit_report(obj, r_in, r_out - EDGE_MARGIN_MM, periods)
        need, top = fit["needed_T"][1], presets.PERIOD_WRITABLE[1]
        if fit.get("turn90_share"):
            # what the design pose cannot write is written for the disc turned in its own plane (presets.turn90_cells)
            text = (f"The picture extends up to {fit['half_angle_deg']:.0f}° from its center line. "
                    f"{_share(fit['turn90_share'])}of the writable area (the picture's left and right sides) is "
                    "written for viewing with the disc rotated (face toward you, rotated in its own plane like a "
                    "steering wheel): the farther from the center line, the more rotation, up to about "
                    f"{fit.get('spin_max_deg', 90.0):.0f}°, "
                    + ("all to the right" if fit.get("spin_ways") == "clockwise" else "some parts to the right and some to the left")
                    + ". Rotate the disc to that position first, then turn it left and right as usual.")
            short = fit.get("short_share", 0.0)
            if short >= 0.005:
                text += (f" {_share(short)}can't be written in full at any rotation; "
                         + ("it lights up only over the angles that show the right frame." if obj.get("frames_by_place") is True
                            else "its colors and frames drift toward the edge."))
            add("hint", "turn90", text)
        elif fit["clamped_longest"] > 0:
            text = (f"The picture extends up to {fit['half_angle_deg']:.0f}° from its center line. "
                    f"Over {_share(fit['clamped_longest'])}of the area, the longest carrier would "
                    f"need to exceed {top:g}T, which can't be written, so it is capped at {top:g}T")
            if fit["clamped_all"] > 0:
                text += f"; on {_share(fit['clamped_all'])}of the area even the shortest carrier is at its limit"
            if preset == "animation" and obj.get("frames_by_place") is True:
                add("experimental", "reach", text + ". Frames by position: that spot lights up only at the angles where it can show the right frame, and stays dark at all other angles.")
            else:
                add("experimental", "reach", text + ". There the colors and frames drift toward the edge like a rainbow.")
        elif need > presets.PERIOD_MAX + 0.05 and max(periods) <= presets.PERIOD_MAX + 1e-9:
            add("experimental", "reach", f"The picture extends up to {fit['half_angle_deg']:.0f}° "
                                         "from its center line; the longest carrier at the edge must "
                                         f"stretch to {need:.1f}T, versus {max(periods):.2f}T on the "
                                         f"center line. Periods over {presets.PERIOD_MAX:g}T have "
                                         "been tried only once, on the period-limit test disc: the "
                                         "longer the period, the darker the picture, with ghosting.")
    elif fit.get("half_angle_deg", 0) > 25:
        add("hint", "reach", f"The picture extends up to {fit['half_angle_deg']:.0f}° from its center "
                             "line. This preset uses single-byte carriers, whose period is not "
                             "compensated for position: the farther from the center line, the bluer "
                             "the color, and beyond about 45° nothing can be seen.")
    if place.free:
        add("experimental", "turned", "Placing at any angle is untested on real discs.")
        if obj.get("interleave", "cells" if preset == "chart" else "tracks") != "tracks":
            add("error", "turned", "A test chart can only be turned in whole 90° steps.")
    elif place.quarter and place.drawn_for is None:
        add("experimental", "turned", f"Pictures placed at a {place.quarter * 90}° turn have been tested on only one real disc, at o'clock positions.")
    elif place.quarter:
        add("experimental", "turned", f"Pictures designed for {place.drawn_for} o'clock and laid sideways at {place.slot} o'clock have been tested on only one real disc.")
    interleave = obj.get("interleave", "cells" if preset == "chart" else "tracks")
    if strings_used and int(obj.get("off_byte", 0xA5)) != 0xA5:
        add("error", "filler", "Byte-string carriers are used, so the filler byte must be 0xA5.")
    if interleave == "cells" and (strings_used or n_views > 4 or obj.get("tint")):
        add("error", "interleave", "Interleaving by cell allows only single-byte carriers and up to 4 views, and can't be tinted.")
    if isinstance(obj.get("tint"), dict):
        view = int(obj["tint"].get("view", n_views)) - 1
        if not 0 <= view < n_views:
            add("error", "tint", f"tint.view must be between 1 and {n_views}.")
        elif not isinstance(plan[view][1], int):
            add("error", "tint", "Only Stereo, B&W flip, Single picture and a two-frame B&W animation can be tinted.")
    if preset == "animation" and n_frames not in ON_DISC_FRAMES:
        add("experimental", "frames", f"A {n_frames}-frame B&W animation hasn't been tried on a real disc.")
    # (Single picture works as Stereo and B&W flip (two frames) do; a 2-frame Color animation and a Color flip are not flagged)
    us =[u for _, _, u in plan[:n_views] if u is not None]
    steps = [abs(b - a) for a, b in zip(us, us[1:])]
    if steps and min(steps) < MIN_U_STEP - 1e-9:
        add("experimental", "spacing", f"Adjacent views differ in u by only {min(steps):.4f}, less than the {MIN_U_STEP:g} tried on a real disc.")
    if not hints:
        return out
    # --- hints ---
    # (no model values: the white of many views, how near the design angle the colours hold, the filler's line)
    if preset == "animation" and (n_frames or 0) >= presets.STRIPES_FROM:
        add("hint", "stripes", f"{n_frames} frames: the stripes show up close but don't matter at 50 cm.")
    if us:
        d_u = 0.5 * (min(us) + max(us)) if place.sideways or len(us) == 1 else us[-1]
        design = {"lamp_side": place.lamp_side, "eye_distance_mm": 500.0, "u_cyclopean": d_u,
                  "lamp_distance_mm": place.lamp_mm}
        if preset == "animation" and (own_periods or n_frames != 2):
            _, pose_mm = presets.animation_eye_mm(obj, place)
            if pose_mm is not None:
                design["eye_distance_mm"] = pose_mm
        if preset == "stereo" and presets.stereo_eye_mm(obj, place) is not None:
            design["eye_distance_mm"] = presets.stereo_eye_mm(obj, place)
        if preset == "color":
            u_l, u_r = presets.color_plan(obj, n_frames or 0)[1][-2:]
            design.update(u_cyclopean=0.5 * (u_l + u_r), eye_distance_mm=65.0 / (u_r - u_l))
        if preset == "colorflip":
            design["u_cyclopean"] = presets.colorflip_plan()[1][1]
        if isinstance(obj.get("design"), dict):
            design.update(obj["design"])
        angle = presets.lamp_angle(place.as_drawn(), design)
        where = "to the right of your line of sight, level with the disc center" if place.sideways else "directly above your line of sight"
        move = "slowly turn the disc left and right" if place.sideways else "tilt the disc"
        first = ""
        laid = presets.model_laid(obj)
        if laid:                                           # a 3D model along the track: stood up, tilted
            net = presets.laid_turn(place.turn_deg, laid)
            where = "directly above your line of sight, over the figure's head" if laid > 0 else "directly below your line of sight, under the figure's feet"
            move = "tilt the disc up and down"
            if min(net, 360.0 - net) >= 0.06:
                first = f"first rotate the disc {presets.turn_words(net)} in its own plane so the figure stands upright; "
        elif place.turned:
            to = f"so this picture is at {place.drawn_for} o'clock" if place.drawn_for else "so the arrow points toward you"
            first = f"first rotate the disc {presets.turn_words(place.turn_deg)} in its own plane, {to}; "
        add("hint", "viewing", f"How to view: {first}put the lamp about {angle:.0f}° {where}, about {place.lamp_mm / 10:.0f}"
                               f" cm from the disc, your eyes about {design['eye_distance_mm'] / 10:.0f}"
                               f" cm from the disc, and {move}.")
    if getattr(place, "reverse_skipped", False):
        add("hint", "reverse", "A picture with a part in its own color ignores \"Reverse turning direction\"; reversing it would lose the color.")
    return out


def _share(x):
    """A share of an area in words: "about 12% " or "less than 1% "."""
    return "less than 1% " if x < 0.01 else f"about {100 * x:.0f}% "


def _white_estimate(n_views):
    """White of an object with n equal views relative to a two-view stereo picture. Each view gets 2 / n of the
    turns it would have there; the neighbours that show at the same time give some of it back. Only the value
    for 8 views (0.44) is the viewing model's number; the others are read off a line between
    that and 1 for two views, and are rough."""
    # past 8 views the neighbours seen together make up for the smaller share: the same as 8
    return {3: 0.86, 4: 0.75, 5: 0.66, 6: 0.57, 7: 0.50}.get(n_views, 0.44)


def errors(issues):
    return [i for i in issues if i["level"] == "error"]


# ---------------------------------------------------------------- build, preview, export, check
def build(project, only=None, export=False, progress=None, *, on_picture=None):
    """Expand the presets. Returns (pictures, notes): the built multiview.Picture of every object and the
    notes for the layout file, {name: {...}}. only: indices of the objects to build (default: all).
    export: for writing the image: a 3D model's views are not read (its picture is written from the model after the
    image, holo.post; in the image it is a dark picture of the same place and carriers).
    progress(i, fraction): how far the i-th object built (of those built) is, 0..1.
    on_picture(index, (picture, note)): inspect an individual picture before overlap masking."""
    pictures, notes = [], {}
    names = project.names()
    for i, k in enumerate(range(len(project.objects)) if only is None else only):
        try:
            with presets.reporting((lambda f, i=i: progress(i, f)) if progress is not None else (lambda f: None)):
                pic, note = presets.build_object(project.resolved(k), names[k], export=export)
        except ProjectError as e:
            raise ProjectError(f"Object {names[k]}: {e}") from None
        except OSError as e:
            raise ProjectError(f"Couldn't read the media of object {names[k]}: {e}") from None
        if on_picture is not None:
            on_picture(k, (pic, note))
            # A simulation may cache area shares; cover() can change the levels in place.
            for p in with_partners([pic]):
                p.__dict__.pop("_shares_kept", None)
        pictures.append(pic)
        notes[names[k]] = note
    strings.save_cache()
    if only is None:
        cover(pictures, notes)
    return pictures, notes


def _written(p):
    """(ny, nx) bool: where picture p (with its partner on the same place) writes and is opaque."""
    w = np.ones((p.ny, p.nx), dtype=bool) if p.mask is None else p.mask.copy()
    part = getattr(p, "partner", None)
    if part is not None and part.mask is not None:
        w |= part.mask
    opaque = getattr(p, "opaque", None)
    if opaque is not None:
        w &= opaque
    return w


def cover(pictures, notes):
    """Pictures that overlap: where a picture later in the list (drawn above it in the window) covers one before it,
    only the later one is written. The earlier one's cells there are left out: its mask (multiview.Picture.mask: what
    the image writer, the stripe-free pass and the layout file go by) and its levels made dark (the previews in the layout file). A transparent part of the picture above
    (Picture.opaque) does not cover. Changes the pictures in place; the notes say how much is covered and by what."""
    n = len(pictures)
    tops = [None] * n
    for i in range(n - 1):
        low = pictures[i]
        x0, x1, y0, y1 = low.bounds()
        covered, by = None, []
        for j in range(i + 1, n):
            top = pictures[j]
            tx0, tx1, ty0, ty1 = top.bounds()
            if tx0 >= x1 or tx1 <= x0 or ty0 >= y1 or ty1 <= y0:
                continue
            # the cells of the lower picture whose centres lie in the upper one's box
            c = low.cell_mm
            i0, i1 = max(0, int(np.floor((tx0 - x0) / c))), min(low.nx, int(np.ceil((tx1 - x0) / c)))
            j0, j1 = max(0, int(np.floor((y1 - ty1) / c))), min(low.ny, int(np.ceil((y1 - ty0) / c)))
            if i0 >= i1 or j0 >= j1:
                continue
            X = x0 + (np.arange(i0, i1) + 0.5) * c
            Y = y1 - (np.arange(j0, j1) + 0.5) * c
            XX, YY = np.meshgrid(X, Y)
            inside = (XX >= tx0) & (XX < tx1) & (YY > ty0) & (YY <= ty1)
            ii = np.clip(np.floor((XX - tx0) / top.cell_mm).astype(np.int64), 0, top.nx - 1)
            jj = np.clip(np.floor((ty1 - YY) / top.cell_mm).astype(np.int64), 0, top.ny - 1)
            if tops[j] is None:
                tops[j] = _written(top)
            hit = inside & tops[j][jj, ii]
            if not hit.any():
                continue
            if covered is None:
                covered = np.zeros((low.ny, low.nx), dtype=bool)
            covered[j0:j1, i0:i1] |= hit
            by.append(top.name)
        if covered is None:
            continue
        for p in (low, getattr(low, "partner", None)):
            if p is None:
                continue
            if p.interleave != "tracks":
                raise ProjectError(f"Object {p.name} is partly covered by another picture, and its writing method can't leave out any cells. Drag one of them away a little.")
            p.mask = np.ascontiguousarray((np.ones((p.ny, p.nx), dtype=bool) if p.mask is None else p.mask) & ~covered)
            if getattr(p, "levels", None) is not None:
                p.levels[:, covered] = 0.0
        share = float(covered.mean())
        words = ", ".join(f"“{b}”" for b in by)
        note = notes.get(low.name)
        if isinstance(note, dict):
            note["covered"] = {"by": by, "share": round(share, 4)}
            note["source"] += f"; {100 * share:.0f}% covered by {words} above, where only the one above is written"
            if isinstance(note.get("partner"), dict):
                note["partner"]["covered"] = {"by": by, "share": round(share, 4)}


def preview(project, index, turn=0.0, tilt=0.0, size=240, built=None, lamp="led", white=None, cache=None, spin=0.0,
            *, ring=None):
    """What the two eyes see of object `index` at its design pose, the disc turned and tilted by some degrees.

    Returns {"left": (size, size, 3) uint8 sRGB, "right": ..., "white": the exposure used}. built: (picture,
    note) from an earlier build of the object, to skip building it again. white: the exposure (default: the
    object's own white at its design pose). cache: a dict for one unchanged project; viewing tables are
    shared, but each object remembers its own white. spin: the disc first turned that many
    degrees clockwise in its own plane (any angle: the cells written for such a turn, presets.turn90_cells); the
    pictures are shown upright all the same. ring: optional (inner, outer) radii in mm; outside pixels are black."""
    from .viewing import Response, carrier_key, facing_pose, plane_turned, quarter_turned, render_grid, xyz_to_srgb8
    pic, note = built if built is not None else _build_one(project, index)
    cache = {} if cache is None else cache
    layout = DiscLayout(with_partners([pic]))
    key = ("response", lamp, tuple(str(carrier_key(c)) for c in layout.carriers_used()))
    if key not in cache:
        cache[key] = Response(layout.carriers_used(), lamp, 0.01)
    resp = cache[key]
    d = preview_design(note)
    # an object drawn for another slot is looked at with the disc turned so that it sits there: the pose is
    # worked out for that slot, carried to where the object really is, and the pictures are turned upright
    k = int(d.get("quarter_turns", 0))
    if "aim_mm" in d:                                      # an object off the clock positions: the point its pose is made for
        x, y = d["aim_mm"]
    else:
        x, y = pic.center_mm
        for _ in range(k):
            x, y = y, -x
    pose = facing_pose((x, y), d["u_cyclopean"], d["eye_distance_mm"], lamp_side=d["lamp_side"],
                       lamp_distance=presets.lamp_mm_of(d))
    region = pic.bounds()
    step = (region[1] - region[0]) / size
    free = "turn_deg" in d                                 # turned by any angle: look along a grid turned with it
    if free:
        w, h = d["own_size_mm"]
        step = w / size
        a = np.radians(d["turn_deg"])
        lx = -w / 2 + (np.arange(size) + 0.5) * step
        ly = h / 2 - (np.arange(max(1, int(round(h / step)))) + 0.5) * step
        LX, LY = np.meshgrid(lx, ly)
        GX = pic.center_mm[0] + LX * np.cos(a) - LY * np.sin(a)
        GY = pic.center_mm[1] + LX * np.sin(a) + LY * np.cos(a)
    else:
        x0, _, y0, y1 = region
        ny = max(1, int(round((y1 - y0) / step)))
        GX, GY = np.meshgrid(x0 + (np.arange(size) + 0.5) * step, y1 - (np.arange(ny) + 0.5) * step)
    if ring is not None:
        radii = np.hypot(GX, GY)
        inside = (ring[0] <= radii) & (radii <= ring[1])
    blur = 0.06 if step < 0.12 else 0.0

    spin = float(spin) % 360.0                             # (the disc spun in its own plane, any angle)

    def eyes(q, spin_deg):
        if spin_deg:
            q = plane_turned(q, spin_deg)
        if free:
            q = plane_turned(q, d["turn_deg"])
        else:
            q = quarter_turned(q, k)
        seen = [render_grid(layout, resp, e, q.lamp, GX, GY, step, blur) for e in (q.eye_left, q.eye_right)]
        if ring is not None:
            for s in seen:
                s[~inside] = 0
        return [np.ascontiguousarray(np.rot90(s, -k)) for s in seen] if not free and k % 4 else seen

    nominal = None
    white_key = ("white", index, size, ring)
    if white_key not in cache:                             # (the object's own white is that of its design pose)
        design_seen = eyes(pose, 0.0)
        nominal = None if spin else design_seen
        values = np.stack(design_seen)[..., 1]
        if ring is not None:
            visible = np.rot90(inside, -k) if not free and k % 4 else inside
            values = values[:, visible] if visible.any() else np.zeros(1)
        cache[white_key] = float(np.percentile(values, 99.7))
    own = cache[white_key]
    white = own if white is None else white
    left, right = eyes(pose.turned(turn_deg=turn, tilt_deg=tilt), spin) if (turn or tilt) else (nominal or eyes(pose, spin))
    return {"left": xyz_to_srgb8(left, white), "right": xyz_to_srgb8(right, white), "white": white, "own_white": own}


def _build_one(project, index):
    pictures, notes = build(project, [index])
    return pictures[0], notes[project.names()[index]]


def preview_design(note):
    """The design the previews look from. An object with a colour figure layer is looked at from where that layer's
    colours are right; the place and the turn are the object's own."""
    d = note["design"]
    if isinstance(note.get("partner"), dict):
        p = note["partner"]["design"]
        d = {**d, **{k: p[k] for k in ("u_cyclopean", "eye_distance_mm", "lamp_side", "lamp_distance_mm") if k in p}}
    return d


def flat(pictures, notes):
    """(pictures, notes) with every figure layer as a picture and a note of its own, as the layout file lists them."""
    out = {}
    for name, note in notes.items():
        partner = note.get("partner")
        out[name] = {k: v for k, v in note.items() if k != "partner"}
        if isinstance(partner, dict):
            out[partner["name"]] = {k: v for k, v in partner.items() if k != "name"}
    return with_partners(pictures), out


OUTPUT_SUFFIXES = (".iso", "_layout.json", "_layout.md", "_cells.npz", "_design.png", "_disc.png",
                   "_holo.npz")                            # the frames of the stripe-free pass (only with "c_write" objects)


def output_files(out):
    """Every file an export to `out` writes."""
    stem = os.path.splitext(os.path.abspath(out))[0]
    return [stem + s for s in OUTPUT_SUFFIXES]


def export(project, out, preset=None, progress=None, jobs=0, dry_run=False, say=None, overwrite=False, log=None,
           views_cache=None, stage=None, *, validated_issues=None, on_picture=None, intermediate=False):
    """Write the ISO (unless dry_run), <name>_layout.json and the preview pictures.

    say, log: progress lines for the window and for the log (export.export_layout).
    views_cache: where 3D models' drawn views are kept between exports (default: VIEWS_CACHE_DIR next to the project).

    preset: (DiscPreset, text, stale) as calibration() returns it; default: the project's. Existing files are not
    replaced unless overwrite is set (an ISO and its layout files are the record of a disc).
    validated_issues: results of validate(project, cal, hints=False) for the same unchanged project.
    on_picture: see build(); the worker simulates the freshly read pictures instead of rebuilding them.
    intermediate: private mixed-disc input, without standalone layout files or fingerprints.
    Returns {"iso", "sha256", "layout", "issues", "seconds"}."""
    t0 = time.time()
    there = [p for p in output_files(out) if os.path.exists(p)]
    if there and not overwrite:
        raise ProjectError("Will not overwrite existing files: " + ", ".join(os.path.basename(p) for p in there) + ". Choose another output name, or explicitly ask to overwrite.")
    # a <name>_layout.md left by an earlier export would describe the old image
    old_md = os.path.splitext(os.path.abspath(out))[0] + "_layout.md"
    if overwrite and not dry_run and os.path.exists(old_md):
        os.remove(old_md)
    cal, text, stale = preset if preset is not None else calibration(project)
    issues = validate(project, cal, hints=False) if validated_issues is None else validated_issues
    bad = errors(issues)
    if bad:
        raise ProjectError("The project has errors, so the ISO can't be generated: " + "; ".join(f"{i['object'] or 'Project'}: {i['message']}" for i in bad))
    # what cannot be done without an NVIDIA card: a 3D model, steer the parity bytes (an object with stripe-free writing is written turn by
    # turn without one, export.export_layout)
    c_write = any(isinstance(o.get("model"), dict) for o in project.objects if isinstance(o, dict))
    steer = presets.writing_of(project.data.get("writing"))["steer_po"]
    if not dry_run and (c_write or steer):
        from . import gpu
        if gpu.card() is None:
            what = ", ".join(w for w, on in (("the project has a 3D model", c_write), ("the project steers the parity bytes", steer)) if on)
            said = (gpu.check().get("why") or "No usable NVIDIA graphics card was found.").rstrip(". ")      # (in words, not CuPy's English)
            raise ProjectError(f"{what}: generating the ISO needs an NVIDIA graphics card, which this "
                               f"computer can't use: {said}. Turn it off, or generate the ISO on a "
                               "computer with an NVIDIA graphics card.")
    from .frames import fresh_frames
    # what the window shows from the start: each object prepared,
    # the layout, then export_layout's own steps (Writing ISO, the pictures written stripe-free, the whole disc)
    names = project.names()
    prep = [f"Preparing \"{names[k]}\"" for k in range(len(project.objects))] + ["Laying out"]
    total = len(prep)
    if not dry_run:
        from . import gpu
        card = gpu.card() is not None
        holo = 0
        for k in range(len(project.objects)):
            res = project.resolved(k)
            if isinstance(res.get("model"), dict) or (card and presets.c_write_of(res) and presets.c_write_problem(res) is None):
                holo += 1
        w = presets.writing_of(project.data.get("writing"))
        total += 1 + holo + (1 if (w["steer_po"] or w["dark_bg"]) else 0)

    def prep_stage(i, fraction):
        if stage is not None:
            stage(f"Step {i + 1}/{total}: {prep[i]}", fraction)
    prep_stage(0, 0.0)
    with fresh_frames():                                   # what goes onto a disc is read from the files themselves
        pictures, notes = build(project, export=True, progress=prep_stage, on_picture=on_picture)
    prep_stage(len(prep) - 1, 0.0)
    extra = view_text = None
    if not intermediate:
        resolved = [project.resolved(k) for k in range(len(project.objects))]
        extra = {"project": {"file": os.path.basename(project.path) if project.path else None, "data": project.data},
                 "materials": [{"file": os.path.relpath(p, project.base).replace("\\", "/") if _same_drive(p, project.base) else p,
                                "sha256": file_sha256(p)} for p in project.materials()],
                 "issues": issues}
        view_text = presets.how_to_view(resolved, notes)
    pictures, notes = flat(pictures, notes)
    # 3D models' drawn views are kept next to the project for its next export
    if views_cache is None and project.path:
        views_cache = os.path.join(os.path.dirname(os.path.abspath(project.path)), VIEWS_CACHE_DIR)
    meta = export_layout(out, pictures, notes, cal, Spiral(cal), text, stale, t0, how_to_view=view_text,
                         extra=extra, progress=progress, jobs=jobs, dry_run=dry_run, say=say, log=log, hash_iso=not intermediate,
                         writing=presets.writing_of(project.data.get("writing")), views_cache=views_cache, stage=stage,
                         layout_md=False, steps_before=prep, intermediate=intermediate)
    # the objects written turn by turn after all (stripe-free writing without a graphics card), for the window to report
    tail = presets.FIGURE_NAME.format("")                  # "A·figure" is a layer of A
    skipped = sorted({name[:-len(tail)] if name.endswith(tail) else name for name, n in notes.items()
                      if isinstance(n, dict) and n.get("c_write_skipped")})
    return {"iso": None if dry_run else os.path.abspath(out), "sha256": meta.get("iso_sha256"), "layout": meta["layout_path"],
            "issues": issues, "seconds": time.time() - t0, "c_write_skipped": skipped}


def _same_drive(a, b):
    return os.path.splitdrive(os.path.abspath(a))[0].lower() == os.path.splitdrive(os.path.abspath(b))[0].lower()


def check(layout_path, mode="quick", out=None, iso=None, blocks=48, jobs=0):
    """Check an exported disc against its layout file (see check.py). mode "quick": sampled ECC blocks of the
    ISO through the whole recording chain; "full": that and the read-back of the whole ISO; "layout": the
    layout alone, no ISO. Returns (result, verdict) where verdict is {"ok": bool, "problems": [...]}."""
    from argparse import Namespace
    from . import check as checker
    if mode not in ("quick", "full", "layout"):
        raise ValueError("mode is 'quick', 'full' or 'layout'")
    out = out or os.path.join(os.path.dirname(os.path.abspath(layout_path)), os.path.basename(layout_path).replace("_layout.json", "") + "_check")
    result = checker.run(Namespace(layout=layout_path, iso=iso, no_iso=mode == "layout", out=out, blocks=blocks, lamp="led",
                                   skip_readback=mode != "full", jobs=jobs))
    return result, verdict(result)


def verdict(result):
    """Does a check result say the bytes and pits are as designed?"""
    problems = []
    for name, pic in result["pictures"].items():
        ch = pic["channel"]
        for key, what in (("transition_mismatch", "wrong number of transitions in code words"), ("rll_violations", "sync frames with run lengths outside 3T–11T"),
                          ("string_stretches_wrong", "byte-string pit sequence differs from the design"),
                          ("ambiguous_after_stretch", "filler after a byte string is ambiguous"),
                          ("unknown_state_before_stretch", "byte string starts from an unknown state"),
                          ("c_frames_differ", "Stripe-free sync frames not written exactly by the burner")):
            if ch.get(key):
                problems.append(f"Picture {name}: {what} ({ch[key]} places)")
        if ch.get("c_write") and not ch.get("c_frames_checked") and result.get("iso"):
            problems.append(f"Picture {name}: no stripe-free sync frames in the sampled blocks, so nothing was checked")
    wr = result.get("writing")
    if wr:
        for key, what in (("po_bytes_wrong", "Parity steering: the parity bytes didn't come out as intended"), ("frames_differ", "Dark-background or parity sync frames not written exactly"),
                          ("rll_violations", "Run lengths outside 3T–11T in blocks of the dark background or the parity bytes")):
            if wr.get(key):
                problems.append(f"{what}: {wr[key]} cases")
        if wr.get("steer_po") and not wr.get("po_bytes"):
            problems.append("Parity steering: no parity bytes were checked in the sampled blocks")
    rb = result.get("readback")
    if rb:
        differ = rb["differ_from_rule"] if rb.get("with_strings") else rb["differ_far_from_any_edge"]
        if differ:
            problems.append(f"Read back: {differ} bytes differ from the layout")
        if rb["outside_sectors_not_background"]:
            problems.append(f"Read back: {rb['outside_sectors_not_background']} non-background bytes outside the pictures")
        if rb.get("foreign_far_from_any_edge"):
            problems.append(f"Read back: {rb['foreign_far_from_any_edge']} bytes appear in another view's place")
    return {"ok": not problems, "problems": problems}


def sha256_of(data):
    return hashlib.sha256(data).hexdigest().upper()
