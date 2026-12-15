# SPDX-License-Identifier: GPL-3.0-or-later
# DiscImageRealHolo worker for DVD "classic pictures": a port of DiscImageStudio 1.5.0's DVD image
# generator (https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio, GPL-3.0-or-later). See NOTICE.md.
"""Classic picture worker (docs/JOB_FORMAT.md section 4, schema in WORKER.md).

    python classic_worker.py --describe
    python classic_worker.py --preview --job job.json [--stop-file PATH]
    python classic_worker.py --job job.json [--stop-file PATH]
    python classic_worker.py --shard spec.json            (internal: image writer process)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime  # noqa: E402

FORMAT = "discimagerealholo-job"
FORMAT_VERSION = 1
MODE = "classic"
EFFECT = "picture"
ENGINE = "classic"
DIS_PSN_OFFSET = 0x30000
_RELAUNCH_GUARD = "DISCLASSIC_NUMERICS_RELAUNCH"
_INVALID_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
PICTURE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp")


class JobError(Exception):
    """A problem the user can fix (reported with @error)."""


# ----------------------------------------------------------------------------- protocol
def _emit(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


_last_progress = [0.0, None]


def progress(fraction, text):
    """Emits at most about four progress lines per second (always when the text changes)."""
    now = time.monotonic()
    if text == _last_progress[1] and now - _last_progress[0] < 0.25 and fraction < 1.0:
        return
    _last_progress[0], _last_progress[1] = now, text
    _emit(f"@progress {max(0.0, min(1.0, fraction)):.4f} {text}")


def log(text):
    _emit(str(text))


def self_command():
    """How to start this script again (shard processes, numerics relaunch)."""
    script = os.path.abspath(__file__)
    if getattr(sys, "frozen", False):
        return [sys.executable, "--worker", script]
    return [sys.executable, script]


# ----------------------------------------------------------------------------- describe
def _param(name, type_, default, label, tooltip, unit=None, minimum=None, maximum=None, choices=None,
           advanced=False, dis=None, nullable=False):
    entry = {"name": name, "type": type_, "unit": unit, "default": default, "label": label, "tooltip": tooltip,
             "advanced": advanced}
    if minimum is not None:
        entry["min"] = minimum
    if maximum is not None:
        entry["max"] = maximum
    if choices is not None:
        entry["choices"] = list(choices)
    if nullable:
        entry["nullable"] = True
    if dis:
        entry["dis"] = dis
    return entry


def describe():
    from dis_classic import ENGINE_VERSION, UPSTREAM_URL, UPSTREAM_VERSION
    from dis_classic.compose import BACKGROUNDS, FITS, GENERATION_CANVAS_PX, MAX_CANVAS_PX, MIN_CANVAS_PX
    from dis_classic.compose import PREVIEW_CANVAS_PX
    placement = [
        _param("fit", "choice", "contain", "Fit",
               "How the picture is sized before scale, rotation and offsets. contain: the whole picture fits "
               "in the circle of the written area (its longer side spans the diameter, as on DIS's Design "
               "page). cover: the shorter side spans the diameter, so the picture fills the written area and "
               "the ends of its longer side are cut off. direct: the file goes to the writer unchanged, like "
               "DIS's command-line generator (centred, shorter side = diameter); the other placement fields "
               "must keep their defaults.", choices=FITS, dis="DesignLayerViewModel.LoadImage / DvdImageRequest"),
        _param("scale", "float", 1.0, "Scale", "Scales the picture about its centre (DIS layer Scale).",
               unit="factor", minimum=0.01, maximum=100.0, dis="DesignLayer.Scale"),
        _param("rotation_deg", "float", 0.0, "Rotation",
               "Rotates the picture clockwise about its centre, as seen on the data side.", unit="deg",
               minimum=-360.0, maximum=360.0, dis="DesignLayer.RotationDeg"),
        _param("offset_x_mm", "float", 0.0, "Offset X",
               "Moves the picture centre to the right of the disc centre (data-side view).", unit="mm",
               minimum=-120.0, maximum=120.0, dis="DesignLayer.TranslateXMm"),
        _param("offset_y_mm", "float", 0.0, "Offset Y",
               "Moves the picture centre up from the disc centre (data-side view). DIS's TranslateYMm points "
               "down; this field points up (offset_y_mm = -TranslateYMm).", unit="mm", minimum=-120.0,
               maximum=120.0, dis="-DesignLayer.TranslateYMm"),
        _param("background", "choice", "transparent", "Background",
               "What fills the written area outside the picture. transparent: DIS's seeded pseudo-random "
               "bytes (looks like an ordinary recorded disc); white or black: the bright or dark texture.",
               choices=BACKGROUNDS),
        _param("canvas_px", "int", GENERATION_CANVAS_PX, "Canvas size",
               "Side of the square design canvas that spans the written area (DIS uses 8192 for the image "
               f"and 2048 for its live preview). --preview uses at most {PREVIEW_CANVAS_PX}.", unit="px",
               minimum=MIN_CANVAS_PX, maximum=MAX_CANVAS_PX, advanced=True, dis="RingImageQuality.GenerationSize"),
        _param("start_angle_deg", "float", 0.0, "Track start angle",
               "Where the track (LBA 0) starts in the picture: degrees counter-clockwise from 3 o'clock in "
               "the data-side view (DIS StartAngleDegrees). The burner decides where a real disc starts, so "
               "this only rotates the burned picture clockwise relative to the start of the track.", unit="deg",
               minimum=-360.0, maximum=360.0, advanced=True, dis="DvdStreamingOptions.StartAngleDegrees"),
    ]
    parameters = [
        _param("dither_strength", "float", 0.75, "Dithering",
               "Mixes the dark and bright DVD textures to render grey levels: each codeword compares its "
               "grey with a threshold shifted by a pseudo-random phase of +-strength/2 x 255. 0 = hard "
               "black/white split at mid-grey, 1 = full mixing (DIS Tone panel, default 0.75).",
               unit="fraction", minimum=0.0, maximum=1.0, dis="ToneProfile.DitherStrength"),
        _param("brightness", "float", 0.0, "Brightness",
               "Adds this many grey levels (of 255) before the textures are chosen (DIS Tone panel).",
               unit="gray levels", minimum=-64.0, maximum=64.0, dis="ToneProfile.Brightness"),
        _param("srgb_linearization", "bool", False, "sRGB linearization (gamma)",
               "May improve the visibility of the disc artwork. Decodes sRGB grey to linear light before the "
               "texture mix.", dis="ToneProfile.SrgbLinearization"),
        _param("read_compatibility", "bool", False, "DVD read compatibility (experimental)",
               "May improve readback on some drives. Texture and contrast may change. (periodic-9b-16-v1)",
               dis="DvdStreamingOptions.ReadCompatibility"),
        _param("usable_sectors", "int", None, "Usable sectors",
               "Limits output length without changing the geometry represented by the total sector count. "
               "Leave empty to use geometry.usable_sectors, else the whole disc (total_sectors rounded down to "
               "a multiple of 16, as DIS's measured presets). DIS's fallback for presets without usableSectors "
               "is total - 608 rounded down to a multiple of 16. Must be positive, not exceed total sectors, "
               "and be a multiple of 16.",
               unit="sectors", minimum=16, nullable=True, dis="DvdStreamingOptions.UsableSectors"),
        _param("capacity_sectors", "int", None, "Medium capacity",
               "Writable sectors of the blank medium, as reported by the drive. When lower than usable_sectors, "
               "the image is cut to min(usable_sectors, capacity_sectors) rounded down to 16 without rescaling "
               "the picture, as DIS does when it burns (StreamBurnCapacity): the ISO is then an exact prefix of "
               "the uncut one. Leave empty to write usable_sectors.", unit="sectors", minimum=16, nullable=True,
               advanced=True, dis="StreamBurnCapacity.Resolve + SourceImageOuterRadiusMm"),
        _param("luminance_threshold", "int", 128, "Luminance threshold",
               "Mid-grey of the texture decision (not exposed by DIS's app).", unit="gray level", minimum=0,
               maximum=255, advanced=True, dis="ImageMappingOptions.LuminanceThreshold"),
        _param("alpha_threshold", "int", 1, "Alpha threshold",
               "Pixels with lower alpha are not drawn and keep the pseudo-random filler (not exposed by "
               "DIS's app).", unit="alpha", minimum=1, maximum=255, advanced=True,
               dis="ImageMappingOptions.AlphaThreshold"),
        _param("random_seed", "int", 1, "Filler seed",
               "Seed of the pseudo-random filler bytes outside the picture (not exposed by DIS's app).",
               minimum=-2147483648, maximum=2147483647, advanced=True, dis="DvdStreamingOptions.RandomSeed"),
        _param("preview_size", "int", 512, "Preview size", "Side of the preview PNGs.", unit="px", minimum=64,
               maximum=8192, dis="DvdTonePreview size"),
        _param("preview_samples_per_sector", "int", 8, "Preview samples per sector",
               "Samples per sector of the simulated preview (DvdTonePreview).", minimum=1, maximum=4096,
               advanced=True, dis="DvdTonePreview samplesPerSector"),
        _param("save_composite", "bool", False, "Save composite",
               "Also write <name>.composite.png, the exact raster the image was generated from.", advanced=True),
        _param("workers", "int", None, "Worker processes",
               "Processes that generate the image (empty = number of CPU cores).", minimum=1, maximum=64,
               nullable=True, advanced=True),
    ]
    geometry = [
        {"name": "id", "type": "str", "dis": "DvdDiscPreset.Id"},
        {"name": "inner_mm", "type": "float", "unit": "mm", "dis": "innerRadiusMm",
         "meaning": "radius of LBA 0 (start of the spiral)"},
        {"name": "outer_mm", "type": "float", "unit": "mm", "dis": "outerRadiusMm",
         "meaning": "radius at the end of total_sectors"},
        {"name": "total_sectors", "type": "int", "dis": "totalSectors",
         "meaning": "sectors from inner_mm to outer_mm"},
        {"name": "usable_sectors", "type": "int", "default": None, "optional": True, "dis": "usableSectors",
         "meaning": "default length of the image (multiple of 16); empty = total_sectors rounded down to 16"},
        {"name": "channel_bit_nm", "type": "float", "unit": "nm", "default": 133.3, "dis": "channelBitLengthNm"},
        {"name": "pitch_linear", "type": "float", "default": 0.0, "dis": "pitchLinear"},
        {"name": "pitch_quadratic", "type": "float", "default": 0.0, "dis": "pitchQuadratic"},
        {"name": "pitch_cubic", "type": "float", "default": 0.0, "dis": "pitchCubic",
         "meaning": "relative track pitch p(x) = p0 (1 + a x + b x^2 + c x^3), x = (r - inner)/(outer - inner)"},
        {"name": "psn_offset", "type": "int", "default": DIS_PSN_OFFSET, "dis": None,
         "meaning": "physical sector number of LBA 0; DIS fixes 0x30000 (196608), other values are rejected"},
        {"name": "twist_deg_per_mm", "type": "float", "default": 0.0, "dis": None,
         "meaning": "no DIS equivalent; non-zero values are ignored with a warning"},
    ]
    return {
        "format": "discimagerealholo-worker-describe", "version": 1,
        "engine": ENGINE, "engine_version": ENGINE_VERSION, "mode": MODE, "effects": [EFFECT],
        "media": ["dvd-r"],
        "upstream": {"project": "DiscImageStudio", "version": UPSTREAM_VERSION, "url": UPSTREAM_URL,
                     "license": "GPL-3.0-or-later"},
        "commands": {
            "describe": ["--describe"],
            "preview": ["--preview", "--job", "<job.json>"],
            "compute": ["--job", "<job.json>"],
            "stop_file": "--stop-file <path> is accepted; there is no partial result, so it cancels",
        },
        "inputs": [{"name": "picture", "min": 1, "max": None, "extensions": list(PICTURE_EXTENSIONS),
                    "description": "One picture or an ordered collage with placement.layers. Colour is reduced to Rec. 709 luminance; alpha below "
                                   "alpha_threshold is not drawn. The first frame is used; no colour "
                                   "management or EXIF rotation (as DIS)."}],
        "placement": {
            "fields": placement,
            "conventions": {
                "units": "millimetres and degrees",
                "view": "data side (the recorded side, from which the picture is seen; for DVD-R the side "
                        "opposite the label)",
                "frame": "origin at the disc centre, x to the right, y up",
                "rotation": "rotation_deg turns the picture clockwise about its own centre",
                "start_angle": "start_angle_deg is DIS's StartAngleDegrees: the polar angle of LBA 0, "
                               "counter-clockwise from 3 o'clock (clockwise from 12 o'clock = 90 - "
                               "start_angle_deg)",
                "track": "the spiral starts at LBA 0 on inner_mm and runs clockwise (in this view) outward",
                "written_annulus": "inner_mm .. r_out, r_out = radius after image_sectors sectors "
                                   "(= outer_mm when image_sectors = total_sectors)",
                "canvas": "a square canvas spans -r_canvas..r_canvas in x and y (DIS CanvasOuterRadiusMm), "
                          "r_canvas = radius after usable_sectors (= r_out unless capacity_sectors cuts the "
                          "image), at "
                          "canvas_px pixels; the picture is fitted to that square, then scaled, rotated and "
                          "moved; only the part over the written annulus is recorded",
                "direct_fit": "the file itself spans the square -r_canvas..r_canvas with its shorter side "
                              "(pixel centres at the edges, DIS RasterImage.SampleDisc)",
            },
        },
        "parameters": parameters,
        "geometry": {"fields": geometry,
                     "note": "only the job's geometry is used (no DIS preset files)"},
        "outputs": {
            "compute": ["<name>.iso", "<name>.iso.json",
                        "<name>.previews/target.png", "<name>.previews/layout.png",
                        "<name>.previews/simulated.png", "<name>.composite.png (save_composite)"],
            "preview": ["target.png", "layout.png", "simulated.png"],
            "previews": {
                "target": "the fitted picture over the written area (frame +-r_out; outside the annulus "
                          "at 25 % opacity)",
                "layout": "the whole 120 mm disc: hub, written annulus (blue), geometry outer radius "
                          "(orange), the picture, LBA 0 (red line) and the track direction (red arrow)",
                "simulated": "DIS DvdTonePreview: expected look of the burned disc (frame +-r_out; ignores "
                             "start_angle_deg, as DIS)",
            },
        },
    }


# ----------------------------------------------------------------------------- job parsing
def _number(data, key, default, where, integer=False, allow_none=False):
    value = data.get(key, default)
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise JobError(f"{where}.{key} must be a number.")
    if not math.isfinite(float(value)):
        raise JobError(f"{where}.{key} must be finite.")
    if integer:
        if float(value) != int(value):
            raise JobError(f"{where}.{key} must be an integer.")
        return int(value)
    return float(value)


def _flag(data, key, default, where):
    value = data.get(key, default)
    if not isinstance(value, bool):
        raise JobError(f"{where}.{key} must be true or false.")
    return value


def load_job(path):
    try:
        with open(path, encoding="utf-8-sig") as handle:
            job = json.load(handle)
    except OSError as error:
        raise JobError(f"Cannot read the job file: {error}") from error
    except ValueError as error:
        raise JobError(f"The job file is not valid JSON: {error}") from error
    if not isinstance(job, dict):
        raise JobError("The job file must contain a JSON object.")
    return job


class Job:
    """A validated classic job."""

    def __init__(self, job, job_path=None):
        from dis_classic.compose import Placement, collage_layers
        from dis_classic.tone import ToneProfile
        from dis_classic.writer import DvdStreamingOptions

        self.raw = job
        self.warnings = []
        mode = job.get("mode", MODE)
        if mode != MODE:
            raise JobError(f'This worker computes mode "classic", not "{mode}".')
        effect = job.get("effect", EFFECT)
        if effect != EFFECT:
            raise JobError(f'Unknown classic effect "{effect}" (only "picture").')
        self.media = job.get("media", "dvd-r")
        if self.media == "cd-r":
            raise JobError("CD-R classic images are not supported by this engine yet (DVD-R only).")
        if self.media != "dvd-r":
            raise JobError(f'Unsupported media "{self.media}" (dvd-r only).')
        media_ids = job.get("media_ids", [])
        if isinstance(media_ids, str):
            media_ids = [media_ids] if media_ids else []
        if not isinstance(media_ids, list) or not all(isinstance(m, str) for m in media_ids):
            raise JobError("media_ids must be a list of strings.")
        self.media_ids = media_ids

        inputs = job.get("inputs")
        if isinstance(inputs, str):
            inputs = [inputs]
        if not isinstance(inputs, list) or not inputs or not all(isinstance(p, str) and p for p in inputs):
            raise JobError("inputs must list one or more picture paths.")
        base = os.path.dirname(os.path.abspath(job_path)) if job_path else os.getcwd()
        self.pictures = [os.path.abspath(os.path.join(base, p)) for p in inputs]
        for picture in self.pictures:
            if not os.path.isfile(picture):
                raise JobError(f"The picture does not exist: {picture}")

        output_dir = job.get("output_dir")
        if not isinstance(output_dir, str) or not output_dir.strip():
            raise JobError("output_dir is required.")
        self.output_dir = os.path.abspath(output_dir if os.path.isabs(output_dir) else os.path.join(base, output_dir))
        name = job.get("name")
        if (not isinstance(name, str) or not name.strip() or _INVALID_NAME.search(name)
                or name != name.strip() or name.endswith(".") or len(name) > 120):
            raise JobError('name must be a usable file name (no \\ / : * ? " < > |, no leading or trailing '
                           'spaces or dots, at most 120 characters).')
        self.name = name

        # Geometry -> DIS preset fields.
        geometry = job.get("geometry")
        if not isinstance(geometry, dict):
            raise JobError("geometry is required.")
        where = "geometry"
        self.geometry = {
            "id": geometry.get("id"),
            "inner_mm": _number(geometry, "inner_mm", None, where),
            "outer_mm": _number(geometry, "outer_mm", None, where),
            "total_sectors": _number(geometry, "total_sectors", None, where, integer=True),
            "channel_bit_nm": _number(geometry, "channel_bit_nm", 133.3, where),
            "pitch_linear": _number(geometry, "pitch_linear", 0.0, where),
            "pitch_quadratic": _number(geometry, "pitch_quadratic", 0.0, where),
            "pitch_cubic": _number(geometry, "pitch_cubic", 0.0, where),
            "psn_offset": _number(geometry, "psn_offset", DIS_PSN_OFFSET, where, integer=True),
            "twist_deg_per_mm": _number(geometry, "twist_deg_per_mm", 0.0, where),
        }
        if geometry.get("usable_sectors") is not None:
            self.geometry["usable_sectors"] = _number(geometry, "usable_sectors", None, where, integer=True)
        geometry_usable = self.geometry.get("usable_sectors")
        if self.geometry["psn_offset"] != DIS_PSN_OFFSET:
            raise JobError(f"geometry.psn_offset must be {DIS_PSN_OFFSET} (0x30000); DIS's DVD scrambler "
                           "assumes the standard data zone start.")
        if self.geometry["twist_deg_per_mm"] != 0.0:
            self.warnings.append("geometry.twist_deg_per_mm has no equivalent in DiscImageStudio's generator "
                                 "and is ignored.")
        self.calibration = job.get("calibration") or self.geometry["id"]

        params = job.get("parameters") or {}
        if not isinstance(params, dict):
            raise JobError("parameters must be an object.")
        where = "parameters"
        total = self.geometry["total_sectors"]
        usable = _number(params, "usable_sectors", None, where, integer=True, allow_none=True)
        self.usable_requested = usable
        if usable is None:
            usable = geometry_usable
        if usable is None:
            usable = total // 16 * 16
        if usable <= 0 or usable > total or usable % 16:
            raise JobError("Usable sectors must be positive, not exceed total sectors, and be a multiple of 16.")
        capacity = _number(params, "capacity_sectors", None, where, integer=True, allow_none=True)
        image_sectors = usable
        if capacity is not None:
            # StreamBurnCapacity.Resolve: both inputs already exclude reserved sectors.
            if capacity <= 0:
                raise JobError("parameters.capacity_sectors must be positive (the medium has no available sectors).")
            image_sectors = min(usable, capacity)
            image_sectors -= image_sectors % 16
            if image_sectors == 0:
                raise JobError("The medium has no complete recording block available.")
        self.params = {
            "dither_strength": _number(params, "dither_strength", 0.75, where),
            "brightness": _number(params, "brightness", 0.0, where),
            "srgb_linearization": _flag(params, "srgb_linearization", False, where),
            "read_compatibility": _flag(params, "read_compatibility", False, where),
            "usable_sectors": usable,
            "capacity_sectors": capacity,
            "luminance_threshold": _number(params, "luminance_threshold", 128, where, integer=True),
            "alpha_threshold": _number(params, "alpha_threshold", 1, where, integer=True),
            "random_seed": _number(params, "random_seed", 1, where, integer=True),
            "preview_size": _number(params, "preview_size", 512, where, integer=True),
            "preview_samples_per_sector": _number(params, "preview_samples_per_sector", 8, where, integer=True),
            "save_composite": _flag(params, "save_composite", False, where),
            "workers": _number(params, "workers", None, where, integer=True, allow_none=True),
        }
        p = self.params
        if not 64 <= p["preview_size"] <= 8192:
            raise JobError("parameters.preview_size must be 64..8192.")
        if not 1 <= p["preview_samples_per_sector"] <= 4096:
            raise JobError("parameters.preview_samples_per_sector must be 1..4096.")
        if p["workers"] is not None and not 1 <= p["workers"] <= 64:
            raise JobError("parameters.workers must be 1..64.")
        try:
            placement_data = job.get("placement") or {}
            if not isinstance(placement_data, dict):
                raise ValueError("placement must be an object.")
            self.layers = collage_layers(placement_data, len(inputs))
            unknown = sorted(set(placement_data) - set(Placement.__dataclass_fields__) - {"layers"})
            if unknown:
                self.warnings.append("Unknown placement fields ignored: " + ", ".join(unknown))
            self.placement = Placement.from_json(placement_data)
            tone = ToneProfile(p["dither_strength"], 2, p["brightness"], p["srgb_linearization"])
            make = lambda sectors, source_radius=None: DvdStreamingOptions(  # noqa: E731
                total_sectors=total, inner_radius_mm=self.geometry["inner_mm"],
                outer_radius_mm=self.geometry["outer_mm"], channel_bit_length_nm=self.geometry["channel_bit_nm"],
                start_angle_degrees=self.placement.start_angle_deg,
                luminance_threshold=p["luminance_threshold"], alpha_threshold=p["alpha_threshold"],
                random_seed=p["random_seed"], pitch_linear=self.geometry["pitch_linear"],
                pitch_quadratic=self.geometry["pitch_quadratic"], pitch_cubic=self.geometry["pitch_cubic"],
                tone=tone, read_compatibility=p["read_compatibility"], usable_sectors=sectors,
                source_image_outer_radius_mm=source_radius)
            self.options = make(usable)
            self.options.validate()
            if image_sectors < usable:
                # Cut without rescaling: keep sampling the picture at the usable_sectors radius.
                self.options = make(image_sectors, self.options.sampling_image_outer_radius_mm)
                self.options.validate()
            if "placement_radius_mm" in params and self.layers is None:
                from dataclasses import replace
                radius = _number(params, "placement_radius_mm", None, where)
                self.placement = replace(self.placement, scale=self.placement.scale * radius / self.canvas_radius_mm)
                self.placement.validate()
        except (ValueError, TypeError) as error:
            raise JobError(str(error)) from error

    @property
    def canvas_radius_mm(self):
        return self.options.sampling_image_outer_radius_mm

    def raster(self, canvas_px=None):
        from dis_classic.compose import compose, compose_collage
        from dis_classic.raster import RasterImage
        try:
            if self.layers:
                return RasterImage(compose_collage(self.pictures, self.layers, self.canvas_radius_mm,
                                                   canvas_px or self.placement.canvas_px))
            return compose(self.pictures[0], self.placement, self.canvas_radius_mm, canvas_px)
        except (OSError, ValueError) as error:
            raise JobError(f"Cannot use the picture: {error}") from error

    def placement_json(self):
        data = self.placement.to_json()
        if self.layers:
            data["layers"] = self.layers
        data["frame"] = ("data-side view, mm from the disc centre, x right, y up; rotation_deg clockwise; "
                         "start_angle_deg counter-clockwise from 3 o'clock (DIS)")
        data["canvas_radius_mm"] = self.canvas_radius_mm
        data["written_annulus_mm"] = [self.options.inner_radius_mm, self.options.output_outer_radius_mm]
        return data

    def parameters_json(self):
        data = dict(self.params)
        data["usable_sectors_requested"] = self.usable_requested
        data["image_sectors"] = self.options.output_sectors
        data["tone_levels"] = 2
        return data


def _stop_checker(stop_file):
    if not stop_file:
        return None
    return lambda: os.path.exists(stop_file)


def _file_sha256(path):
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def _render_previews(job, image, folder, prefix, report, should_stop, base, span):
    """Writes target/layout/simulated PNGs; returns their absolute paths."""
    from dis_classic import preview
    size = job.params["preview_size"]
    paths = {key: os.path.join(folder, f"{prefix}{key}.png") for key in ("target", "layout", "simulated")}
    report(base, "Drawing the layout")
    preview.save_png(preview.render_target(image, job.options, size), paths["target"])
    preview.save_png(preview.render_layout(image, job.options, size), paths["layout"])
    simulated = preview.render_simulated(
        image, job.options, size, job.params["preview_samples_per_sector"],
        progress=lambda f, t: report(base + span * (0.1 + 0.9 * f), "Simulating the burned disc"),
        should_stop=should_stop)
    preview.save_png(simulated, paths["simulated"])
    return paths


# ----------------------------------------------------------------------------- commands
def run_preview(job_path, stop_file):
    from dis_classic.compose import PREVIEW_CANVAS_PX
    job = Job(load_job(job_path), job_path)
    for warning in job.warnings:
        log("Warning: " + warning)
    should_stop = _stop_checker(stop_file)
    os.makedirs(job.output_dir, exist_ok=True)
    progress(0.0, "Placing the picture")
    image = job.raster(min(job.placement.canvas_px, PREVIEW_CANVAS_PX))
    paths = _render_previews(job, image, job.output_dir, "", progress, should_stop, 0.1, 0.9)
    progress(1.0, "Done")
    _emit("@result " + json.dumps({"previews": paths, "output_dir": job.output_dir,
                                   "image_sectors": job.options.output_sectors,
                                   "written_annulus_mm": [job.options.inner_radius_mm,
                                                          job.options.output_outer_radius_mm],
                                   "warnings": job.warnings}))
    return 0


def _remove(path):
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def run_job(job_path, stop_file, argv):
    from dis_classic import ENGINE_VERSION, UPSTREAM_URL, UPSTREAM_VERSION, numerics
    from dis_classic.parallel import write_image
    from dis_classic.preview import save_png
    from dis_classic.writer import dis_metadata

    started = time.perf_counter()
    job = Job(load_job(job_path), job_path)
    for warning in job.warnings:
        log("Warning: " + warning)
    should_stop = _stop_checker(stop_file)

    progress(0.0, "Checking numerics")
    check = numerics.check_libm_consistency()
    if not check["consistent"]:
        features = numerics.wide_simd_features()
        if features and not os.environ.get("NPY_DISABLE_CPU_FEATURES") and not os.environ.get(_RELAUNCH_GUARD):
            log("numpy's SIMD maths differ from the C runtime on this CPU; restarting with "
                f"NPY_DISABLE_CPU_FEATURES={' '.join(features)}")
            env = dict(os.environ, NPY_DISABLE_CPU_FEATURES=" ".join(features), **{_RELAUNCH_GUARD: "1"})
            return subprocess.call(self_command() + list(argv), env=env)
        job.warnings.append("numpy's cos/sin/asinh differ from the C runtime on this CPU; a few bytes may "
                            "differ from DiscImageStudio's output.")
        log("Warning: " + job.warnings[-1])

    os.makedirs(job.output_dir, exist_ok=True)
    iso_path = os.path.join(job.output_dir, job.name + ".iso")
    sidecar_path = iso_path + ".json"
    preview_folder_name = job.name + ".previews"
    preview_folder = os.path.join(job.output_dir, preview_folder_name)
    composite_path = os.path.join(job.output_dir, job.name + ".composite.png")
    # A stale sidecar must never describe the new image.
    _remove(sidecar_path)
    _remove(iso_path)
    os.makedirs(preview_folder, exist_ok=True)

    progress(0.01, "Placing the picture")
    image = job.raster()
    if job.params["save_composite"]:
        if job.placement.fit == "direct":
            log("save_composite: fit is direct, the picture file itself is the raster.")
        else:
            save_png(image.rgba, composite_path)
    sources = [{"path": p, "sha256": _file_sha256(p)} for p in job.pictures]

    previews = _render_previews(job, image, preview_folder, "", progress, should_stop, 0.03, 0.05)

    workers = job.params["workers"]
    child = self_command() + ["--shard"]
    result = write_image(image, job.options, iso_path,
                         progress=lambda f, t: progress(0.08 + 0.91 * f, t), should_stop=should_stop,
                         workers=workers, child_command=child)

    progress(0.995, "Writing the sidecar")
    created = datetime.now().astimezone().isoformat(timespec="seconds")
    relative_previews = {k: f"{preview_folder_name}/{os.path.basename(v)}" for k, v in previews.items()}
    sidecar = {
        "app_job": {"format": FORMAT, "version": FORMAT_VERSION, "mode": MODE, "effect": EFFECT,
                    "engine": ENGINE, "engine_version": ENGINE_VERSION, "created": created, "name": job.name},
        "media": job.media,
        "media_ids": job.media_ids,
        "calibration": job.calibration,
        "geometry": job.geometry,
        "size_bytes": result.size_bytes,
        "image_sectors": result.sectors,
        "sha256": result.sha256,
        "previews": relative_previews,
        "placement": job.placement_json(),
        "parameters": job.parameters_json(),
        "inputs": job.pictures,
        "source": {**({"layers": sources} if job.layers else sources[0]), "raster_px": [image.width, image.height]},
        "composite": (os.path.basename(composite_path)
                      if job.params["save_composite"] and job.placement.fit != "direct" else None),
        "warnings": job.warnings,
        "numerics": check,
        "upstream": {"project": "DiscImageStudio", "version": UPSTREAM_VERSION, "url": UPSTREAM_URL,
                     "license": "GPL-3.0-or-later"},
        "timing": {"seconds": round(time.perf_counter() - started, 3),
                   "image_seconds": round(result.elapsed_seconds, 3), "workers": result.workers},
        "dis": dis_metadata(job.options, None if job.layers else job.pictures[0], iso_path, result),
    }
    temporary = sidecar_path + ".part"
    with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(sidecar, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(temporary, sidecar_path)
    progress(1.0, "Done")
    absolute_previews = {k: os.path.abspath(v) for k, v in previews.items()}
    _emit("@result " + json.dumps({"iso": os.path.abspath(iso_path), "sidecar": os.path.abspath(sidecar_path),
                                   "previews": absolute_previews, "sha256": result.sha256,
                                   "size_bytes": result.size_bytes, "image_sectors": result.sectors,
                                   "seconds": sidecar["timing"]["seconds"], "warnings": job.warnings}))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--shard":
        from dis_classic.parallel import shard_main
        return shard_main(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser(description="DVD classic picture worker (DiscImageStudio 1.5.0 port)")
    parser.add_argument("--describe", action="store_true", help="print the options as JSON")
    parser.add_argument("--preview", action="store_true", help="write preview PNGs only")
    parser.add_argument("--job", help="job JSON file")
    parser.add_argument("--stop-file", help="cancel when this file appears")
    args = parser.parse_args(argv)
    try:
        if args.describe:
            json.dump(describe(), sys.stdout, indent=2)
            sys.stdout.write("\n")
            sys.stdout.flush()
            return 0
        if not args.job:
            raise JobError("--job <job.json> is required (or --describe).")
        if args.preview:
            return run_preview(args.job, args.stop_file)
        return run_job(args.job, args.stop_file, argv)
    except JobError as error:
        _emit(f"@error {error}")
        return 2
    except Exception as error:  # noqa: BLE001
        from dis_classic.writer import StopRequested
        if isinstance(error, StopRequested):
            _emit("@error Stopped before the image was finished; nothing was written.")
            return 3
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        message = str(error).replace("\n", " ") or type(error).__name__
        _emit(f"@error {type(error).__name__}: {message}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
