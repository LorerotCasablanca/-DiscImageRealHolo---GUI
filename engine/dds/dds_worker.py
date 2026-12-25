"""Adapt DDS pictures to the GUI job/preview protocol. No hardware access."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile

from PIL import Image, ImageDraw


EFFECTS = {"lenticular": {"stereo": (2, 2), "animation": (2, 255), "flip": (2, 2)},
           "color": {"color": (1, 6), "colorflip": (2, 2)}}


def edited_inputs(inputs, transforms, temp):
    if not isinstance(transforms, list) or len(transforms) != len(inputs):
        raise ValueError("Expected one transform for each input image.")
    result = []
    for index, (path, spec) in enumerate(zip(inputs, transforms)):
        if not isinstance(spec, dict):
            raise ValueError(f"Invalid transform for input {index + 1}.")
        angle = spec.get("rotation_deg", 0)
        flip_h, flip_v = spec.get("flip_h", False), spec.get("flip_v", False)
        if angle not in (0, 90, 180, 270) or type(flip_h) is not bool or type(flip_v) is not bool:
            raise ValueError(f"Invalid transform for input {index + 1}.")
        if not (angle or flip_h or flip_v):
            result.append(path)
            continue
        out = Path(temp) / f"frame-{index}.png"
        with Image.open(path) as source:
            frame = source.convert("RGBA")
        if flip_h:
            frame = frame.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if flip_v:
            frame = frame.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if angle:
            frame = frame.rotate(-angle, expand=True)
        frame.save(out)
        result.append(str(out))
    return result


def run(job, preview=False, validate=False):
    with ExitStack() as cleanup:
        return _run(job, preview, validate, cleanup)


def picture_object(job, folder, name, temporary, cleanup):
    mode, effect = job["mode"], job["effect"]
    if effect not in EFFECTS.get(mode, {}):
        raise ValueError(f"Unsupported DDS effect: {mode} / {effect}.")
    inputs = job["inputs"]
    lo, hi = EFFECTS[mode][effect]
    if not isinstance(inputs, list) or not lo <= len(inputs) <= hi:
        raise ValueError(f"{effect} needs {lo} to {hi} input images, in viewing order.")
    pos, params = job["placement"], job["parameters"]
    cell = params["cell_mm"]
    if not (0.025 <= cell <= 0.25 and all(math.isfinite(pos[k]) for k in
            ("x_mm", "y_mm", "width_mm", "height_mm", "rotation_deg"))
            and pos["width_mm"] > 0 and pos["height_mm"] > 0):
        raise ValueError("Invalid cell size or picture placement.")
    if "input_transforms" in job:
        if temporary:
            source_dir = cleanup.enter_context(tempfile.TemporaryDirectory(prefix="discholo-frames-"))
        else:
            folder.mkdir(parents=True, exist_ok=True)
            # The exported layout records and hashes its source materials.
            source_dir = tempfile.mkdtemp(prefix=f"{name}.frames-", dir=folder)
            cleanup.callback(shutil.rmtree, source_dir)
        inputs = edited_inputs(inputs, job["input_transforms"], source_dir)
    obj = {"preset": effect, "center_mm": [pos["x_mm"], pos["y_mm"]],
           "size_mm": [pos["width_mm"], pos["height_mm"]], "cell_mm": cell,
           "arrow_deg": (270 - pos["rotation_deg"]) % 360}
    if effect == "stereo":
        obj["left"], obj["right"] = inputs
    elif effect in ("colorflip", "flip"):
        obj["a"], obj["b"] = inputs
    else:
        obj["frames"] = inputs
    return obj


def _run(job, preview, validate, cleanup):
    from dvdgrating import project as pj
    from dvdgrating.geometry import DiscPreset

    if job["media"] != "dvd-r":
        raise ValueError("This worker needs a DVD-R calibration.")
    geom = dict(job["geometry"])
    if geom.pop("twist_deg_per_mm", 0) != 0:
        raise ValueError("DDS cannot apply a radial twist correction. Select a compatible calibration.")
    if geom.pop("usable_sectors", geom["total_sectors"]) < geom["total_sectors"]:
        raise ValueError("This DDS engine writes the full disc; the profile limits usable sectors.")
    cal = DiscPreset(**geom)
    if not (0 < cal.inner_mm < cal.outer_mm <= 60 and cal.total_sectors > 0 and cal.total_sectors % 16 == 0):
        raise ValueError("The DVD geometry must describe a recordable ring and complete ECC blocks.")
    name = job["name"]
    if not re.fullmatch(r"[\w ()+.-]+", name) or name.endswith((".", " ")) or Path(name).is_reserved():
        raise ValueError("Invalid job name.")
    folder = Path(job["output_dir"]).resolve()
    mixed = "pictures" in job
    pictures = job["pictures"] if mixed else [job]
    objects = [picture_object(item, folder, name, preview or validate or mixed, cleanup) for item in pictures]
    project = pj.Project({"version": 1, "objects": objects, "calibration": geom})
    issues = pj.validate(project, cal, hints=False)
    if pj.errors(issues):
        raise ValueError("; ".join(i["message"] for i in pj.errors(issues)))
    for issue in issues:
        print(issue["message"], flush=True)
    result = {}
    if mixed:
        places = [pj.Place(obj) for obj in objects]
        for i, place in enumerate(places):
            for j in range(i):
                if place.overlaps(places[j]):
                    raise ValueError(f"DDS pictures {j+1} and {i+1} overlap. Move or shrink one of them.")
        result["boxes"] = [p.bounds() for p in places]
    if validate:
        return {**result, "issues": issues}
    folder.mkdir(parents=True, exist_ok=True)
    iso = folder / (name + ".iso")
    sidecar = iso.with_suffix(".iso.json")
    if not preview and (iso.exists() or sidecar.exists()):
        raise ValueError("Output already exists. Choose a new job name.")
    if not preview and shutil.disk_usage(folder).free < cal.total_sectors * 2048:
        raise ValueError("Not enough free disk space for the disc image.")
    previews = folder / (name + ".previews")
    previews.mkdir(exist_ok=True)
    simulated = previews / "simulated.png"
    result["previews"] = {"simulated": str(simulated)}
    pairs = []
    cache = {}

    def simulate(i, built=None):
        item = pictures[i]
        params = item["parameters"]
        eyes = pj.preview(project, i, turn=params.get("turn_deg", 0), tilt=params.get("tilt_deg", 0), size=320,
                          built=built, cache=cache, ring=(cal.inner_mm, cal.outer_mm))
        left, right = (Image.fromarray(eyes[key]) for key in ("left", "right"))
        top = 24 if mixed else 0
        pair = Image.new("RGB", (left.width + right.width, top + left.height))
        if mixed:
            ImageDraw.Draw(pair).text((6, 5), f"{i+1}. {item['effect']} / {len(item['inputs'])} images - left | right")
        pair.paste(left, (0, top)); pair.paste(right, (left.width, top))
        pairs.append(pair)
        if len(pairs) == len(pictures):
            if len(pairs) == 1:
                pair.save(simulated)
            else:
                sheet = Image.new("RGB", (max(p.width for p in pairs), sum(p.height for p in pairs)))
                y = 0
                for row in pairs:
                    sheet.paste(row, (0, y))
                    y += row.height
                sheet.save(simulated)
            pairs.clear()
            cache.clear()

    if preview:
        for i in range(len(pictures)):
            print(f"@progress {i / len(pictures):.3f} Simulating picture {i+1} of {len(pictures)}", flush=True)
            simulate(i)
        return result

    def stage(text, fraction):
        match = re.match(r"Step (\d+)/(\d+)", text)
        done = (int(match[1]) - 1 + fraction) / int(match[2]) if match else fraction
        print(f"@progress {0.99 * done:.3f} {text}", flush=True)

    with tempfile.TemporaryDirectory(prefix=".dds-", dir=folder) as temp:
        stage_iso = Path(temp) / iso.name
        exported = pj.export(project, str(stage_iso), preset=(cal, job["calibration"], False), stage=stage,
                             validated_issues=issues, on_picture=simulate, intermediate=mixed)
        size = stage_iso.stat().st_size
        digest = exported["sha256"]
        if size != cal.total_sectors * 2048 or (not mixed and not re.fullmatch(r"[a-fA-F0-9]{64}", digest or "")):
            raise ValueError("The DDS export did not produce the expected full disc image and checksum.")
        if mixed:
            # Private intermediate for the mixed worker. Never publish a burnable sidecar for this image.
            stage_iso.replace(iso)
            return {**result, "iso": str(iso)}
        for key, suffix in (("layout", "_disc.png"), ("target", "_design.png")):
            path = previews / (key + ".png")
            (Path(temp) / (name + suffix)).replace(path)
            result["previews"][key] = str(path)
        metadata = {k: job[k] for k in ("geometry", "calibration", "media", "media_ids", "placement", "parameters")}
        if "input_transforms" in job:
            metadata["input_transforms"] = job["input_transforms"]
        metadata.update(app_job={"format": "discimagerealholo-job", "version": 1, "mode": job["mode"],
                                 "effect": job["effect"], "name": name, "engine": "dds", "engine_version": "d17a172",
                                 "created": datetime.now().astimezone().isoformat(timespec="seconds")},
                        sha256=digest, image_sectors=size // 2048, size_bytes=size,
                        previews={k: Path(v).relative_to(folder).as_posix() for k, v in result["previews"].items()})
        staged_sidecar = Path(temp) / sidecar.name
        staged_sidecar.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        for source in Path(temp).glob(name + "_*"):
            source.replace(folder / source.name)
        stage_iso.replace(iso)
        staged_sidecar.replace(sidecar)
    cleanup.pop_all()
    return {**result, "iso": str(iso), "sidecar": str(sidecar)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    for cmd in ("preview", "validate", "describe"):
        group.add_argument("--" + cmd, action="store_true")
    parser.add_argument("--job", type=Path)
    args = parser.parse_args()
    if args.describe:
        print(json.dumps({"engine": "dds", "media": ["dvd-r"], "input_counts": EFFECTS}))
        return 0
    if not args.job:
        parser.error("--job is required")
    try:
        cache = Path(os.environ.get("DISCHOLO_USER_DIR") or Path(os.environ["LOCALAPPDATA"]) / "DiscImageRealHolo")
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["DDS_STRINGS_CACHE"] = str(cache / "string_carriers.json")
        from dvdgrating import viewing
        viewing.PSD_FILE = str(cache / "random_data_psd.npz")
        result = run(json.loads(args.job.read_text(encoding="utf-8-sig")), args.preview, args.validate)
        print("@result " + json.dumps(result), flush=True)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print("@error " + str(exc).replace("\n", " "), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
