"""Classic CD-R: use DIS's cooked Mode 1 generator, never its audio/raw writer."""
import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image
from dis_classic.compose import Placement, collage_layers, compose_canvas, compose_collage
from dis_classic.raster import load_rgba


def run(request, preview):
    job = json.loads(request.read_text(encoding="utf-8-sig"))
    if job["media"] != "cd-r" or job["mode"] != "classic" or job["effect"] != "picture":
        raise ValueError("A Classic CD-R picture job is required.")
    layers = collage_layers(job["placement"], len(job["inputs"]))
    helper = Path(__file__).parent / "cd-runtime" / "CdPicture.exe"
    if not helper.is_file():
        raise ValueError("Missing CD generator. Restore the complete ZIP or run build-cd.ps1 from source.")
    g = job["geometry"]
    if g.get("twist_deg_per_mm", 0) or not g.get("linear_velocity_mm_s", 0) > 0:
        raise ValueError("CD-R requires a calibrated linear velocity and does not support radial twist.")
    out = Path(job["output_dir"]).resolve()
    name = job["name"]
    if not name or Path(name).name != name or name.endswith((".", " ")) or Path(name).is_reserved():
        raise ValueError("Invalid job name.")
    out.mkdir(parents=True, exist_ok=True)
    iso = out / (name + ".iso")
    meta = iso.with_suffix(".iso.json")
    sectors = g.get("usable_sectors", g["total_sectors"])
    if not preview and (iso.exists() or meta.exists() or shutil.disk_usage(out).free < sectors * 2048):
        raise ValueError("The output already exists or there is not enough space for the ISO.")
    with tempfile.TemporaryDirectory(prefix=".cd-", dir=out) as temp:
        stage = Path(temp)
        size = 1024 if preview else 8192
        rgba = (compose_collage(job["inputs"], layers, g["outer_mm"], size) if layers else
                compose_canvas(load_rgba(job["inputs"][0]), Placement.from_json(job["placement"]), g["outer_mm"], size))
        image = Image.fromarray(rgba)
        image.save(stage / "canvas.png", compress_level=1)  # lossless at any level; the helper reads it once
        image.thumbnail((600, 600))
        del rgba  # the full canvas is not kept in memory while the helper runs
        previews = out / (name + ".previews")
        previews.mkdir(exist_ok=True)
        image.save(previews / "target.png")
        subprocess.run([helper, "preview" if preview else "compute", request.resolve(), stage],
                       check=True, creationflags=subprocess.CREATE_NO_WINDOW)
        (stage / "simulated.png").replace(previews / "simulated.png")
        files = {k: str(previews / (k + ".png")) for k in ("target", "simulated")}
        if preview:
            return {"previews": files}
        staged = stage / "disc.iso"
        if staged.stat().st_size != sectors * 2048:
            raise ValueError("CD image length differs from the calibrated Mode 1 sector count.")
        with staged.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        data = {k: job[k] for k in ("geometry", "calibration", "media", "media_ids", "placement", "parameters")}
        if layers:
            data["inputs"] = job["inputs"]
        data.update(app_job={"format": "discimagerealholo-job", "version": 1, "mode": "classic", "effect": "picture",
                             "name": name, "engine": "classic", "engine_version": "DIS 1.5.0 CD Mode 1",
                             "created": datetime.now().astimezone().isoformat(timespec="seconds")},
                    cd_format="mode1-2048", image_sectors=sectors, size_bytes=sectors * 2048, sha256=digest,
                    dis=json.loads((stage / "disc.iso.json").read_text(encoding="utf-8-sig")),
                    previews={k: Path(v).relative_to(out).as_posix() for k, v in files.items()})
        tmp = stage / "job.json"
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        staged.replace(iso)
        tmp.replace(meta)
    return {"previews": files, "iso": str(iso), "sidecar": str(meta)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    try:
        print("@result " + json.dumps(run(args.job, args.preview)), flush=True)
    except Exception as exc:
        print("@error " + str(exc), flush=True)
        raise SystemExit(1)
