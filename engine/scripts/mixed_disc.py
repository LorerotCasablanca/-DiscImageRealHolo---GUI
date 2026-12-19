"""Prepare Classic and white-light pictures for realholo.multi, in one calibrated DVD coordinate system."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from PIL import Image, ImageChops, ImageDraw

from dvdgrating.geometry import preset_to_meta
from realholo import multi
from realholo.config import clock
from realholo.report import LAYOUT_WIDTH_MM


def run_dds(job, action, progress):
    # DDS and RealHolo ship different packages called dvdgrating. Never mix their imports.
    script = Path(__file__).resolve().parents[1] / "dds" / "dds_worker.py"
    request = Path(job["output_dir"]) / "pictures.json"
    request.write_text(json.dumps(job), encoding="utf-8")
    cmd = [sys.executable, "--worker" if getattr(sys, "frozen", False) else "-u", str(script), "--job", str(request)]
    if action:
        cmd.append(action)
    env = dict(os.environ, DISCHOLO_SYS_PATH=str(script.parent), PYTHONIOENCODING="utf-8")
    result = error = None
    with subprocess.Popen(cmd, cwd=script.parent, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
        for line in proc.stdout:
            if line.startswith("@progress "):
                _, fraction, text = line.strip().split(" ", 2)
                progress(float(fraction), text)
            elif line.startswith("@result "):
                result = json.loads(line[8:])
            elif line.startswith("@error "):
                error = line[7:].strip()
            else:
                print(line, end="", flush=True)
    if proc.returncode or error or not result:
        raise ValueError(error or f"DDS did not finish (exit code {proc.returncode}). See the log.")
    return result


def check_boxes(boxes, preset):
    for i, (x0, x1, y0, y1) in enumerate(boxes):
        near = math.hypot(max(0, x0, -x1), max(0, y0, -y1))
        far = math.hypot(max(abs(x0), abs(x1)), max(abs(y0), abs(y1)))
        if not (x0 < x1 and y0 < y1 and near < preset.outer_mm and far > preset.inner_mm):
            raise ValueError(f"Picture {i+1}: its recording box does not intersect the writable ring.")
        for j, (a, b, c, d) in enumerate(boxes[:i]):
            if x0 < b and x1 > a and y0 < d and y1 > c:
                raise ValueError(f"Recording boxes of pictures {j+1} and {i+1} overlap. Move or resize one.")


class MixedDisc:
    def __init__(self, req, preset, stack, progress):
        cal = req["calibration"]
        if (cal["media"] != "dvd-r" or cal.get("twist_deg_per_mm") or preset.twist_deg_per_mm
                or cal["preset"].get("usableSectors", preset.total_sectors) < preset.total_sectors
                or preset.total_sectors % 16):
            raise ValueError("Mixed discs require a full DVD-R calibration without radial twist.")
        self.items = req["pictures"]
        self.stack, self.progress = stack, progress
        self.out = Path(req["out"]).resolve()
        self.simulated = Path(req["name"] + ".previews") / "pictures.png"
        self.dds = [p for p in self.items if p["mode"] != "classic"]
        photos = [p for p in self.items if p["mode"] == "classic"]
        boxes, classic = [], None
        if self.dds:
            temp = stack.enter_context(tempfile.TemporaryDirectory(prefix=".pictures-", dir=self.out))
            self.job = {"geometry": preset_to_meta(preset), "calibration": cal["id"], "media": cal["media"],
                        "output_dir": temp, "name": "base", "pictures": self.dds}
            result = run_dds(self.job, "--preview" if req.get("preview") else "--validate",
                             lambda f, text: progress(0.35 * f, text))
            boxes = result["boxes"]
            if req.get("preview"):
                self.copy_preview(result)
        if photos:
            from mixed_picture import MixedPicture
            from types import SimpleNamespace
            if any(p["parameters"] != photos[0]["parameters"] or len(p["inputs"]) != 1 for p in photos):
                raise ValueError("Use the same Classic tone settings for all photos on the mixed disc.")
            layers = [dict(p["placement"], file=p["inputs"][0]) for p in photos]
            classic = MixedPicture({"photos": layers, "tone": photos[0]["parameters"]},
                                   SimpleNamespace(preset=preset), None, reserve_patch=False,
                                   **({"canvas_px": 1024} if req.get("preview") else {}))
            boxes = sorted_boxes(self.items, boxes, classic.bounds)
        check_boxes(boxes, preset)
        self.layer = multi.Pictures(preset, boxes)
        self.layer.classic = classic

    def copy_preview(self, result):
        path = self.out / self.simulated
        path.parent.mkdir(exist_ok=True)
        shutil.copyfile(result["previews"]["simulated"], path)

    def prepare(self, start, end):
        if self.dds:
            result = run_dds(self.job, "", lambda f, text: self.progress(start + f * (end - start), text))
            self.layer.dds = self.stack.enter_context(open(result["iso"], "rb"))
            self.copy_preview(result)

    def draw(self, path, previews):
        with Image.open(path) as image:
            image = image.convert("RGB")
        scale = image.width / LAYOUT_WIDTH_MM
        layer = Image.new("RGBA", image.size)
        for item in self.items:
            p = item["placement"]
            x, y = p["x_mm"], p["y_mm"]
            angle = p["rotation_deg"]
            with Image.open(item["inputs"][0]) as src:
                pic = src.convert("RGBA")
            edits = item.get("input_transforms", [p])[0]
            if edits.get("flip_h"):
                pic = pic.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if edits.get("flip_v"):
                pic = pic.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            if "input_transforms" in item:
                pic = pic.rotate(-edits["rotation_deg"], expand=True)
            pic = pic.resize((max(1, round(p["width_mm"] * scale)), max(1, round(p["height_mm"] * scale))))
            pic = pic.rotate(-angle, expand=True)
            layer.alpha_composite(pic, (round((image.width - pic.width) / 2 + scale * x),
                                        round((image.height - pic.height) / 2 - scale * y)))
        mask = Image.new("L", image.size)
        ring = ImageDraw.Draw(mask)
        for radius, fill in ((self.layer.preset.outer_mm, 255), (self.layer.preset.inner_mm, 0)):
            r = radius * scale
            cx, cy = image.width / 2, image.height / 2
            ring.ellipse((cx-r, cy-r, cx+r, cy+r), fill=fill)
        image.paste(layer, mask=ImageChops.multiply(mask, layer.getchannel("A")))
        draw = ImageDraw.Draw(image)
        for i, (item, box) in enumerate(zip(self.items, self.layer.boxes), 1):
            x, y = (item["placement"][k] for k in ("x_mm", "y_mm"))
            x0, _, y0, _ = box
            draw.text((image.width / 2 + x0 * scale, image.height / 2 - y0 * scale),
                      f"{i}. {item['effect']} {clock(math.degrees(math.atan2(x, y)))}", fill="white")
        image.save(path)
        if self.dds:
            previews["simulated"] = str(self.simulated)


def sorted_boxes(items, dds, photos):
    groups = {True: iter(photos), False: iter(dds)}
    return [next(groups[item["mode"] == "classic"]) for item in items]
