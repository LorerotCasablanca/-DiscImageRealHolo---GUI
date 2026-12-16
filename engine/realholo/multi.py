"""Several holograms on one disc: patches computed on their own, each designed at 12 o'clock in its own frame and
written at its angle (Design.angle_deg), put together into one image.

    make_cube_hologram.py --no-iso --angle A --out DIR     one patch: save_part() leaves in DIR its frames
                                                           (frames.npy), their bytes (frame_bytes.npy) and patch.json
    compose(iso_path, [load_part(DIR), ...], preset)       the image: the dark filler everywhere, every patch's frames
                                                           in their sectors, the PO parity steered around all of them,
                                                           the sidecar with one entry per patch ("patches")

No two saved patches may share a sync frame. With priority enabled the first patch claims a frame before any
lower-priority patch pairs its points with frames. Each hologram is seen as a single one is: turn the disc until it
is at 12 o'clock. A hologram half a turn away from the one being looked at sends its conjugate image towards the
eyes (faint, inverted in depth); one a quarter of a turn away diffracts up and down and is not seen.
"""
import json
import os
import shutil
import time
from dataclasses import dataclass

import numpy as np

from dvdgrating.geometry import Spiral, preset_to_meta
from dvdgrating.holo import rows
from dvdgrating.holo.channel import FRAMES_PER_SECTOR

from . import iso
from .config import Design, clock
from .media import medium_of

PATCH_META, FRAME_NUMBERS, FRAME_BYTES = "patch.json", "frames.npy", "frame_bytes.npy"
FRAMES_PER_BLOCK = 16 * FRAMES_PER_SECTOR


def save_part(folder, eng, data, history, extra=None):
    """What compose() needs of a patch computed without an image: its frames, their bytes and its description."""
    np.save(os.path.join(folder, FRAME_NUMBERS), eng.f)
    np.save(os.path.join(folder, FRAME_BYTES), np.asarray(data))
    meta = {"format": "realholo patch (one hologram of a disc, without its image)",
            "geometry": preset_to_meta(eng.preset), "frame_numbers": FRAME_NUMBERS, "frame_bytes": FRAME_BYTES}
    meta.update(iso.patch_meta(eng, history))
    meta.update(extra or {})
    meta["angle_deg"] = float(eng.design.angle_deg)
    meta["clipped_frames"] = eng.clipped_frames
    with open(os.path.join(folder, PATCH_META), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return meta


@dataclass
class Part:
    """One patch of the disc: its sync frames (sorted disc frame numbers), their bytes (F, 91) and its patch.json."""
    folder: str
    label: str
    meta: dict
    f: np.ndarray
    data: np.ndarray

    @property
    def design(self):
        return Design.from_json(self.meta["design"])

    @property
    def angle_deg(self):
        return float(self.design.angle_deg)

    @property
    def box(self):
        return tuple(float(v) for v in self.meta["box_canvas_mm"])

    @property
    def r_max(self):
        return float(self.meta["r_range_mm"][1])


def load_part(folder, label=None):
    """The patch make_cube_hologram.py --no-iso left in folder (its bytes stay on disk until they are written)."""
    with open(os.path.join(folder, PATCH_META), encoding="utf-8") as fh:
        meta = json.load(fh)
    f = np.load(os.path.join(folder, meta.get("frame_numbers", FRAME_NUMBERS))).astype(np.int64)
    data = np.load(os.path.join(folder, meta.get("frame_bytes", FRAME_BYTES)), mmap_mode="r")
    if data.shape != (f.size, 91):
        raise ValueError(f"{folder}: {f.size} frames but bytes of shape {data.shape}")
    if f.size > 1 and not np.all(np.diff(f) > 0):
        order = np.argsort(f, kind="stable")
        f, data = f[order], np.asarray(data)[order]
    label = label or meta.get("label") or os.path.basename(os.path.normpath(folder))
    return Part(folder=os.path.abspath(folder), label=label, meta=meta, f=f, data=data)


def claim_frames(owner, frames, number):
    """First row wins. Return a mask in patch order and the number of frames already held by each earlier row."""
    if not 1 <= number <= 255:
        raise ValueError("at most 255 holograms on one disc")
    previous = owner[frames]
    keep = previous == 0
    owner[frames[keep]] = number
    shared = {i: int(n) for i, n in enumerate(np.bincount(previous[~keep])) if i and n}
    return keep, shared


def clashes(parts, n_frames):
    """[(i, j, shared sync frames)] for every two patches i < j that would write the same frames."""
    if len(parts) > 255:
        raise ValueError("at most 255 holograms on one disc")
    owner = np.zeros(int(n_frames), dtype=np.uint8)
    out = []
    for j, p in enumerate(parts):
        f = p.f[p.f < n_frames]
        prev = owner[f]
        hit = prev[prev > 0]
        if hit.size:
            out += [(i - 1, j, int(n)) for i, n in enumerate(np.bincount(hit)) if i and n]
        owner[f] = j + 1
    return out


def check(parts, preset):
    """Raise ValueError naming the holograms that overlap on the disc."""
    if not parts:
        raise ValueError("no hologram to write")
    if len({p.meta.get("geometry", {}).get("id") for p in parts}) > 1:
        raise ValueError("the holograms were computed for different calibrations")
    bad = clashes(parts, preset.total_sectors * FRAMES_PER_SECTOR)
    if bad:
        text = "; ".join(f"“{parts[i].label}” ({clock(parts[i].angle_deg)}) and “{parts[j].label}” "
                         f"({clock(parts[j].angle_deg)}) share {n:,} sync frames" for i, j, n in bad)
        raise ValueError(f"Holograms overlap on the disc: {text}. Make them smaller or move them further apart.")


def sectors(parts, preset, spiral, extra_mm=0.5):
    """Sectors of the image: up to the farthest patch's last frame and radius (iso.sectors_for), whole ECC blocks."""
    return max(iso.sectors_for(p.f.max(), p.r_max, preset, spiral, extra_mm) for p in parts)


def write_iso(path, parts, preset, total, say=print, progress=None):
    """The image: the dark filler everywhere, every patch's frames with their bytes (read from disk in order)."""
    t0 = time.time()
    psn_off = preset.psn_offset
    src = [(p.f // FRAMES_PER_SECTOR, p.f % FRAMES_PER_SECTOR, p.data) for p in parts]
    with open(path, "wb") as fh:
        for s0 in range(0, total, iso.SECTORS_PER_WRITE):
            s1 = min(total, s0 + iso.SECTORS_PER_WRITE)
            buf = iso.background(psn_off, s0, s1)
            for lba, kind, by in src:
                i0, i1 = np.searchsorted(lba, [s0, s1])
                if i1 > i0:
                    iso.put_frames(buf, s0, psn_off, lba[i0:i1], kind[i0:i1], by[i0:i1])
            fh.write(buf.tobytes())
            if progress is not None:
                progress(s1, total)
    say(f"image {path}: {total} sectors, {len(parts)} holograms ({os.path.getsize(path) / 2**30:.2f} GiB), "
        f"{time.time() - t0:.0f} s")
    return total


def po_plan(parts, preset, spiral, total):
    """rows.plan with every patch's box in its own frame."""
    return rows.plan([p.box for p in parts], preset, spiral, total, theta_ref=[p.design.theta_ref for p in parts])


def steer_iso(path, parts, preset, spiral, total, say=print, progress=None):
    """PO steering of every ECC block any patch touches: the free rows away from all the patches, the PO frames
    inside them steered to their searched bytes."""
    plan = po_plan(parts, preset, spiral, total)
    fs, bs = [], []
    for p in parts:
        sel = p.f % FRAMES_PER_SECTOR >= 24
        fs.append(p.f[sel])
        bs.append(np.asarray(p.data[np.flatnonzero(sel)]))
    po_f, po_b = np.concatenate(fs), np.concatenate(bs)
    o = np.argsort(po_f, kind="stable")
    blocks = np.unique(np.concatenate([np.unique(p.f // FRAMES_PER_BLOCK) for p in parts]))
    return iso.steer_file(path, plan, po_f[o], po_b[o], blocks, preset.psn_offset, say, progress=progress)


def write_sidecar(path, parts, preset, total, extra=None, base=None):
    """The image's sidecar: the disc's fields, the sums, and one entry per patch (its patch.json, its folder
    relative to base, where it is on the disc)."""
    medium = medium_of(extra)
    base = base or os.path.dirname(os.path.abspath(path))
    entries = []
    for p in parts:
        e = {k: v for k, v in p.meta.items() if k not in ("format", "geometry", "frame_numbers", "frame_bytes")}
        e.update({"label": p.label, "folder": os.path.relpath(p.folder, base).replace(os.sep, "/"),
                  "angle_deg": p.angle_deg, "clock": clock(p.angle_deg)})
        entries.append(e)
    text = "; ".join(f"at {e['clock']}: {e.get('target_text') or e['label']}" for e in entries)
    meta = {
        "kind": f"realholo laser holograms, {len(parts)} on one disc ({medium.label}, binary-amplitude, horizontal "
                "parallax only, EFMPlus-safe bytes)",
        "media": medium.id,
        "sector_information": medium.sector_information,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "geometry": preset_to_meta(preset),
        "sectors": int(total),
        "target_kind": "multi",
        "target_text": f"{len(parts)} holograms ({text})",
        "patch_lba": [min(e["patch_lba"][0] for e in entries), max(e["patch_lba"][1] for e in entries)],
        "frames": int(sum(e["frames"] for e in entries)),
        "points": int(sum(e.get("points", 0) for e in entries)),
        "pairs": int(sum(e.get("pairs", 0) for e in entries)),
        "background": "dark filler 80 A0 5B (scrambled domain), unlit bytes inside lit frames 0xA5",
        "patches": entries,
    }
    if extra:
        meta.update(extra)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return meta


def compose(iso_path, parts, preset, extra=None, sidecar=None, say=print, stage=None):
    """Write the image of several patches, steer it, hash it and write its sidecar (iso_path + '.json', or sidecar).
    stage(name, text, part): progress of the steps image, steer, hash. Returns the sidecar's contents."""
    def at(name, text, part=0.0):
        if stage is not None:
            stage(name, text, part)
    check(parts, preset)
    spiral = Spiral(preset)
    total = sectors(parts, preset, spiral)
    folder = os.path.dirname(os.path.abspath(iso_path))
    free = shutil.disk_usage(folder).free
    if free < total * 2048 + (64 << 20):
        raise OSError(f"Not enough free space in {folder}: {total * 2048:,} bytes needed, {free:,} available.")
    at("image", f"Writing the disc image ({len(parts)} holograms)")
    write_iso(iso_path, parts, preset, total, say=say,
              progress=lambda done, n: at("image", f"Writing the disc image: {done:,} / {n:,} sectors", done / n))
    at("steer", "Steering the PO parity of the image")
    extra = dict(extra or {})
    extra["po_steering"] = steer_iso(iso_path, parts, preset, spiral, total, say=say,
                                     progress=lambda done, n: at("steer", "Steering the PO parity of the image",
                                                                 done / n))
    say("hashing the image ...")
    extra["sha256"] = iso.file_sha256(iso_path, progress=lambda done, n: at(
        "hash", f"Checking the image (SHA-256): {done / 1e9:.2f} / {n / 1e9:.2f} GB", done / n))
    meta = write_sidecar(sidecar or iso_path + ".json", parts, preset, total, extra,
                         base=os.path.dirname(os.path.abspath(iso_path)))
    say(f"sha256 {extra['sha256']}")
    return meta
