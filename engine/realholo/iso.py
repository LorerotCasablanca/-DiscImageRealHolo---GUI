"""The disc image: dark filler everywhere, the hologram's frames in their sectors.

The image has no file system (as Disc Diffraction Studio's): user data only, LBA 0 at the inner radius, written up
to a little past the outer edge of the patch and rounded to whole ECC blocks (the burner adds lead-in and
lead-out). Every byte is chosen in the scrambled domain Q (what reaches the modulator) and stored as
P = Q XOR mask(PSN), so that the burner's scrambler gives Q back.
"""
import functools
import hashlib
import json
import os
import time

import numpy as np

from dvdgrating import dvd_chain as dc
from dvdgrating.geometry import preset_to_meta
from dvdgrating.holo.channel import FRAMES_PER_SECTOR, PAYLOAD_OF

from .engine import dark_sector_q
from .media import medium_of

SECTORS_PER_WRITE = 16384                    # 32 MiB per write


def sectors_for(f_max, r_max, preset, spiral, extra_mm=0.5):
    """Sectors of an image whose last frame is f_max, written to extra_mm past r_max, whole ECC blocks."""
    last = int(f_max) // FRAMES_PER_SECTOR + 1
    r_end = min(float(r_max) + extra_mm, preset.outer_mm)
    last = max(last, int(np.ceil(spiral.lba_at_radius(r_end))))
    last = min(last, preset.total_sectors)
    return int(-(-last // 16) * 16)


def sectors_needed(eng, extra_mm=0.5):
    """Sectors of the image: the patch's last frame plus extra_mm of radius, whole ECC blocks."""
    return sectors_for(eng.f.max(), np.max(eng.r), eng.preset, eng.spiral, extra_mm)


@functools.lru_cache(maxsize=1)
def _background_table():
    bgq = dark_sector_q()
    table = np.stack([bgq ^ dc.SCRAMBLER_MASKS[k] for k in range(16)])          # by (psn >> 4) & 15
    table.setflags(write=False)
    return table


def background(psn_off, s0, s1):
    """(s1 - s0, 2048) payload of dark sectors s0..s1 (P domain: the dark filler XOR the scrambler's mask)."""
    psn = np.arange(s0, s1, dtype=np.int64) + psn_off
    return _background_table()[(psn >> 4) & 0xF]


def put_frames(buf, s0, psn_off, lba_f, kind, by):
    """Write frames (their sector lba_f in buf's sectors from s0, kind 0..25, searched bytes by (n, 91), Q domain)
    into buf (n_sectors, 2048), P domain."""
    if lba_f.size == 0:
        return
    pay = PAYLOAD_OF[kind]
    ok = pay >= 0
    rows = np.broadcast_to((lba_f - s0)[:, None], pay.shape)[ok]
    cols = pay[ok]
    m = dc.SCRAMBLER_MASKS[((rows + s0 + psn_off) >> 4) & 0xF, cols]
    buf[rows, cols] = np.asarray(by)[ok] ^ m


def write_iso(path, eng, frame_bytes, extra_mm=0.5, say=print, picture=None, progress=None):
    t0 = time.time()
    psn_off = eng.preset.psn_offset
    total = sectors_needed(eng, extra_mm)
    if picture is not None:
        total = picture.output_sectors(eng, total)
    order = np.argsort(eng.f, kind="stable")
    f = eng.f[order]
    by = np.asarray(frame_bytes)[order]
    lba_f = f // FRAMES_PER_SECTOR
    kind = f % FRAMES_PER_SECTOR
    with open(path, "wb") as fh:
        for s0 in range(0, total, SECTORS_PER_WRITE):
            s1 = min(total, s0 + SECTORS_PER_WRITE)
            buf = background(psn_off, s0, s1)
            if picture is not None:
                picture.paint(buf, s0, eng)
            i0, i1 = np.searchsorted(lba_f, [s0, s1])
            if i1 > i0:
                put_frames(buf, s0, psn_off, lba_f[i0:i1], kind[i0:i1], by[i0:i1])
            fh.write(buf.tobytes())
            if progress is not None:
                progress(s1, total)
    size = os.path.getsize(path)
    say(f"image {path}: {total} sectors ({size / 2**30:.2f} GiB), {time.time() - t0:.0f} s")
    return total


def po_plan(eng, total_sectors):
    """dvdgrating.holo.rows.plan for the patch: per ECC block 16 data rows per half at least 1 mm from the patch."""
    from dvdgrating.holo import rows
    return rows.plan([eng.box], eng.preset, eng.spiral, total_sectors, theta_ref=getattr(eng, "theta_ref", 0.0))


def steer_blocks(q, blocks, plan, po_f, po_b):
    """PO steering of whole ECC blocks (Disc Diffraction Studio's po.solve): q (B, 16, 2048) scrambled payload of
    blocks (B,), changed in place in the plan's free rows so that the recorder's PO rows come out as the dark filler,
    or, for the PO frames of the patch, as their searched bytes (po_f sorted frame numbers, po_b (n, 91))."""
    import cupy as cp
    from dvdgrating.holo import po
    from dvdgrating.holo.cprime import FILLER
    from .engine import DARK_PLAN
    B = blocks.size
    T = np.full((B, 16, 172), FILLER, dtype=np.uint8)
    for h in (0, 1):
        fr = blocks.astype(np.int64)[:, None] * 416 + np.arange(16)[None, :] * FRAMES_PER_SECTOR + 24 + h
        if h == 0:
            T[:, :, 15:91] = DARK_PLAN[24, 15:91]
        else:
            T[:, :, 91:168] = DARK_PLAN[25, 0:77]
        if po_f.size:
            i = np.clip(np.searchsorted(po_f, fr.ravel()), 0, po_f.size - 1)
            hit = (po_f[i] == fr.ravel()).reshape(B, 16)
            got = po_b[i].reshape(B, 16, 91)
            if h == 0:
                T[:, :, 0:91] = np.where(hit[:, :, None], got, T[:, :, 0:91])
            else:
                T[:, :, 91:168] = np.where(hit[:, :, None], got[:, :, 0:77], T[:, :, 91:168])
    T[:, :, 12:15] = FILLER
    fr = np.zeros((B, 16, 2064), dtype=np.uint8)
    fr[:, :, 12:2060] = q
    d = cp.asarray(fr.reshape(B, 192, 172))
    po.solve(d, cp.asarray(T), plan["free"][blocks], plan["want"][blocks], plan["m"][blocks])
    q[:] = cp.asnumpy(d).reshape(B, 16, 2064)[:, :, 12:2060]
    return T


def po_frames(eng, frame_bytes):
    """The patch's PO frames (sorted) and their searched bytes."""
    sel = eng.kind >= 24
    f = eng.f[sel]
    o = np.argsort(f, kind="stable")
    return f[o], np.asarray(frame_bytes)[sel][o]


def steer_iso(path, eng, frame_bytes, total_sectors, say=print, chunk=512, progress=None):
    """PO steering of every ECC block the patch touches, in the image file."""
    plan = po_plan(eng, total_sectors)
    po_f, po_b = po_frames(eng, frame_bytes)
    return steer_file(path, plan, po_f, po_b, np.unique(eng.f // 416), eng.preset.psn_offset, say, chunk, progress)


def steer_file(path, plan, po_f, po_b, blocks, psn_off, say=print, chunk=512, progress=None):
    """PO steering of the ECC blocks `blocks` (sorted) of the image file, with the plan and the PO frames' bytes."""
    t0 = time.time()
    mm = np.memmap(path, dtype=np.uint8, mode="r+")
    try:
        for a in range(0, blocks.size, chunk):
            blk = blocks[a:a + chunk]
            masks = dc.SCRAMBLER_MASKS[((blk * 16 + psn_off) >> 4) & 0xF][:, None, :]
            q = np.stack([np.array(mm[int(k) * 16 * 2048:(int(k) + 1) * 16 * 2048]) for k in blk]).reshape(-1, 16, 2048)
            q ^= masks
            steer_blocks(q, blk, plan, po_f, po_b)
            q ^= masks
            for i, k in enumerate(blk):
                mm[int(k) * 16 * 2048:(int(k) + 1) * 16 * 2048] = q[i].reshape(-1)
            if progress is not None:
                progress(min(a + chunk, blocks.size), blocks.size)
    finally:
        mm.flush()
        del mm
    st = plan["stats"]
    short = int((plan["m"][blocks] < 16).sum())
    say(f"PO steering: {blocks.size} ECC blocks, {short} halves short of free rows, {time.time() - t0:.0f} s")
    return {"steered_blocks": int(blocks.size), "halves_short": short, "plan": st}


def file_sha256(path, chunk=1 << 24, progress=None):
    """Hex SHA-256 of a file; progress(done_bytes, total_bytes), if supplied, after every chunk."""
    h = hashlib.sha256()
    total, done = os.path.getsize(path), 0
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
            done += len(b)
            if progress is not None:
                progress(done, total)
    return h.hexdigest()


def patch_meta(eng, history):
    """The sidecar's fields that describe the patch itself (the composer of several patches keeps one per patch)."""
    return {
        "design": eng.design.to_json(),
        "box_canvas_mm": [round(v, 4) for v in eng.box],
        "patch_lba": [int(eng.f.min() // FRAMES_PER_SECTOR), int(eng.f.max() // FRAMES_PER_SECTOR)],
        "r_range_mm": [round(float(np.min(eng.r)), 4), round(float(np.max(eng.r)), 4)],
        "frames": int(eng.F),
        "points": int(eng.n_points),
        "pairs": int(eng.n_pairs),
        "s_full": eng.s_full,
        "gs_history": history,
    }


def write_sidecar(path, eng, total_sectors, history, extra=None):
    medium = medium_of(extra)
    meta = {
        "kind": f"realholo laser hologram ({medium.label}, binary-amplitude, horizontal parallax only, "
                "EFMPlus-safe bytes)",
        "media": medium.id,
        "sector_information": medium.sector_information,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "geometry": preset_to_meta(eng.preset),
        "sectors": int(total_sectors),
        "background": "dark filler 80 A0 5B (scrambled domain), unlit bytes inside lit frames 0xA5",
    }
    meta.update(patch_meta(eng, history))
    if extra:
        meta.update(extra)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return meta
