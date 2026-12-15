"""The image of a whole-disc window hologram (realholo.disc): every sector of the disc, the PO parity steered, and
the check of the written file against the exact DVD chain.

As realholo.iso, with two differences. The background is not one dark sector: every frame that carries nothing gets
the dark filler of its zone (window.zone). And there is no room beside the picture for the 16 + 16 rows a block gives
up to steer its PO parity: they are taken, in this order, from the block's frames in the dark wedges at 3 and 9
o'clock (no eye sees them), then from its other frames that carry nothing (the dark around the objects). A block
with fewer than 16 such rows in a half steers the PO rows that carry the scene first.
"""
import json
import os
import time

import numpy as np

from dvdgrating import dvd_chain as dc
from dvdgrating.geometry import preset_to_meta
from dvdgrating.holo.channel import CATEGORY_OF, FastEfm, FRAMES_PER_SECTOR, PAYLOAD_OF
from dvdgrating.holo.cprime import FILLER
from dvdgrating.holo.rows import FRAMES_PER_BLOCK, NPO, _PO_FRAME, _ROW_FRAME, _spread

from . import window
from .config import tangential_u
from .media import medium_of

SECTORS_PER_WRITE = 4096                     # 8 MiB per write, a whole number of scrambler cycles


def frame_flags(eng, chunk=4_000_000):
    """For every sync frame of the disc: its dark-filler zone (uint8) and whether it lies in a dark wedge, where no
    eye of the eyebox (with a margin) gets light of the band from it."""
    d, band = eng.design, eng.band
    n = eng.n_disc_frames
    zone = np.empty(n, dtype=np.uint8)
    dead = np.empty(n, dtype=bool)
    lo, hi = d.eyebox_rel
    for a in range(0, n, chunk):
        f = np.arange(a, min(n, a + chunk), dtype=np.int64)
        X, Y = eng.middle(f)
        zone[a:a + f.size] = window.zone(d, band, X, Y)
        u = np.maximum(*(np.abs(tangential_u(X, Y, d.eye(e), d.lamp())) for e in (1.3 * lo, 1.3 * hi)))
        dead[a:a + f.size] = u < band.u_lo - 0.02
    return zone, dead


def write_iso(path, eng, bytes_path, zone, say=print):
    """The image: every frame the engine wrote with its bytes, every other frame with its zone's dark filler."""
    t0 = time.time()
    total = eng.total_sectors
    psn_off = eng.preset.psn_offset
    by_all = np.load(bytes_path, mmap_mode="r")
    F = eng.frames
    cache = {}
    with open(path, "wb") as fh:
        for s0 in range(0, total, SECTORS_PER_WRITE):
            n = min(total, s0 + SECTORS_PER_WRITE) - s0
            key = (n, ((s0 + psn_off) >> 4) & 0xF, (s0 + psn_off) & 0xF)
            if key not in cache:
                kind = np.tile(np.arange(FRAMES_PER_SECTOR), n)
                pay = PAYLOAD_OF[kind]
                ok = pay >= 0
                rows = np.broadcast_to(np.repeat(np.arange(n), FRAMES_PER_SECTOR)[:, None], pay.shape)[ok]
                cols = pay[ok]
                cache = {key: (kind, ok, rows, cols, dc.SCRAMBLER_MASKS[((rows + s0 + psn_off) >> 4) & 0xF, cols])}
            kind, ok, rows, cols, mask = cache[key]
            f0, nf = s0 * FRAMES_PER_SECTOR, n * FRAMES_PER_SECTOR
            by = window.DARK_PLANS[zone[f0:f0 + nf], kind]
            i0, i1 = np.searchsorted(F, [f0, f0 + nf])
            if i1 > i0:
                by[F[i0:i1] - f0] = by_all[i0:i1]
            buf = np.empty((n, 2048), dtype=np.uint8)
            buf[rows, cols] = by[ok] ^ mask
            fh.write(buf.tobytes())
    say(f"image {path}: {total} sectors ({os.path.getsize(path) / 2**30:.2f} GiB), {time.time() - t0:.0f} s")
    return total


def po_plan(eng, dead):
    """The PO plan of the whole disc (the dict of dvdgrating.holo.rows.plan: free, want, m, stats)."""
    n_blocks = eng.total_sectors // 16
    n = n_blocks * FRAMES_PER_BLOCK
    active = np.zeros(n, dtype=bool)
    active[eng.frames] = True
    act = active.reshape(n_blocks, FRAMES_PER_BLOCK)
    wedge = (dead[:n] & ~active).reshape(n_blocks, FRAMES_PER_BLOCK)
    void = (~dead[:n] & ~active).reshape(n_blocks, FRAMES_PER_BLOCK)
    free = np.zeros((n_blocks, 2, NPO), dtype=np.int16)
    want = np.zeros((n_blocks, 2, NPO), dtype=np.int16)
    m = np.zeros((n_blocks, 2), dtype=np.int32)
    in_void = short = wedge_only = 0
    for h in (0, 1):
        a = wedge[:, _ROW_FRAME + h]
        b = void[:, _ROW_FRAME + h]
        ok = a.sum(axis=1) >= NPO
        wedge_only += int(ok.sum())
        free[ok, h] = _spread(a[ok], NPO)
        m[ok, h] = NPO
        want[ok, h] = np.arange(NPO)
        po_act = act[:, _PO_FRAME + h]
        for blk in np.flatnonzero(~ok):
            rows = np.flatnonzero(a[blk])
            more = np.flatnonzero(b[blk])
            need = NPO - rows.size
            if more.size > need:
                more = more[np.round(np.linspace(0, more.size - 1, need)).astype(int)]
            in_void += more.size
            rows = np.sort(np.concatenate([rows, more]))
            k = rows.size
            m[blk, h] = k
            free[blk, h, :k] = rows
            order = np.concatenate([np.flatnonzero(po_act[blk]), np.flatnonzero(~po_act[blk])])
            want[blk, h, :k] = np.sort(order[:k])
            short += NPO - k
    stats = {"blocks": int(n_blocks), "halves_with_rows_in_the_wedges_only": wedge_only,
             "rows_given_up_in_the_dark_around_the_objects": int(in_void), "halves_short": int((m < NPO).sum()),
             "po_rows_not_steered": int(short)}
    return {"free": free, "want": want, "m": m, "stats": stats}


def _po_targets(eng, blk, zone, by_all):
    """(B, 16, 172) wanted PO rows of blocks blk: the searched bytes of the PO frames that carry the scene, the dark
    filler of their zone for the others."""
    F = eng.frames
    B = blk.size
    T = np.full((B, 16, 172), FILLER, dtype=np.uint8)
    flat = T.reshape(B * 16, 172)
    for h in (0, 1):
        fr = (blk.astype(np.int64)[:, None] * FRAMES_PER_BLOCK + np.arange(16)[None, :] * FRAMES_PER_SECTOR + 24 + h).ravel()
        dark = window.DARK_PLANS[zone[fr], 24 + h]
        i = np.clip(np.searchsorted(F, fr), 0, max(F.size - 1, 0))
        hit = F[i] == fr if F.size else np.zeros(fr.size, dtype=bool)
        if hit.any():
            dark[hit] = by_all[i[hit]]
        if h == 0:
            flat[:, 15:91] = dark[:, 15:91]
        else:
            flat[:, 91:168] = dark[:, 0:77]
    T[:, :, 12:15] = FILLER
    return T


def steer_iso(path, eng, bytes_path, zone, plan, say=print, chunk=512):
    """PO steering of every ECC block of the image file (Disc Diffraction Studio's po.solve)."""
    import cupy as cp
    from dvdgrating.holo import po
    t0 = time.time()
    by_all = np.load(bytes_path, mmap_mode="r")
    n_blocks = eng.total_sectors // 16
    psn_off = eng.preset.psn_offset
    size = 16 * 2048
    mm = np.memmap(path, dtype=np.uint8, mode="r+")
    try:
        for a in range(0, n_blocks, chunk):
            blk = np.arange(a, min(n_blocks, a + chunk), dtype=np.int64)
            B = blk.size
            masks = dc.SCRAMBLER_MASKS[((blk * 16 + psn_off) >> 4) & 0xF][:, None, :]
            q = np.array(mm[a * size:(a + B) * size]).reshape(B, 16, 2048)
            q ^= masks
            T = _po_targets(eng, blk, zone, by_all)
            fr = np.zeros((B, 16, 2064), dtype=np.uint8)
            fr[:, :, 12:2060] = q
            d = cp.asarray(fr.reshape(B, 192, 172))
            po.solve(d, cp.asarray(T), plan["free"][blk], plan["want"][blk], plan["m"][blk])
            q[:] = cp.asnumpy(d).reshape(B, 16, 2064)[:, :, 12:2060]
            q ^= masks
            mm[a * size:(a + B) * size] = q.reshape(-1)
    finally:
        mm.flush()
        del mm
    st = plan["stats"]
    say(f"PO steering: {n_blocks} ECC blocks, {st['halves_short']} halves short of free rows "
        f"({st['po_rows_not_steered']} PO rows left to the recorder), {time.time() - t0:.0f} s")
    return {"steered_blocks": int(n_blocks), **st}


def verify_iso(path, eng, bytes_path, zone, plan, blocks=24, seed=3, meta=None, say=print):
    """Sampled ECC blocks of the image through the exact chain (dvd_chain, the medium's sector ID, the EFMPlus
    modulator with DSV control), as scripts/verify_iso.py does for a patch. In the part of every sync frame that the
    image decides: a frame is one of the rows given up for the PO steering (at most 32 per block), or a PO row left
    to the recorder (only in halves short of free rows), or it carries exactly its planned bytes, the scene's or
    its zone's dark filler, and its channel bits are those bytes' up to the frame's sign."""
    from dvdgrating.efmplus import encode_recording_frames
    from .chain import IsoReader, controlled_bytes, exact_recording_frames
    t0 = time.time()
    medium = medium_of(meta)
    by_all = np.load(bytes_path, mmap_mode="r")
    F = eng.frames
    n_blocks = eng.total_sectors // 16
    reader = IsoReader(path, eng.preset.psn_offset, sector_info=medium.sector_information)
    rng = np.random.default_rng(seed)
    carrying = np.unique(F // FRAMES_PER_BLOCK)
    short = np.flatnonzero((plan["m"] < NPO).any(axis=1))
    pick = set(rng.choice(carrying, min(blocks, carrying.size), replace=False).tolist()) | {0, n_blocks - 1}
    if short.size:
        pick |= set(rng.choice(short, min(4, short.size), replace=False).tolist())
    efm = FastEfm(np)
    n = dict(blocks=len(pick), scene=0, scene_po=0, dark=[0, 0], given_up=0, most_given_up_per_block=0,
             po_left_to_the_recorder=0, other_bytes=0, other_bits=0)
    for blk in sorted(pick):
        rec = exact_recording_frames(reader.blocks([blk])[0], int(blk) * 16 + eng.preset.psn_offset,
                                     medium.sector_information)
        levels, _ = encode_recording_frames(rec)
        x = levels.astype(np.int8).reshape(FRAMES_PER_BLOCK, 1488) * 2 - 1
        fb = rec.reshape(FRAMES_PER_BLOCK, 91)
        fr = int(blk) * FRAMES_PER_BLOCK + np.arange(FRAMES_PER_BLOCK)
        kinds = fr % FRAMES_PER_SECTOR
        want = window.DARK_PLANS[zone[fr], kinds]
        i = np.clip(np.searchsorted(F, fr), 0, max(F.size - 1, 0))
        act = F[i] == fr
        want[act] = by_all[i[act]]
        given = np.zeros(FRAMES_PER_BLOCK, dtype=bool)
        steered = np.zeros(FRAMES_PER_BLOCK, dtype=bool)
        for h in (0, 1):
            k = int(plan["m"][blk, h])
            rows = plan["free"][blk, h, :k].astype(np.int64)
            given[(rows // 12) * FRAMES_PER_SECTOR + 2 * (rows % 12) + h] = True
            steered[plan["want"][blk, h, :k].astype(np.int64) * FRAMES_PER_SECTOR + 24 + h] = True
        n["given_up"] += int(given.sum())
        n["most_given_up_per_block"] = max(n["most_given_up_per_block"], int(given.sum()))
        for k in range(FRAMES_PER_BLOCK):
            kind = int(kinds[k])
            if given[k]:
                continue
            if kind >= 24 and not steered[k]:
                n["po_left_to_the_recorder"] += 1
                continue
            b0, b1 = controlled_bytes(kind)
            if not np.array_equal(fb[k, b0:b1], want[k, b0:b1]):
                n["other_bytes"] += 1
                continue
            planned = efm.encode(want[k:k + 1], CATEGORY_OF[[kind]], np.ones(1, bool))[0]
            got, exp = x[k, 32 + 16 * b0:32 + 16 * b1], planned[32 + 16 * b0:32 + 16 * b1]
            n["other_bits"] += not (np.array_equal(got, exp) or np.array_equal(got, -exp))
            if act[k]:
                n["scene_po" if kind >= 24 else "scene"] += 1
            else:
                n["dark"][int(zone[fr[k]])] += 1
    ok = (n["other_bytes"] == 0 and n["other_bits"] == 0 and n["scene"] > 0 and n["scene_po"] > 0
          and all(n["dark"][z] > 0 for z in np.unique(zone)) and n["most_given_up_per_block"] <= 32)
    n.update(iso=os.path.basename(path), media=medium.id, ok=bool(ok), seconds=round(time.time() - t0, 1))
    say(f"verify: {n['blocks']} ECC blocks through the exact chain: {n['scene']} scene frames (+ {n['scene_po']} PO), "
        f"{n['dark'][0]} + {n['dark'][1]} dark frames (zones 0, 1), {n['given_up']} rows given up, "
        f"{n['po_left_to_the_recorder']} PO rows left to the recorder; {n['other_bytes']} with other bytes, "
        f"{n['other_bits']} with other channel bits: {'PASS' if ok else 'FAIL'} ({n['seconds']} s)")
    return n


def write_sidecar(path, eng, history, extra=None):
    medium = medium_of(extra)
    meta = {
        "kind": f"realholo laser hologram, whole-disc window ({medium.label}, binary-amplitude, horizontal parallax "
                "only, EFMPlus-safe bytes)",
        "media": medium.id,
        "sector_information": medium.sector_information,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "geometry": preset_to_meta(eng.preset),
        "design": eng.design.to_json(),
        "window": {"band": eng.band.to_json(), "fans": window.fan_angles(eng.design, eng.band),
                   "dark_fillers": [" ".join(f"{b:02X}" for b in c) for c in window.ZONE_CYCLES]},
        "sectors": int(eng.total_sectors),
        "frames": int(eng.F),
        "disc_frames": int(eng.n_disc_frames),
        "points": int(eng.n_points),
        "pairs": int(eng.n_pairs),
        "deal": int(eng.deal),
        "s_full": eng.s_full,
        "background": "dark filler by zone (scrambled domain), unlit bytes inside lit frames 0xA5",
        "gs_history": history,
    }
    if extra:
        meta.update(extra)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return meta
