"""Check a written image against the exact DVD chain, without the card's shortcuts.

    python scripts/verify_iso.py --iso out/cubes/cubes_hologram.iso

ECC blocks sampled from the file (inside the hologram's patch, and a few outside; for an image of several holograms,
realholo.multi, inside any of them) go through the chain of
dvdgrating.dvd_chain (ID, IED, EDC, scrambler, PO, PI) for the medium the image is made for (the first byte of the
sector ID is the medium's: realholo.media) and the exact EFMPlus modulator with DSV control (dvdgrating.efmplus), as
a burner does. In the part of every sync frame that the image decides (chain.controlled_bytes):

  * a frame is dark (the dark filler), or carries hologram bytes, or is one of the rows given up to steer the PO
    parity (at most 32 per block, none of them in the patch);
  * the channel bits of the dark and of the hologram frames are those of the planned bytes (FastEfm) up to the
    frame's sign: the recorder has no choice there;
  * in blocks that do not touch the patch every data frame is dark (their PO rows are the parity of the dark
    filler, left as the recorder computes it: they lie elsewhere on the disc).

Takes about 3 s per block. Writes verify_iso.json next to the image; exit code 1 if anything differs.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dvdgrating.efmplus import encode_recording_frames                 # noqa: E402
from dvdgrating.geometry import preset_from_meta                       # noqa: E402
from dvdgrating.holo.channel import CATEGORY_OF, FastEfm               # noqa: E402
from realholo.chain import IsoReader, controlled_bytes, exact_recording_frames  # noqa: E402
from realholo import multi                                            # noqa: E402
from realholo.config import Design                                     # noqa: E402
from realholo.engine import DARK_PLAN, Patch, dark_sector_q            # noqa: E402
from realholo.media import medium_of                                   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iso", required=True)
    ap.add_argument("--blocks", type=int, default=32, help="ECC blocks of the patch to check")
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    t0 = time.time()
    base = os.path.dirname(os.path.abspath(a.iso))
    with open(a.iso + ".json", encoding="utf-8") as fh:
        meta = json.load(fh)
    preset = preset_from_meta(meta)
    medium = medium_of(meta)
    protected = None
    if meta.get("picture_boxes_mm"):
        protected = multi.picture_frames(meta["picture_boxes_mm"], preset)
        if multi.picture_digest(a.iso, protected) != meta["picture_sha256"]:
            raise ValueError("Mixed DVD: the protected picture payloads do not match their original checksum.")
        if not meta.get("patches"):
            raise ValueError("Picture payloads verified. No hologram frames to check in this image.")
    if meta.get("patches"):                                    # several holograms (realholo.multi): all their frames
        frames = np.unique(np.concatenate([np.load(os.path.join(base, e["folder"], e.get("frame_numbers", "frames.npy")))
                                           for e in meta["patches"]]))
    else:
        cloud = dict(np.load(os.path.join(base, meta.get("cloud", "cloud.npz"))))
        frames = np.sort(Patch(Design.from_json(meta["design"]), preset, cloud, say=lambda *_: None).f)
    if protected is not None and protected[frames].any():
        raise ValueError("Hologram frames overlap the protected picture payloads.")
    reader = IsoReader(a.iso, preset.psn_offset, background_q=dark_sector_q())
    rng = np.random.default_rng(a.seed)
    mine = np.unique(frames // 416)
    inside = np.sort(rng.choice(mine, min(a.blocks, mine.size), replace=False))
    last = meta["sectors"] // 16 - 1
    between = np.setdiff1d(np.arange(int(mine[0]), int(mine[-1]) + 1), mine)
    outside = [0, 1, int(mine[0]) - 2, int(mine[-1]) + 2, last] + rng.choice(between, min(3, between.size), replace=False).tolist()
    outside = np.array(sorted({b for b in outside if 0 <= b <= last and b not in mine}), dtype=np.int64)
    efm = FastEfm(np)
    n = dict(blocks_in_patch=int(inside.size), blocks_outside=int(outside.size), hologram=0, hologram_po=0, dark=0,
             given_up=0, most_given_up_per_block=0, unsteered_po_outside=0, data_not_dark_outside=0, other_bits=0)
    if protected is not None:
        n.update(picture_sha256_verified=True, picture_data_frames=0)
    for blk in np.concatenate([inside, outside]):
        steered = blk in mine
        psn0 = int(blk) * 16 + preset.psn_offset
        rec = exact_recording_frames(reader.blocks([blk])[0], psn0, medium.sector_information)
        levels, _ = encode_recording_frames(rec)
        x = levels.astype(np.int8).reshape(416, 1488) * 2 - 1
        fb = rec.reshape(416, 91)
        planned = efm.encode(fb, CATEGORY_OF[np.arange(416) % 26], np.ones(416, bool))
        in_patch = np.isin(int(blk) * 416 + np.arange(416), frames[np.searchsorted(frames, int(blk) * 416):
                                                                   np.searchsorted(frames, (int(blk) + 1) * 416)])
        given_up = 0
        for k in range(416):
            kind = k % 26
            if protected is not None and kind < 24 and protected[int(blk) * 416 + k]:
                n["picture_data_frames"] += 1
                continue
            b0, b1 = controlled_bytes(kind)
            dark = np.array_equal(fb[k, b0:b1], DARK_PLAN[kind, b0:b1])
            if not dark and not in_patch[k]:
                if steered:
                    given_up += 1
                else:
                    n["unsteered_po_outside" if kind >= 24 else "data_not_dark_outside"] += 1
                continue
            n["dark" if dark else "hologram_po" if kind >= 24 else "hologram"] += 1
            got, want = x[k, 32 + 16 * b0:32 + 16 * b1], planned[k, 32 + 16 * b0:32 + 16 * b1]
            n["other_bits"] += not (np.array_equal(got, want) or np.array_equal(got, -want))
        n["given_up"] += given_up
        n["most_given_up_per_block"] = max(n["most_given_up_per_block"], given_up)
    ok = (n["other_bits"] == 0 and n["hologram"] > 0 and n["hologram_po"] > 0 and n["most_given_up_per_block"] <= 32
          and n["data_not_dark_outside"] == 0)
    n.update(iso=os.path.basename(a.iso), sha256=meta.get("sha256"), media=medium.id, ok=bool(ok),
             seconds=round(time.time() - t0, 1))
    with open(os.path.join(base, "verify_iso.json"), "w", encoding="utf-8") as fh:
        json.dump(n, fh, indent=1)
    print(json.dumps(n, indent=1))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
