"""Write the viewing key and the set-up drawing of an image again from its sidecar (after a change to
realholo/report.py or fit.py), with the simulated figures when sim_metrics.json is there. The image is not touched.

    python scripts/write_key.py --iso out/cubes/cubes_hologram.iso
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dvdgrating.geometry import preset_from_meta                       # noqa: E402
from realholo import fit                                                # noqa: E402
from realholo.config import Design                                      # noqa: E402
from realholo.engine import Patch                                       # noqa: E402
from realholo.media import medium_of                                    # noqa: E402
from realholo.report import add_simulation, draw_layout, write_key      # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iso", required=True)
    a = ap.parse_args()
    base = os.path.dirname(os.path.abspath(a.iso))
    with open(a.iso + ".json", encoding="utf-8") as fh:
        meta = json.load(fh)
    d = Design.from_json(meta["design"])
    preset = preset_from_meta(meta)
    cloud = dict(np.load(os.path.join(base, meta.get("cloud", "cloud.npz"))))
    patch = Patch(d, preset, cloud, say=lambda *_: None)
    meta["filler_lines"] = fit.filler_lines(d, cloud, preset)
    with open(a.iso + ".json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    key = os.path.join(base, "VIEWING_KEY.md")
    write_key(patch, meta, key, a.iso)
    draw_layout(patch, os.path.join(base, "setup.png"))
    sim = os.path.join(base, "sim_metrics.json")
    if os.path.exists(sim):
        with open(sim, encoding="utf-8") as fh:
            add_simulation(key, json.load(fh), d, medium_of(meta))
    print(f"written {key}")


if __name__ == "__main__":
    main()
