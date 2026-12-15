"""Which calibration for the disc and the burner in the drive.

data/calibrations.json is the table of calibrations known to work, with the codes of their discs and the burners
they were measured or proven with; scripts/calibration.ps1 reads the disc and the burner, looks them up there and in
the measurements of disc-probe (HoloStudio3D), and prints what it chose. This module is the same choice for Python:

  entry_for(id)   the table's entry for a calibration (its disc codes and kind of disc), or None
  resolve(name)   a calibration: what dvdgrating.geometry.resolve_preset takes, or a preset file (.json) written by
                  disc-probe's disexport / scripts/discprobe_calibration.py
  from_drive()    run scripts/calibration.ps1 on the disc in the burner and return its choice
"""
import json
import os
import subprocess

from dvdgrating import CHANNEL_BIT_NM
from dvdgrating.geometry import DiscPreset, resolve_preset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the GUI keeps the user's table (bundled entries plus the user's own) elsewhere and names it here
TABLE = os.environ.get("REALHOLO_CALIBRATIONS") or os.path.join(ROOT, "data", "calibrations.json")
PROBE = os.path.join(ROOT, "scripts", "calibration.ps1")


def entries():
    with open(TABLE, encoding="utf-8") as fh:
        return json.load(fh)["calibrations"]


def entry_for(calibration_id):
    return next((e for e in entries() if e["calibration"] == calibration_id), None)


def load_preset_json(path):
    """A DVD preset in DiscImageStudio's form, alone or under the key "preset" (disc-probe's disexport)."""
    with open(path, encoding="utf-8-sig") as fh:
        d = json.load(fh)
    p = d.get("preset", d)
    if "totalSectors" not in p:
        raise ValueError(f"{path}: not a DVD preset (no totalSectors)")
    return DiscPreset(p["id"], float(p["innerRadiusMm"]), float(p["outerRadiusMm"]), int(p["totalSectors"]),
                      float(p.get("channelBitLengthNm", CHANNEL_BIT_NM)), float(p.get("pitchLinear", 0.0)),
                      float(p.get("pitchQuadratic", 0.0)), float(p.get("pitchCubic", 0.0)))


def resolve(name):
    if name.lower().endswith(".json") and os.path.isfile(name):
        return load_preset_json(name)
    return resolve_preset(name)


def from_drive(say=print):
    """The calibration scripts/calibration.ps1 chooses for the disc and the burner in the drive (it prints why):
    a dict with Calibration (the id the image will carry), Preset (what resolve takes), Media, Mid, Recorder, Source,
    Match. Exits when the disc cannot be read or no calibration fits it."""
    cmd = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", PROBE, "-Json"]
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    lines = [line for line in p.stdout.splitlines() if line.strip()]
    ok = p.returncode == 0 and lines and lines[-1].lstrip().startswith("{")
    for line in lines[:-1] if ok else lines:
        say(line)
    if not ok:
        err = []
        for line in p.stderr.splitlines():       # PowerShell wraps its message, then says where it came from
            if line.startswith(("In ", "At ", "+ ")) or not line.strip():
                break
            err.append(line.strip())
        raise SystemExit(f"scripts\\calibration.ps1 could not choose a calibration: {' '.join(err) or 'no output'}")
    choice = json.loads(lines[-1])
    if not choice.get("Calibration"):
        raise SystemExit("no calibration for this disc and burner (see above)")
    return choice
