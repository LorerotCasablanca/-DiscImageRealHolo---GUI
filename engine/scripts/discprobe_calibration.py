"""Find a disc-probe measurement of a disc and turn it into a calibration this project can use.

Run with disc-probe's own Python (it has scipy), from scripts/calibration.ps1:

    <disc-probe>\\python\\python.exe scripts\\discprobe_calibration.py --discprobe <disc-probe> --mid "MCC 03RG20"
        --drive "HL-DT-ST DVDRAM GT50N" --sectors 2297888 --out-dir data\\discprobe

disc-probe (HoloStudio3D) measures the spiral of a disc from the drive's read timing (`geo`, on a disc of the batch
burned with random data). This takes its geo results that are real, finished and not too noisy by disc-probe's own
rules (guide.install_blocker), keeps those of a disc with this code, prefers the ones made with this drive, then the
better (`good` before `usable`), then the newest, and converts the chosen one with disc-probe's disexport (the cubic
pitch model of DiscImageStudio, which is the model of dvdgrating.geometry) over the radii the run measured.

`geo` fits a constant track pitch. Where the pitch drifts (Verbatim AZO does: a constant pitch puts the hologram's
patch up to ~5 mm off along the track) the run needs disc-probe's varying-pitch correction: an angle-correction file
of tools/geo_polyfit.py made from this very run (its geo_fit is checked) is used when there is one; otherwise, when
`geo` would call a quadratic pitch clearly better (guide.compare_pitch, PITCH_CLEARLY_BETTER), the correction is
written here as `geo` advises (--order quadratic). The preset is written once per measurement and correction, and
reused.

The last line of the output is a JSON object: found, and for a found measurement the preset file, its id and how the
measurement was judged; every geo run looked at is listed under runs.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys

QUALITY_ORDER = {"good": 0, "usable": 1, "narrow span": 2}


def norm(text):
    return re.sub(r"\s+", " ", str(text or "")).strip().upper()


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def correction_for(run_path, fit, src, discprobe, out_dir, preset_id):
    """(path or None, kind, chi2/dof of the constant and the quadratic pitch or None) of the varying-pitch correction
    for a geo run. kind: existing, written, constant, not-better, unknown."""
    from discprobe import guide
    from discprobe.imagedisc import _timing_source, correction_other_run
    summary = os.path.join(run_path, "summary.json")
    found = []
    for folder in (run_path, src, discprobe, os.path.join(src, "iso"), os.path.dirname(run_path), out_dir):
        for path in glob.glob(os.path.join(folder, "*.json")):
            try:
                with open(path, encoding="utf-8") as fh:
                    c = json.load(fh)
                if (isinstance(c, dict) and c.get("kind") == "angle-correction" and _timing_source(c)
                        and correction_other_run(path, fit["u"], fit["v"], summary) is None):
                    found.append(path)
            except (OSError, ValueError, KeyError, IndexError):
                continue
    if found:
        return max(found, key=os.path.getmtime), "existing", None
    if fit.get("chi2_per_dof", 0) <= 2:
        return None, "constant", None
    compared = guide.compare_pitch(run_path)
    if compared is None:
        return None, "unknown", None
    ratios = [round(compared[0], 2), round(compared[1], 2)]
    if compared[1] > guide.PITCH_CLEARLY_BETTER * compared[0]:
        return None, "not-better", ratios
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, preset_id + ".correction.json")
    subprocess.run([sys.executable, os.path.join(src, "tools", "geo_polyfit.py"), run_path, "--write-correction",
                    path, "--order", "quadratic"], cwd=src, check=True, capture_output=True, text=True)
    return path, "written", ratios


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--discprobe", required=True, help="disc-probe folder (the one with python and src)")
    ap.add_argument("--mid", required=True, help="code of the disc to burn")
    ap.add_argument("--drive", default="", help="'VENDOR PRODUCT' of the burner")
    ap.add_argument("--sectors", type=int, default=0, help="sectors of the blank disc (0: from the measurement)")
    ap.add_argument("--out-dir", required=True, help="where the converted presets go")
    ap.add_argument("--results", action="append", help="disc-probe result folders (default: its src/results and results)")
    a = ap.parse_args()
    src = os.path.join(a.discprobe, "src")
    sys.path.insert(0, src)
    from discprobe import guide
    from discprobe.disexport import export

    folders = a.results or [os.path.join(src, "results"), os.path.join(a.discprobe, "results")]
    runs, seen = [], set()
    for folder in folders:
        if not os.path.isdir(folder) or os.path.abspath(folder) in seen:
            continue
        seen.add(os.path.abspath(folder))
        infos = guide.info_runs(folder)
        for r in guide.scan(folder):
            if r.kind != "geo":
                continue
            who = guide.identity_of(r, infos)
            summary = os.path.join(r.path, "summary.json")
            why = ("simulated" if r.simulated else "CD" if r.media != "dvd" else guide.install_blocker(summary))
            runs.append({"path": r.path, "summary": summary, "when": r.when.isoformat(), "disc": who["disc"],
                         "drive": who["drive"], "quality": r.quality(), "sigma_deg": r.sigma, "refused": why,
                         "run": r})
    mine = [x for x in runs if not x["refused"] and norm(x["disc"]) == norm(a.mid)]
    mine.sort(key=lambda x: x["when"], reverse=True)
    mine.sort(key=lambda x: (norm(x["drive"]) != norm(a.drive), QUALITY_ORDER.get(x["quality"], 3)))
    out = {"found": False, "runs": [{k: v for k, v in x.items() if k not in ("run", "summary")} for x in runs]}
    if mine:
        best = mine[0]
        with open(best["summary"], encoding="utf-8") as fh:
            summary = json.load(fh)
        fit = summary["fit"]
        sectors = a.sectors or int(((summary.get("setup") or {}).get("last_lba") or -1) + 1)
        if sectors <= 0:
            raise SystemExit("the disc's sector count is unknown: give --sectors")
        lo, hi = fit.get("measured_span_mm") or (25.8, 54.4)
        stamp = best["run"].when.strftime("%Y%m%d-%H%M%S")
        base_id = f"discprobe-{slug(a.mid)}-{slug(best['drive'])}-{stamp}"
        corr, corr_kind, chi2 = correction_for(best["path"], fit, src, a.discprobe, a.out_dir, base_id)
        preset_id = base_id
        if corr:
            with open(corr, "rb") as fh:
                preset_id += "-c" + hashlib.sha256(fh.read()).hexdigest()[:8]
        path = os.path.join(a.out_dir, preset_id + ".json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                done = json.load(fh)
            if done["preset"].get("totalSectors") != sectors:
                os.remove(path)
        if not os.path.exists(path):
            os.makedirs(a.out_dir, exist_ok=True)
            export(best["summary"], sectors, corr, path, float(lo), float(hi), preset_id,
                   f"{a.mid} ({best['drive']}, disc-probe {stamp})")
            with open(path, encoding="utf-8") as fh:
                done = json.load(fh)
            done["measurement"] = {"geo": best["path"], "disc": best["disc"], "drive": best["drive"],
                                   "firmware": (summary.get("identity") or {}).get("firmware"),
                                   "quality": best["quality"], "sigma_deg": best["sigma_deg"],
                                   "residual_rms_deg": fit.get("residual_rms_deg"),
                                   "chi2_per_dof": fit.get("chi2_per_dof"), "measured_span_mm": [lo, hi],
                                   "correction": corr, "correction_kind": corr_kind, "pitch_chi2_per_dof": chi2}
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(done, fh, indent=2, ensure_ascii=True)
        f = done["fit"]
        out.update(found=True, preset=os.path.abspath(path), id=preset_id, geo=best["path"], drive=best["drive"],
                   same_drive=norm(best["drive"]) == norm(a.drive), quality=best["quality"],
                   sigma_deg=best["sigma_deg"], when=best["when"], sectors=sectors, span_mm=[lo, hi],
                   correction=corr, correction_kind=corr_kind, chi2=chi2,
                   rms_angle_diff_deg=f["rms_angle_diff_deg"], full_angle_diff_deg=f["full_angle_diff_deg"])
    print(json.dumps(out, ensure_ascii=True))


if __name__ == "__main__":
    main()
