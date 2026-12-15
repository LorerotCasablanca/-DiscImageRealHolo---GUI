"""Compares the Python port with DIS 1.5.0 through the temporary C# harness."""
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tests"))

from dis_classic import dither, parallel, preview, tone  # noqa: E402
from dis_classic.raster import RasterImage  # noqa: E402
from dis_classic.writer import DvdStreamingOptions  # noqa: E402

ROOT = os.path.join(os.environ["TEMP"], "dis-harness")
HARNESS = os.path.join(ROOT, "Harness", "bin", "Release", "net10.0-windows", "Harness.exe")
OUT = os.path.join(ROOT, "out")
SPECS = os.path.join(ROOT, "specs")
os.makedirs(OUT, exist_ok=True)
os.makedirs(SPECS, exist_ok=True)

AZO = dict(totalSectors=2297888, innerRadiusMm=23.991460627731737, outerRadiusMm=57.964893657925366,
           channelBitLengthNm=133.3, pitchLinear=-3.9256854319227684e-05, pitchQuadratic=6.964795915429256e-05,
           pitchCubic=-4.670918950137523e-05)
PHOTO = dict(ditherStrength=0.75, levels=2, brightness=0.0, srgbLinearization=False)


def palette_png() -> str:
    path = os.path.join(HERE, "palette.png")
    if not os.path.exists(path):
        yy, xx = np.mgrid[0:640, 0:700]
        index = ((xx // 40 + yy // 40) % 16).astype(np.uint8)
        img = Image.fromarray(index, "P")
        pal = []
        for i in range(16):
            pal += [(i * 53) % 256, (i * 97) % 256, (i * 151) % 256]
        img.putpalette(pal + [0] * (768 - len(pal)))
        img.info["transparency"] = bytes([0, 40, 90, 128, 160, 255] + [255] * 10)
        img.save(path, transparency=bytes([0, 40, 90, 128, 160, 255] + [255] * 10))
    return path


CASES = [
    dict(name="legacy-gray-full", image=os.path.join(HERE, "gray.png"), tone=None, **AZO),
    dict(name="srgb-colour-angle", image=os.path.join(HERE, "colour.png"),
         tone=dict(ditherStrength=1.0, levels=2, brightness=20.0, srgbLinearization=True),
         startAngleDegrees=37.5, luminanceThreshold=100, alphaThreshold=50, randomSeed=12345,
         usableSectors=480000, **AZO),
    dict(name="readcompat-binary-source-radius", image=os.path.join(HERE, "binary.png"), tone=PHOTO,
         readCompatibility=True, usableSectors=320000, sourceImageOuterRadiusMm=50.0, **AZO),
    dict(name="dither0-dark-constant-pitch-full", image=os.path.join(HERE, "gray.png"),
         tone=dict(ditherStrength=0.0, levels=2, brightness=-30.0, srgbLinearization=False),
         totalSectors=2295104, innerRadiusMm=22.5, outerRadiusMm=58.5, channelBitLengthNm=133.3,
         pitchLinear=0.0, pitchQuadratic=0.0, pitchCubic=0.0),
    dict(name="palette-alpha-seed-wrap", image=palette_png(), tone=PHOTO, alphaThreshold=128,
         startAngleDegrees=-90.0, randomSeed=2147483647, usableSectors=160000, **AZO),
    dict(name="readcompat-colour-full", image=os.path.join(HERE, "colour.png"), tone=PHOTO,
         readCompatibility=True, usableSectors=2297280, **AZO),
]

PREVIEWS = [
    ("srgb-colour-angle", 300, 3),
    ("legacy-gray-full", 512, 8),
    ("readcompat-binary-source-radius", 256, 16),
    ("palette-alpha-seed-wrap", 400, 5),
]


def options_for(case: dict) -> DvdStreamingOptions:
    t = case.get("tone")
    return DvdStreamingOptions(
        total_sectors=case["totalSectors"], inner_radius_mm=case["innerRadiusMm"],
        outer_radius_mm=case["outerRadiusMm"], channel_bit_length_nm=case.get("channelBitLengthNm", 133.3),
        start_angle_degrees=case.get("startAngleDegrees", 0.0),
        luminance_threshold=case.get("luminanceThreshold", 128), alpha_threshold=case.get("alphaThreshold", 1),
        random_seed=case.get("randomSeed", 1), pitch_linear=case.get("pitchLinear", 0.0),
        pitch_quadratic=case.get("pitchQuadratic", 0.0), pitch_cubic=case.get("pitchCubic", 0.0),
        tone=None if t is None else tone.ToneProfile(t["ditherStrength"], t["levels"], t["brightness"],
                                                     t["srgbLinearization"]),
        read_compatibility=case.get("readCompatibility", False), usable_sectors=case.get("usableSectors"),
        source_image_outer_radius_mm=case.get("sourceImageOuterRadiusMm"))


def harness(*args) -> str:
    result = subprocess.run([HARNESS, *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout.strip()


def spec_file(case: dict, **extra) -> str:
    path = os.path.join(SPECS, case["name"] + ".json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({**case, **extra}, handle)
    return path


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb", buffering=0) as handle:
        buffer = bytearray(16 << 20)
        view = memoryview(buffer)
        while n := handle.readinto(buffer):
            digest.update(view[:n])
    return digest.hexdigest()


def compare_isos(selected) -> list:
    rows = []
    for case in CASES:
        if selected and case["name"] not in selected:
            continue
        dis_out = os.path.join(OUT, "dis-" + case["name"] + ".iso")
        dis = json.loads(harness("iso", spec_file(case, output=dis_out, deleteAfter=True)).splitlines()[-1])
        options = options_for(case)
        image = RasterImage.load(case["image"])
        py_out = os.path.join(OUT, "py-" + case["name"] + ".iso")
        started = time.perf_counter()
        result = parallel.write_image(image, options, py_out, None, None, None, None)
        seconds = time.perf_counter() - started
        check = sha256_file(py_out)
        os.remove(py_out)
        with open(dis_out + ".json", encoding="utf-8-sig") as handle:
            dis_meta = json.load(handle)
        os.remove(dis_out + ".json")
        row = dict(name=case["name"], sectors=options.output_sectors, dis_sha256=dis["sha256"],
                   py_sha256=result.sha256, py_readback_sha256=check, size=dis["size"],
                   match=dis["sha256"] == result.sha256 == check and dis["size"] == result.size_bytes,
                   dis_seconds=round(dis["seconds"], 1), py_seconds=round(seconds, 1),
                   dis_compat_changes=dis_meta["compatibilityChanges"], py_compat_changes=result.compatibility_changes,
                   dis_controlled=dis_meta["totalScoreMaximum"], py_controlled=result.controlled_words)
        print(json.dumps(row), flush=True)
        rows.append(row)
    return rows


def compare_previews() -> list:
    rows = []
    by_name = {c["name"]: c for c in CASES}
    for name, size, sps in PREVIEWS:
        case = by_name[name]
        dis_png = os.path.join(OUT, f"dis-preview-{name}.png")
        harness("preview", spec_file(case), dis_png, str(size), str(sps))
        with Image.open(dis_png) as img:
            dis = np.asarray(img.convert("RGBA"))
            dis_mode = img.mode
        os.remove(dis_png)
        ours = preview.render_simulated(RasterImage.load(case["image"]), options_for(case), size, sps)
        diff = np.abs(dis.astype(int) - ours.astype(int))
        row = dict(name=name, size=size, sps=sps, dis_mode=dis_mode, identical=bool((diff == 0).all()),
                   mismatched_pixels=int((diff.max(axis=2) > 0).sum()), max_diff=int(diff.max()))
        print(json.dumps(row), flush=True)
        rows.append(row)
    return rows


def compare_dither() -> dict:
    rng = np.random.default_rng(1234)
    cases = []
    gray = [20, 50, 100, 150, 220, 30, 80, 130, 180, 230, 40, 90, 140, 190, 240, 10, 60, 110, 160, 210]
    bgra = np.zeros((20, 4), np.uint8)
    bgra[:, :3] = np.array(gray)[:, None]
    bgra[:, 3] = 255
    for levels in ([0, 85, 170, 255], [0, 85, 255], [0, 255], [32, 128, 224]):
        cases.append((bgra.copy(), 5, 4, levels, False))
        cases.append((bgra.copy(), 5, 4, levels, True))
        for w, h in ((37, 23), (1, 9), (64, 1)):
            cases.append((rng.integers(0, 256, (w * h, 4), dtype=np.uint8), w, h, levels, False))
            cases.append((rng.integers(0, 256, (w * h, 4), dtype=np.uint8), w, h, levels, True))
    payload = [dict(bgra=__import__("base64").b64encode(c[0].tobytes()).decode(), width=c[1], height=c[2],
                    levels=c[3], linearize=c[4]) for c in cases]
    src = os.path.join(SPECS, "dither.json")
    dst = os.path.join(SPECS, "dither-out.json")
    with open(src, "w") as handle:
        json.dump(payload, handle)
    harness("dither", src, dst)
    with open(dst) as handle:
        outputs = json.load(handle)
    import base64
    mismatches = 0
    for c, encoded in zip(cases, outputs):
        expected = np.frombuffer(base64.b64decode(encoded), np.uint8)
        got = dither.process_pixels(c[0], c[1], c[2], c[3], c[4])
        mismatches += int(not np.array_equal(expected, got))
    row = dict(dither_cases=len(cases), dither_mismatches=mismatches)
    print(json.dumps(row), flush=True)
    return row


def compare_tone() -> dict:
    profiles = [(0.75, 2, 0.0, False), (0.0, 2, 0.0, False), (1.0, 2, 20.0, True), (0.3, 2, -64.0, False),
                (0.5, 2, 64.0, True), (0.0, 2, -30.0, False), (0.0, 2, 0.0, True), (0.75, 4, 10.0, False)]
    indices = [0, 1, 2, 3, 17, 1000, 32767, 123456789, 2 ** 32 + 5, 2 ** 40 + 12345, 4704829439]
    src = os.path.join(SPECS, "tone.json")
    dst = os.path.join(SPECS, "tone-out.json")
    with open(src, "w") as handle:
        json.dump(dict(profiles=[dict(ditherStrength=p[0], levels=p[1], brightness=p[2], srgbLinearization=p[3])
                                 for p in profiles], sampleIndices=indices), handle)
    harness("tone", src, dst)
    with open(dst, encoding="utf-8-sig") as handle:
        expected = json.load(handle)
    mismatches = 0
    for p, row in zip(profiles, expected["rows"]):
        profile = tone.ToneProfile(*p)
        adjusted = [profile.adjusted_gray(g) for g in range(256)]
        bits = "".join("1" if profile.use_white(g, i) else "0" for g in range(256) for i in indices)
        mismatches += int(adjusted != row["adjusted"]) + int(bits != row["bits"])
    phases_ok = all(float(s) == tone.phase(i) for s, i in zip(expected["phases"], indices))
    row = dict(tone_profiles=len(profiles), tone_mismatches=mismatches, phases_identical=phases_ok)
    print(json.dumps(row), flush=True)
    return row


if __name__ == "__main__":
    what = sys.argv[1]
    selected = set(sys.argv[2:])
    results = {}
    if what in ("small", "all"):
        results["tone"] = compare_tone()
        results["dither"] = compare_dither()
        results["previews"] = compare_previews()
    if what in ("iso", "all"):
        results["isos"] = compare_isos(selected)
    with open(os.path.join(HERE, f"fidelity-{what}.json"), "w") as handle:
        json.dump(results, handle, indent=1)
