"""Behind or in front: the whole-disc window hologram of the bunny, the dragon, the tesseract and the icosahedron
(or of a great white shark with its jaws wide open), inside the disc or coming out of it.

    python scripts/hologram_wizard.py                       # asks which, and which scene
    python scripts/hologram_wizard.py behind
    python scripts/hologram_wizard.py front
    python scripts/hologram_wizard.py front --trial         # the whole chain on a thin ring: minutes, not for burning
    python scripts/hologram_wizard.py front --scene shark
    python scripts/hologram_wizard.py front --scene radial  # five separate views: rotate the DVD
    python scripts/hologram_wizard.py front --scene shark-chicken   # a shark in the top fan, a chicken in the bottom one

behind  the objects stand behind the disc, which is a window on them (virtual image: the fringes of a point make
        a wave that diverges from it);
front   the objects stand between the disc and the viewer (real image: the same fringes with the sign of their
        phase reversed make a wave that converges on the point and goes on to the eyes).

Disc, lamp and eyes stay where they are either way; only the scene changes. scripts/build_window_scene.py --side
writes it into the output folder, the objects fitted to the fans of the window on that side of the disc, with a
preview of what the central eye sees; scripts/make_window_hologram.py then computes the image, the viewing key and
the target views (30 minutes on an RTX PRO 500 laptop). Output: out\\window_behind or out\\window_front (with
--trial: ..._trial), the steps' output also in make.log there.

--scene shark: instead of the four objects, the shark of a rigged .glb, posed with its jaws at their widest, alone
in the top fan and as large as it fits, by scripts/build_shark_scene.py: front, its head comes out of the disc
towards the viewer, its tail still inside; behind, all of it is behind the disc. Output: out\\shark_<side>.

--scene radial: five separate views (dragon, icosahedron, shark, tesseract, bunny), each in its own sector of the
disc, seen one at a time by rotating the DVD until it is at twelve o'clock. Output: out\\radial_<side>.

--scene shark-chicken: two rigged .fbx, posed by Blender, by scripts/build_duo_scene.py: a shark upright with its
jaws wide open, its mouth towards the viewer in three-quarter view, in the top fan, and a whole chicken in the bottom
one, each as large as it fits, their textures brightened. Output: out\\shark_chicken_<side>.

Options this script does not know go to make_window_hologram.py (--media, --media-id, --twist, --amp-iters,
--reuse-cloud, --max-front ...). The folder with dragon_vrip.ply and bun_zipper.ply, the shark's .glb, and the
.fbx of the shark and of the chicken, are asked for the first time, or given with --targets, --shark and
--chicken, and remembered in out\\hologram_wizard.json.
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
SETTINGS = os.path.join(ROOT, "out", "hologram_wizard.json")
# The Italian names of earlier versions (scripts/ologramma.py) are still accepted: the settings file and its keys,
# the side and scene values, and the hidden options --scena, --squalo, --gallina, --tutto-fuori, --prova, --sovrascrivi.
LEGACY_SETTINGS = os.path.join(ROOT, "out", "ologramma.json")
LEGACY_KEYS = {"squalo": "shark", "squalo_fbx": "shark_fbx", "gallina": "chicken"}
SIDES = ("behind", "front")
LEGACY_SIDES = {"entrante": "behind", "uscente": "front"}
ANSWERS = {"b": "behind", "behind": "behind", "inside": "behind", "in": "behind",
           "f": "front", "front": "front", "out": "front", "outside": "front",
           "e": "behind", "dentro": "behind", "u": "front", "fuori": "front", **LEGACY_SIDES}
SCENES = ("objects", "shark", "radial", "shark-chicken")
LEGACY_SCENES = {"oggetti": "objects", "squalo": "shark", "radiale": "radial", "squalo-gallina": "shark-chicken"}
SCENE_ANSWERS = {"o": "objects", "s": "shark", "r": "radial", "c": "shark-chicken", "g": "shark-chicken",
                 **{s: s for s in SCENES}, **LEGACY_SCENES}
MESHES = ("dragon_vrip.ply", "bun_zipper.ply")
DESCRIBE = {"objects": "a bunny and a dragon side by side in the top fan, a tesseract and an icosahedron in the "
                       "bottom one",
            "shark": "a great white shark alone in the top fan, its jaws wide open towards you",
            "radial": "five views to be brought to twelve o'clock by rotating the disc",
            "shark-chicken": "a shark with its jaws wide open, in three-quarter view, in the top fan; a whole chicken "
                             "in the bottom one"}
TRIAL_RING = (38.0, 42.0)          # mm: crosses the four objects, the shark's open mouth, and the chicken
TRIAL_BOX = {"objects": "-30 30 34 46", "shark": "-20 20 30 46",
             "shark-chicken": "-20 25 30 46"}   # mm on the disc: x0 x1 y0 y1


def side_of(value):
    """behind or front, from the English name or from the Italian one of earlier versions."""
    return LEGACY_SIDES.get(value, value)


def scene_of(value):
    """A scene's English name, from the English name or from the Italian one of earlier versions."""
    return LEGACY_SCENES.get(value, value)


def ask(question):
    try:
        return input(question).strip()
    except EOFError:
        raise SystemExit("\nNo answer: run the script from a terminal, or give the choice on the command line "
                         "(python scripts\\hologram_wizard.py --help).")


def choose_side(given):
    while given is None:
        given = ANSWERS.get(ask("Hologram BEHIND the disc (the objects inside it) or in FRONT of it (coming out, "
                                "towards you)? [b/f] ").lower())
    return given


def choose_scene():
    scene = None
    while scene is None:
        scene = SCENE_ANSWERS.get(ask("Scene: OBJECTS (bunny, dragon, tesseract, icosahedron), SHARK (jaws wide "
                                      "open), RADIAL (all five, rotating the DVD) or shark and CHICKEN (top and "
                                      "bottom)? [o/s/r/c] ").lower())
    return scene


def settings():
    saved = {}
    for path in (LEGACY_SETTINGS, SETTINGS):
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as fh:
                saved.update({LEGACY_KEYS.get(k, k): v for k, v in json.load(fh).items()})
    return saved


def remember(key, value):
    saved = settings()
    if saved.get(key) != value:
        os.makedirs(os.path.dirname(SETTINGS), exist_ok=True)
        with open(SETTINGS, "w", encoding="utf-8") as fh:
            json.dump({**saved, key: value}, fh, indent=1)


def has_meshes(folder):
    return bool(folder) and all(os.path.isfile(os.path.join(folder, m)) for m in MESHES)


def find_targets(given):
    """The folder with the two meshes: the one given, else the one remembered, else asked for; remembered."""
    if given and not has_meshes(given):
        raise SystemExit(f"--targets: {' and '.join(MESHES)} not found in {given}")
    folder = given or settings().get("targets")
    while not has_meshes(folder):
        if folder:
            print(f"{' and '.join(MESHES)} not found in {folder}.")
        folder = ask(f"Folder with {' and '.join(MESHES)}: ").strip('"')
    folder = os.path.abspath(folder)
    remember("targets", folder)
    return folder


def model_in(path, ext=".glb"):
    """The model (.glb, .fbx) that path is, or the first one in the folder path (and below); None if there is none."""
    if not path:
        return None
    if os.path.isfile(path):
        return path if path.lower().endswith(ext) else None
    found = sorted(os.path.join(r, f) for r, _, fs in os.walk(path) for f in fs if f.lower().endswith(ext))
    return found[0] if found else None


def find_model(given, flag, key, ext, what):
    """A model: the one given (or in the folder given), else the one remembered under key, else asked for; remembered."""
    if given and not model_in(given, ext):
        raise SystemExit(f"{flag}: no {ext} model in {given}")
    path = given or settings().get(key)
    while not model_in(path, ext):
        if path:
            print(f"No {ext} model in {path}.")
        path = ask(f"{what} model ({ext}, or the folder holding it): ").strip('"')
    path = os.path.abspath(model_in(path, ext))
    remember(key, path)
    return path


def find_shark(given):
    """The shark's .glb."""
    return find_model(given, "--shark", "shark", ".glb", "Shark")


def run(step, cmd, log):
    """A step of the chain, its output on the console and in the log; the script ends if the step fails."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True,
                            encoding="utf-8", errors="replace", bufsize=1)
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log.write(line)
        log.flush()
    if proc.wait():
        raise SystemExit(f"{step}: failed (exit code {proc.returncode}); the output is in {log.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("side", nargs="?", type=side_of, choices=SIDES, help="asked for when left out")
    ap.add_argument("--scene", type=scene_of, choices=SCENES, default=None,
                    help="objects, shark, radial or shark-chicken (default: shark with --shark, shark-chicken "
                         "with --chicken, else objects; asked for with the side when that is left out too)")
    ap.add_argument("--targets", default=None, help=f"folder with {' and '.join(MESHES)}")
    ap.add_argument("--shark", default=None,
                    help="the shark's .glb, or a folder holding it (shark-chicken: its .fbx, Jaws_1_0.fbx)")
    ap.add_argument("--chicken", default=None, help="shark-chicken: the chicken's .fbx, or a folder holding it")
    ap.add_argument("--blender", default=None, help="shark-chicken: blender.exe (default: the latest one installed)")
    ap.add_argument("--out", default=None,
                    help="output folder (default: out\\window_<side>, out\\shark_<side>, out\\radial_<side> or "
                         "out\\shark_chicken_<side>)")
    ap.add_argument("--preset", default="verbatim-dvd-r-azo-43533",
                    help="disc calibration, as scripts/make_window_hologram.py: it must belong to the discs to be burned")
    ap.add_argument("--near", type=float, nargs="+", default=None, metavar="MM",
                    help="distance from the disc of each object's point nearest to it: bunny, dragon, tesseract, "
                         "icosahedron (default 20 8 18 8, front 8 20 8 18; negative: the object crosses the disc "
                         "by that much); with --scene shark one value, the shark's (default: 45 in front of the "
                         "disc, behind: 8 behind it); with shark-chicken two, the shark's and the chicken's "
                         "(default 45 6, behind: 8 8)")
    ap.add_argument("--yaw", type=float, default=None, help="shark: degrees, the head towards the right of the picture (20)")
    ap.add_argument("--pitch", type=float, default=None, help="shark: degrees, the head up (-15)")
    ap.add_argument("--roll", type=float, default=None, help="shark: degrees, the back towards the right of the picture (65)")
    ap.add_argument("--all-in-front", action="store_true", help="shark, front: the whole shark in front of the disc")
    ap.add_argument("--eye-distance", type=float, default=None)
    ap.add_argument("--eyebox", type=float, default=None)
    ap.add_argument("--lamp-distance", type=float, default=None)
    ap.add_argument("--spp", type=int, default=64, help="paths per point and eye position")
    ap.add_argument("--trial", action="store_true",
                    help=f"a trial: the scene only between {TRIAL_RING[0]:g} and {TRIAL_RING[1]:g} mm from the hub "
                         f"(the image is not for burning)")
    ap.add_argument("--overwrite", action="store_true", help="replace an image already in the output folder without asking")
    # the option names of earlier versions
    ap.add_argument("--scena", dest="scene", type=scene_of, choices=SCENES, default=argparse.SUPPRESS,
                    help=argparse.SUPPRESS)
    for old, new in (("--squalo", "shark"), ("--gallina", "chicken")):
        ap.add_argument(old, dest=new, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    for old, new in (("--tutto-fuori", "all_in_front"), ("--prova", "trial"), ("--sovrascrivi", "overwrite")):
        ap.add_argument(old, dest=new, action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    a, rest = ap.parse_known_args()
    sys.stdout.reconfigure(errors="replace")

    scene_kind = a.scene or ("shark-chicken" if a.chicken else "shark" if a.shark else "objects" if a.side else None)
    side = choose_side(a.side)
    scene_kind = scene_kind or choose_scene()
    shark = scene_kind == "shark"
    radial = scene_kind == "radial"
    duo = scene_kind == "shark-chicken"
    if radial and a.near:
        ap.error("--near: not available in the radial layout")
    if a.near and len(a.near) != (1 if shark else 2 if duo else 4):
        ap.error(f"--near: {'one value with --scene shark' if shark else 'two values, the shark and the chicken' if duo else 'four values, one per object'}")
    if not shark and ((a.shark and not (radial or duo)) or a.all_in_front or any(v is not None for v in (a.yaw, a.pitch, a.roll))):
        ap.error("--shark, --yaw, --pitch, --roll, --all-in-front: only with --scene shark")
    if not duo and (a.chicken or a.blender):
        ap.error("--chicken, --blender: only with --scene shark-chicken")
    if a.all_in_front and side != "front":
        ap.error("--all-in-front: only with front")
    if duo:
        source = find_model(a.shark, "--shark", "shark_fbx", ".fbx", "Shark")
        chicken = find_model(a.chicken, "--chicken", "chicken", ".fbx", "Chicken")
    else:
        source = find_shark(a.shark) if shark else find_targets(a.targets)
    folder, name = (f"shark_{side}", f"shark_{side}") if shark else (f"window_{side}", f"window_dragon_bunny_{side}")
    if radial:
        folder = name = f"radial_{side}"
    if duo:
        folder = name = f"shark_chicken_{side}"
    out = os.path.abspath(a.out or os.path.join(ROOT, "out", folder + ("_trial" if a.trial else "")))
    iso = os.path.join(out, name + ".iso")
    if os.path.exists(iso) and not (a.trial or a.overwrite):
        if ask(f"{iso} already exists: compute it again and replace it? [y/N] ").lower() not in ("y", "yes"):
            raise SystemExit("Left as it is (another folder: --out).")
    os.makedirs(out, exist_ok=True)
    scene = os.path.join(out, name + ".xml")

    shared = ["--preset", a.preset]
    for flag, value in (("--eye-distance", a.eye_distance), ("--eyebox", a.eyebox), ("--lamp-distance", a.lamp_distance)):
        if value is not None:
            shared += [flag, str(value)]
    common = ["--out", scene, "--side", side, "--preview", os.path.join(out, "scene_preview.png")] + shared
    if radial:
        inputs = ["--radial", source, find_shark(a.shark), "--side", side]
    elif duo:
        build = [sys.executable, "-u", os.path.join(SCRIPTS, "build_duo_scene.py"), "--shark", source,
                 "--chicken", chicken] + common
        if a.blender:
            build += ["--blender", a.blender]
        if a.near:
            build += [f"--near-shark={a.near[0]}", f"--near-chicken={a.near[1]}"]
    elif shark:
        build = [sys.executable, "-u", os.path.join(SCRIPTS, "build_shark_scene.py"), "--glb", source] + common
        for flag, value in (("--yaw", a.yaw), ("--pitch", a.pitch), ("--roll", a.roll)):
            if value is not None:
                build.append(f"{flag}={value}")
        if a.near:
            build.append(f"--near={a.near[0]}")
        if a.all_in_front:
            build.append("--all-in-front")
    else:
        build = [sys.executable, "-u", os.path.join(SCRIPTS, "build_window_scene.py"), "--targets", source] + common
        if a.near:
            build += ["--near"] + [str(v) for v in a.near]
    if not radial:
        inputs = ["--scene", scene]
    make = [sys.executable, "-u", os.path.join(SCRIPTS, "make_window_hologram.py"), *inputs, "--out", out,
            "--name", name, "--describe", DESCRIBE[scene_kind], "--spp", str(a.spp)] + shared
    if a.trial:
        make += ["--ring"] + [str(v) for v in TRIAL_RING]
    make += rest

    what = "the shark and the chicken" if duo else "the shark" if shark else "the objects"
    print(f"Hologram {side.upper()}{' (trial)' if a.trial else ''}, {what} -> {out}")
    with open(os.path.join(out, "make.log"), "w", encoding="utf-8") as log:
        if not radial:
            run("scene", build, log)
        run("hologram", make, log)

    print(f"\nDone: {side} hologram, {what}.")
    if radial:
        print(f"  map of the five sectors              {os.path.join(out, 'map.png')}")
    else:
        print(f"  the scene as the central eye sees it {os.path.join(out, 'scene_preview.png')}")
        print(f"  what the two eyes should see         {os.path.join(out, 'target_views.png')}")
    if a.trial:
        print(f"  trial image (not for burning: the scene only between {TRIAL_RING[0]:g} and {TRIAL_RING[1]:g} mm)  {iso}")
        box = "--target Shark --box -5 5 38 42" if radial else "--box " + TRIAL_BOX[scene_kind]
        print(f"  what the eye would see, from that image:\n"
              f"    python scripts\\simulate_window.py --iso \"{iso}\" {box} --eyes 0")
    elif os.path.exists(iso):
        print(f"  image                                {iso}")
        print(f"  how to burn it and view it           {os.path.join(out, 'VIEWING_KEY.md')}")
        print(f"  to burn it:\n"
              f"    powershell -ExecutionPolicy Bypass -File scripts\\burn_wizard.ps1 -Iso \"{iso}\"")


if __name__ == "__main__":
    main()
