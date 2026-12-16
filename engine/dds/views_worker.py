"""Frames for a multi-view picture (the DDS "B&W animation"): N views of a 3D scene, or N frames of a video or GIF.

The B&W animation writes its N frames on carriers at equal steps of u (dvdgrating.presets.animation_u). At 12 and
6 o'clock its design viewer faces the hub from 50 cm with a lamp at hub height to the right; moving the head to the
right shows the next frames, the same frame over the whole picture, and the two eyes see frames about
presets.frames_apart(N) apart (frame 0 is the leftmost). So a picture whose frame k shows the scene from the eye
position x_k = D (u_k - mean u), D = 500 mm, shows it in depth, with motion parallax. Each view is the scene projected
onto the disc plane from that eye, as through a window: points in front of the disc (relief) move against the head,
points behind it move with it. Under white light each eye also sees the neighbouring frames, in other colours, so
deep scenes get coloured fringes: keep them a few millimetres deep. At 3 and 9 o'clock both eyes see the same frame
and the views only play as the disc is tilted.

Video and GIF frames are taken at equal steps of time; whatever moves between them becomes what the head sees move.

    python views_worker.py --job request.json   writes view-000.png ... and views.json into the job's output_dir
    python views_worker.py --describe           the supported file types and limits
"""
import argparse
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from PIL import Image, ImageSequence

FORMAT = "discimagerealholo-views"
MAX_VIEWS = 255                 # dvdgrating.presets.MAX_FRAMES
CLEAN_VIEWS = 64                # presets.STRIPES_FROM - 1: more show fine lines from close by
EYE_DISTANCE_MM = 500.0         # presets.EYE_DISTANCE_MM: the B&W animation is designed for 50 cm
SCENES = (".xml", ".scene.json")
MODELS = (".obj", ".ply", ".stl", ".glb", ".gltf", ".off")
ANIMATED = (".gif", ".webp", ".png", ".apng")
VIDEOS = (".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm", ".wmv", ".mpg", ".mpeg")
PLACEMENTS = ("front", "through", "behind")


def say(fraction, text):
    print(f"@progress {max(0.0, min(1.0, fraction)):.3f} {text}", flush=True)


def kind_of(path):
    name = str(path).lower()
    for kind, suffixes in (("scene", SCENES), ("model", MODELS), ("animated", ANIMATED), ("video", VIDEOS)):
        if name.endswith(suffixes):
            return kind
    raise ValueError(f"{Path(path).name}: not a 3D scene, 3D model, animated image or video this tool reads.")


def eye_offsets_mm(n, eye_mm=EYE_DISTANCE_MM):
    """Horizontal eye positions (mm, right positive, from the design viewer's centre in front of the hub) that see
    the n frames of a B&W animation designed for 50 cm, and how many frames apart the two eyes are."""
    from dvdgrating import presets
    u = np.asarray(presets.animation_u(n), dtype=np.float64)
    return eye_mm * (u - u.mean()), float(presets.frames_apart(n))


def frame_times(n, start, end):
    """n instants from start to end, both included."""
    if n == 1:
        return [start]
    return [start + (end - start) * k / (n - 1) for k in range(n)]


# ---------------------------------------------------------------- videos and animated images
def animated_frames(path, n, start_s=0.0, end_s=None):
    """(PIL images, note) n frames of an animated image at equal steps of time."""
    with Image.open(path) as im:
        frames, starts, t = [], [], 0.0
        for frame in ImageSequence.Iterator(im):
            starts.append(t)
            t += max(float(frame.info.get("duration", 100) or 100), 1.0) / 1000.0
            rgba = frame.convert("RGBA")
            black = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            frames.append(Image.alpha_composite(black, rgba).convert("RGB"))
    if len(frames) < 2:
        raise ValueError(f"{Path(path).name} is not animated: use a video, a GIF or a 3D scene with several frames.")
    end = starts[-1] if end_s is None or end_s <= 0 else min(float(end_s), starts[-1])
    start = max(0.0, min(float(start_s), end))
    picks = sorted({int(np.searchsorted(starts, t, side="right") - 1) for t in frame_times(n, start, end)})
    if len(picks) < 2:
        raise ValueError("The chosen stretch holds a single frame: choose a longer one.")
    note = None
    if len(picks) < n:
        note = f"The chosen stretch has only {len(picks)} different frames, so {len(picks)} views were made."
    return [frames[i] for i in picks], note


def video_frames(path, n, start_s=0.0, end_s=None, progress=None):
    """(PIL images, note) n frames of a video at equal steps of time, decoded by Qt Multimedia (FFmpeg)."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEventLoop, QUrl
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtMultimedia import QMediaMetaData, QMediaPlayer, QVideoSink

    app = QGuiApplication.instance() or QGuiApplication([])
    player, sink = QMediaPlayer(), QVideoSink()
    player.setVideoOutput(sink)
    latest, errors = [None], []
    sink.videoFrameChanged.connect(lambda f: latest.__setitem__(0, f))
    player.errorOccurred.connect(lambda _e, text: errors.append(text))
    loop = QEventLoop()

    def wait(done, seconds):
        t0 = time.monotonic()
        while not done() and not errors and time.monotonic() - t0 < seconds:
            loop.processEvents(QEventLoop.AllEvents, 20)
        return done()

    player.setSource(QUrl.fromLocalFile(str(Path(path).resolve())))
    wait(lambda: player.mediaStatus() in (QMediaPlayer.LoadedMedia, QMediaPlayer.InvalidMedia), 20)
    if errors or player.mediaStatus() != QMediaPlayer.LoadedMedia or player.duration() <= 0:
        raise ValueError(f"{Path(path).name}: cannot open this video" + (f" ({errors[0]})" if errors else "") + ".")
    fps = float(player.metaData().value(QMediaMetaData.VideoFrameRate) or 0) or 25.0
    frame_ms = 1000.0 / fps
    last = max(0.0, player.duration() - frame_ms)
    end = last if end_s is None or end_s <= 0 else min(float(end_s) * 1000.0, last)
    start = max(0.0, min(float(start_s) * 1000.0, end))
    available = int((end - start) / frame_ms) + 1
    note = None
    if available < n:
        note = f"The chosen stretch has only {available} frames, so {available} views were made."
        n = max(2, available)
    player.pause()
    images = []
    for k, t in enumerate(frame_times(n, start, end)):
        latest[0] = None
        player.setPosition(int(round(t)))

        def arrived():
            f = latest[0]
            return f is not None and f.isValid() and abs(f.startTime() / 1000.0 - t) <= 1.5 * frame_ms + 5

        if not wait(arrived, 10) and (latest[0] is None or not latest[0].isValid()):
            raise ValueError(f"{Path(path).name}: no picture at {t / 1000:.2f} s" + (f" ({errors[0]})" if errors else ""))
        image = latest[0].toImage().convertToFormat(latest[0].toImage().Format.Format_RGB888)
        w, h, stride = image.width(), image.height(), image.bytesPerLine()
        rows = np.frombuffer(image.constBits(), dtype=np.uint8, count=stride * h).reshape(h, stride)
        images.append(Image.fromarray(rows[:, :3 * w].reshape(h, w, 3).copy(), "RGB"))
        if progress:
            progress((k + 1) / n)
    player.stop()
    del app
    return images, note


# ---------------------------------------------------------------- 3D scenes
def _mitsuba():
    import mitsuba as mi
    import drjit as dr
    problems = []
    for variant in ("cuda_ad_rgb", "llvm_ad_rgb"):
        try:
            mi.set_variant(variant)
            dr.eval(mi.Float([1.0]) + 1.0)
            return mi, dr
        except Exception as exc:                            # (no NVIDIA card / no LLVM: try the next one)
            problems.append(f"{variant}: {exc}")
    raise RuntimeError("Rendering 3D views needs an NVIDIA graphics card (or LLVM) for Mitsuba. " + "; ".join(problems))


def _scene_xml(path):
    """The Mitsuba XML of a scene file: itself, or the one a scene editor arrangement (.scene.json) was exported to."""
    path = Path(path)
    if path.name.lower().endswith(".scene.json"):
        state = json.loads(path.read_text(encoding="utf-8"))
        xml = path.with_name(state.get("scene") or (path.name[:-len(".scene.json")] + ".xml"))
        if not xml.is_file():
            raise ValueError(f"{path.name} has no exported scene ({xml.name} is missing): in Make views choose "
                             "\"From the scene editor\", or the .xml in the scene folder of a computed hologram job.")
        return xml
    return path


def load_scene(path, mi, temp):
    """(scene, camera-to-world 4x4, camera-frame points that bound what is seen). Camera frame as Mitsuba's sensors:
    x left, y up, z forward. A bare model is looked at from its +z side, y up, with an even grey and two lights."""
    if kind_of(path) == "scene":
        scene = mi.load_file(str(_scene_xml(path)))
        sensors = scene.sensors()
        if not sensors:
            raise ValueError(f"{Path(path).name} has no camera (sensor): it decides from where the scene is looked at.")
        m = np.array(sensors[0].world_transform().matrix, dtype=np.float64)
        to_world = m.reshape(4, 4) if m.size == 16 else m[..., 0]
        sensor = sensors[0]
        w, h = (int(v) for v in sensor.film().crop_size())
        nx = 240
        ny = max(2, int(round(nx * h / w)))
        u, v = np.meshgrid((np.arange(nx) + 0.5) / nx, (np.arange(ny) + 0.5) / ny)
        ray, _ = sensor.sample_ray(0.0, 0.5, mi.Point2f(mi.Float(u.ravel().astype(np.float32)),
                                                       mi.Float(v.ravel().astype(np.float32))), mi.Point2f(0.5, 0.5))
        si = scene.ray_intersect(ray)
        ok = np.array(si.is_valid()).astype(bool)
        P = np.stack([np.array(si.p.x), np.array(si.p.y), np.array(si.p.z)], axis=1).astype(np.float64)[ok]
        to_cam = np.linalg.inv(to_world)
        P_cam = P @ to_cam[:3, :3].T + to_cam[:3, 3]
    else:
        import trimesh
        mesh = trimesh.load(str(path), force="mesh")
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
            raise ValueError(f"{Path(path).name}: no triangles found.")
        ply = Path(temp) / "model.ply"
        trimesh.Trimesh(mesh.vertices, mesh.faces, process=False).export(str(ply))
        scene = mi.load_dict({
            "type": "scene",
            "model": {"type": "ply", "filename": str(ply),
                      "bsdf": {"type": "twosided", "material": {"type": "diffuse",
                                                                "reflectance": {"type": "rgb", "value": 0.8}}}},
            "ambient": {"type": "constant", "radiance": {"type": "rgb", "value": 0.25}},
            "key": {"type": "directional", "direction": [0.6, -0.6, -0.55],
                    "irradiance": {"type": "rgb", "value": 2.5}}})
        to_world = np.diag([-1.0, 1.0, -1.0, 1.0])          # camera on the model's +z side looking towards -z
        P_cam = np.asarray(mesh.vertices, dtype=np.float64) * np.array([-1.0, 1.0, -1.0])
    if len(P_cam) == 0:
        raise ValueError(f"{Path(path).name}: the camera sees nothing.")
    if not scene.emitters():
        raise ValueError(f"{Path(path).name} has no lights.")
    return scene, to_world, P_cam


class SceneMap:
    """design (mm; x right, y up, z towards the viewer, origin at the picture's centre on the disc)
    = (0, 0, z0) + diag(-s, s, -s k) (camera - centre); camera = the scene camera's frame."""

    def __init__(self, to_world, centre, s, k, z0):
        self.to_world = np.asarray(to_world, dtype=np.float64)
        self.centre = np.asarray(centre, dtype=np.float64)
        self.lin = np.array([-s, s, -s * k])
        self.z0 = float(z0)

    def design_to_world(self, p):
        cam = self.centre + (np.asarray(p, dtype=np.float64) - [0.0, 0.0, self.z0]) / self.lin
        return cam @ self.to_world[:3, :3].T + self.to_world[:3, 3]

    def direction_to_world(self, d):
        return (np.asarray(d, dtype=np.float64) / self.lin) @ self.to_world[:3, :3].T


def fit(P_cam, to_world, width_mm, depth_mm, placement, eyes_xy, eye_mm=EYE_DISTANCE_MM):
    """(SceneMap, height_mm): the scene as large as fits a picture width_mm wide in every view, its depth squeezed or
    stretched to depth_mm, in front of the disc, through it or behind it. eyes_xy: (n, 2) eye positions (mm) from
    the picture's centre."""
    lo, hi = P_cam.min(0), P_cam.max(0)
    ext = np.maximum(hi - lo, 1e-9)
    aspect = float(np.clip(ext[1] / ext[0], 0.25, 4.0))
    height_mm = width_mm * aspect
    # the farthest any point off the disc plane is seen moved from where it is, by the outermost eye
    z_max = depth_mm * (0.5 if placement == "through" else 1.0)
    eyes_xy = np.abs(np.asarray(eyes_xy, dtype=np.float64)).max(0)
    sway_x = z_max * (eyes_xy[0] + width_mm / 2) / (eye_mm - z_max)
    sway_y = z_max * (eyes_xy[1] + height_mm / 2) / (eye_mm - z_max)
    s = 0.97 * min(max(width_mm - 2.0 * sway_x, 0.2 * width_mm) / ext[0],
                   max(height_mm - 2.0 * sway_y, 0.2 * height_mm) / ext[1])
    k = depth_mm / (s * ext[2]) if ext[2] > 1e-9 * ext.max() else 1.0
    z0 = {"front": 0.5, "through": 0.0, "behind": -0.5}[placement] * depth_mm
    return SceneMap(to_world, 0.5 * (lo + hi), s, k, z0), height_mm


def render_views(path, n, width_mm, depth_mm, placement="front", size_px=480, spp=64, center_mm=(0.0, 43.0),
                 progress=None):
    """(PIL grey images, note, height_mm, eyes_mm): the n views of a 3D scene for a B&W animation whose picture is
    centred at center_mm on the disc (hub at the origin, 12 o'clock up): the viewer the B&W animation is made for
    faces the hub, so the eyes are below a picture at 12 o'clock and above one at 6 o'clock."""
    mi, dr = _mitsuba()
    eyes, _ = eye_offsets_mm(n)
    px, py = (float(c) for c in center_mm)
    eyes_xy = np.stack([eyes - px, np.full(n, -py)], axis=1)
    with tempfile.TemporaryDirectory(prefix="discholo-views-") as temp:
        scene, to_world, P_cam = load_scene(path, mi, temp)
        m, height_mm = fit(P_cam, to_world, width_mm, depth_mm, placement, eyes_xy)
        nx = int(size_px)
        ny = max(2, int(round(nx * height_mm / width_mm)))
        integrator = mi.load_dict({"type": "path", "max_depth": 6, "hide_emitters": True})
        spp = int(spp)
        # the same samples in every view, so that what noise is left stays put instead of sparkling as the head moves
        jitter = np.random.default_rng(1).random((spp, 2)) if spp > 1 else np.full((1, 2), 0.5)
        batch = max(1, min(spp, 2_000_000 // (nx * ny)))
        jx, jy = np.meshgrid(np.arange(nx), np.arange(ny))
        points = []                                         # (X, Y) on the disc of each batch of samples, on the GPU
        for s0 in range(0, spp, batch):
            j = jitter[s0:s0 + batch]
            X = -0.5 * width_mm + (jx.ravel()[None, :] + j[:, :1]) * width_mm / nx
            Y = 0.5 * height_mm - (jy.ravel()[None, :] + j[:, 1:]) * height_mm / ny
            points.append((s0, mi.Float(X.ravel().astype(np.float32)), mi.Float(Y.ravel().astype(np.float32))))
        # world direction of the ray from the eye (ex, ey, D) through (X, Y, 0): M (X - ex, Y - ey, -D)
        M = m.to_world[:3, :3] @ np.diag(1.0 / m.lin)
        sampler = mi.load_dict({"type": "independent"})
        views = []
        for v, (ex, ey) in enumerate(eyes_xy):
            o_w = m.design_to_world(np.array([[ex, ey, EYE_DISTANCE_MM]]))[0]
            acc = np.zeros(nx * ny, dtype=np.float64)
            for s0, X, Y in points:
                dx, dy = X - dr.opaque(mi.Float, float(ex)), Y - float(ey)
                d = mi.Vector3f(*(float(M[i, 0]) * dx + float(M[i, 1]) * dy - float(M[i, 2] * EYE_DISTANCE_MM)
                                  for i in range(3)))
                ray = mi.Ray3f(mi.Point3f(*(dr.opaque(mi.Float, float(c)) for c in o_w)), dr.normalize(d))
                sampler.seed(dr.opaque(mi.UInt32, s0), dr.width(X))   # opaque: one compiled kernel for every seed
                li, _, _ = integrator.sample(scene, sampler, ray, None, True)
                acc += np.array(mi.luminance(li), dtype=np.float64).reshape(-1, nx * ny).sum(0)
                del li, ray, d, dx, dy
            views.append((acc / spp).reshape(ny, nx))
            if progress:
                progress((v + 1) / n, f"View {v + 1} of {n} (eye {eyes[v]:+.1f} mm)")
        del points, sampler, integrator, scene
        dr.flush_malloc_cache()
    stack = np.stack(views)
    lit = stack[stack > 0]
    white = float(np.percentile(lit, 99.5)) if lit.size else 1.0
    linear = np.clip(stack / max(white, 1e-12), 0.0, 1.0)
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    images = [Image.fromarray((f * 255.0 + 0.5).astype(np.uint8), "L") for f in srgb]
    return images, None, height_mm, eyes


# ---------------------------------------------------------------- the job
def check(job):
    source = Path(job["source"])
    if not source.is_file():
        raise ValueError(f"{source} does not exist.")
    kind = kind_of(source)
    n = job.get("views")
    if not isinstance(n, int) or isinstance(n, bool) or not 2 <= n <= MAX_VIEWS:
        raise ValueError(f"Choose 2 to {MAX_VIEWS} views.")
    if kind in ("scene", "model"):
        width, depth = float(job.get("width_mm", 20.0)), float(job.get("depth_mm", 3.0))
        center = job.get("picture_center_mm", [0.0, 43.0])
        if not (2.0 <= width <= 120.0 and 0.1 <= depth <= 40.0 and job.get("placement", "front") in PLACEMENTS
                and 64 <= int(job.get("size_px", 480)) <= 1600 and 1 <= int(job.get("spp", 64)) <= 1024
                and len(center) == 2 and all(math.isfinite(float(c)) and abs(float(c)) <= 60 for c in center)):
            raise ValueError("Width 2-120 mm, depth 0.1-40 mm, size 64-1600 px, 1-1024 samples, centre on the disc.")
    out = Path(job["output_dir"])
    if out.exists() and (any(out.glob("view-*.png")) or (out / "views.json").exists()):
        raise ValueError(f"{out} already holds views: choose a new folder.")
    return source, kind, n, out


def run(job):
    source, kind, n, out = check(job)
    t0 = time.monotonic()
    meta = {"format": FORMAT, "version": 1, "source": str(source.resolve()), "kind": kind}
    if kind in ("scene", "model"):
        say(0.0, "Loading the 3D scene")
        width, depth = float(job.get("width_mm", 20.0)), float(job.get("depth_mm", 3.0))
        placement = job.get("placement", "front")
        center = [float(c) for c in job.get("picture_center_mm", [0.0, 43.0])]
        images, note, height, eyes = render_views(
            source, n, width, depth, placement, int(job.get("size_px", 480)), int(job.get("spp", 64)), center,
            progress=lambda f, text: say(0.02 + 0.93 * f, text))
        meta.update(width_mm=width, height_mm=round(height, 3), depth_mm=depth, placement=placement,
                    picture_center_mm=center, eye_distance_mm=EYE_DISTANCE_MM,
                    eye_offsets_mm=[round(float(x), 3) for x in eyes])
    else:
        say(0.0, "Reading the frames")
        start, end = float(job.get("start_s", 0.0)), job.get("end_s")
        end = None if end in (None, 0, 0.0) else float(end)
        if kind == "animated":
            images, note = animated_frames(source, n, start, end)
        else:
            images, note = video_frames(source, n, start, end, progress=lambda f: say(0.02 + 0.93 * f, "Reading the frames"))
        meta.update(start_s=start, end_s=end)
    n = len(images)
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for k, image in enumerate(images):
        name = f"view-{k:03d}.png"
        image.save(out / name)
        names.append(name)
    _, apart = eye_offsets_mm(n)
    meta.update(views=n, frames=names, frames_apart=round(apart, 3), seconds=round(time.monotonic() - t0, 1))
    if note:
        meta["note"] = note
    (out / "views.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    say(1.0, f"{n} views written")
    return {"frames": [str((out / name).resolve()) for name in names], "folder": str(out.resolve()),
            "aspect": images[0].height / images[0].width, "frames_apart": apart, "note": note,
            "width_mm": meta.get("width_mm")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", type=Path)
    parser.add_argument("--describe", action="store_true")
    args = parser.parse_args()
    if args.describe:
        print(json.dumps({"scenes": SCENES, "models": MODELS, "animated": ANIMATED, "videos": VIDEOS,
                          "max_views": MAX_VIEWS, "clean_views": CLEAN_VIEWS}))
        return 0
    if not args.job:
        parser.error("--job is required")
    try:
        result = run(json.loads(args.job.read_text(encoding="utf-8-sig")))
        print("@result " + json.dumps(result), flush=True)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print("@error " + str(exc).replace("\n", " "), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
