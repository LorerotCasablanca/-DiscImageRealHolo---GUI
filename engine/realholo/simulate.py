"""Simulated views of a disc hologram: levels from the engine's bytes or from the burned image, eye images at
several positions and accommodations, the ideal point projections for comparison, PNG output."""
import math

import numpy as np

from dvdgrating.holo.channel import CATEGORY_OF, FastEfm, FRAMES_PER_SECTOR

from .eye import EyeSim

try:
    import cupy as cp
except ImportError:                                   # pragma: no cover
    cp = None


def engine_levels(engine, frame_bytes, seed=11):
    """levels(a, b) of the engine's frames from its own bytes (random sign per frame, as the recorder's DSV)."""
    efm = FastEfm(cp)
    rng = np.random.default_rng(seed)
    start = rng.random(engine.F) < 0.5

    def levels(a, b):
        return efm.encode(cp.asarray(frame_bytes[a:b]), CATEGORY_OF[engine.kind[a:b]], start[a:b])
    return levels


class _IsoLevels:
    def __init__(self, engine, reader, seed):
        self.engine, self.reader, self.seed = engine, reader, seed

    def selected(self, a, b, indices):
        from .chain import levels_of_frames
        return levels_of_frames(self.reader, self.engine.f[a:b], seed=self.seed, selected=indices)

    def __call__(self, a, b):
        return self.selected(a, b, None)


def iso_levels(engine, reader, seed=7):
    """levels(a, b) of the engine's frames as the burner writes them from the image (full ECC chain)."""
    return _IsoLevels(engine, reader, seed)


def image_window(engine, margin_mm=0.6, eye_span_mm=None):
    """x range (canvas) and y range of the eye images: where the cloud's points appear on the disc for eyes
    anywhere in eye_span_mm (default: the eyebox; deep points move sideways with the eye), plus a margin."""
    d = engine.design
    cx, cy = d.center_mm
    c = engine.cloud
    shift = 0.5 * (d.eyebox_mm if eye_span_mm is None else eye_span_mm) * c["d"] / (d.eye_distance_mm + c["d"])
    x0, x1 = cx + (c["xcr"] - np.abs(shift)).min() - margin_mm, cx + (c["xcr"] + np.abs(shift)).max() + margin_mm
    y0, y1 = cy + c["ycr"].min() - margin_mm, cy + c["ycr"].max() + margin_mm
    return (x0, x1), (y0, y1)


def pupil_samples(design, lit_width_mm, window_width_mm, wavelength_nm=None, safety=1.3):
    """Samples across the pupil so that the image's aliases (period lambda D / sample spacing on the disc) of the
    lit region stay outside the image window."""
    lam = (wavelength_nm or design.wavelength_nm) * 1e-6
    n = safety * design.pupil_mm * 0.5 * (lit_width_mm + window_width_mm) / (lam * design.eye_distance_mm)
    return max(256, int(math.ceil(n / 32.0)) * 32)


def render(engine, levels, eye_dx=(0.0,), focus=(None,), wavelengths=None, weights=None, nx=640, ybin_mm=0.05,
           turn_stride=1, window=None, n_pupil=None, say=print, chunk=20000, progress=None, *, chunk_progress=None):
    """{(eye_dx, focus): image (ny, nx)} summed over the source's spectral samples. focus None: the cloud's mean
    depth. turn_stride n > 1 keeps one turn in n, drawn at random (faster, fewer turns interfere per pixel). Not
    every n-th turn: the turns are dealt out to the wires in a fixed order of 32, and a regular subset would show
    some wires only. progress(done, total), if supplied, after every eye position and wavelength.
    chunk_progress(fraction) reports intermediate work within long batches before the first image is ready."""
    d = engine.design
    (xr, yr) = window or image_window(engine)
    lam = wavelengths or [d.wavelength_nm]
    if n_pupil is None:
        n_pupil = pupil_samples(d, engine.box[1] - engine.box[0], xr[1] - xr[0], min(lam))
    sim = EyeSim(d, engine.r, engine.th, engine.t_mm, yr, ybin_mm=ybin_mm, n_pupil=n_pupil)
    mask = None
    if turn_stride > 1:
        keep = np.random.default_rng(20250).random(int(engine.turn.max()) + 1) < 1.0 / turn_stride
        mask = keep[engine.turn]
    wts = weights or [1.0 / len(lam)] * len(lam)
    if len(wts) != len(lam):
        raise ValueError("Expected one weight per wavelength.")
    mean_depth = float(np.mean(engine.cloud["d"]))
    out = {}
    views = [(ex, lw) for ex in eye_dx for lw in lam]
    # Bound the extra complex64 fields for large patches and dense LED spectra.
    batch = max(1, (256 << 20) // (8 * sim.ny * sim.np))
    for start in range(0, len(views), batch):
        group = views[start:start + batch]

        def report(done, total):
            chunk_progress((start + len(group) * done / total) / len(views))

        fields = sim.pupil_fields(levels, group, frame_mask=mask, chunk=chunk,
                                  progress=report if chunk_progress is not None else None)
        for i, ((ex, lw), U) in enumerate(zip(group, fields), start):
            k = i % len(lam)
            for fz in focus:
                fd = mean_depth if fz is None else fz
                img = sim.retina(U, xr, nx, fd, ex, lw) * wts[k]
                out[ex, fz] = img if k == 0 else out[ex, fz] + img
            del U
            if progress is not None:
                progress(i + 1, len(views))
            if k + 1 == len(lam):
                say(f"  eye {ex:+.0f} mm: {len(lam)} wavelength(s), {len(focus)} focus setting(s)")
    return out, (xr, yr)


def view_weights(cloud, eye_dx):
    """Light of every point towards an eye at eye_dx (mm): its radiance profile interpolated there for a scene cloud
    (cloud "L" over cloud "eyes"), 1 for a line drawing."""
    if "L" not in cloud:
        return np.ones(cloud["x"].size)
    eyes = np.asarray(cloud["eyes"], dtype=np.float64)
    L = np.asarray(cloud["L"], dtype=np.float64)
    t = np.interp(eye_dx, eyes, np.arange(eyes.size))
    i = min(int(t), eyes.size - 2)
    f = t - i
    return L[:, i] * (1 - f) + L[:, i + 1] * f


def ideal(engine, eye_dx, window, nx, ny, blur_px=1.2):
    """The cloud as the eye at eye_dx should see it (line of sight through every point, at its row), blurred; scene
    points weighted by their radiance towards that eye (hidden ones are 0)."""
    d = engine.design
    (x0, x1), (y0, y1) = window
    cx, cy = d.center_mm
    c = engine.cloud
    D = d.eye_distance_mm
    ex = cx + eye_dx
    X = ex + (cx + c["x"] - ex) * D / (D + c["d"])
    Y = cy + c["ycr"]
    img = np.zeros((ny, nx))
    i = np.round((y1 - Y) / (y1 - y0) * (ny - 1)).astype(int)
    j = np.round((X - x0) / (x1 - x0) * (nx - 1)).astype(int)
    ok = (i >= 0) & (i < ny) & (j >= 0) & (j < nx)
    np.add.at(img, (i[ok], j[ok]), view_weights(c, eye_dx)[ok])
    if blur_px > 0:
        r = int(3 * blur_px) + 1
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / blur_px) ** 2)
        k /= k.sum()
        img = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 0, img)
        img = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 1, img)
    return img


def _blur(img, sx, sy):
    def k(s):
        r = int(3 * s) + 1
        v = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
        return v / v.sum()
    kx, ky = k(sx), k(sy)
    out = np.apply_along_axis(lambda v: np.convolve(v, kx, "same"), 1, img)
    return np.apply_along_axis(lambda v: np.convolve(v, ky, "same"), 0, out)


def metrics(sim, ref):
    """Figures of a simulated view against the ideal one (same grid): their correlation (both smoothed to about the
    eye's resolution); the mean on the drawing (where the ideal is above a quarter of its peak) and off it (below
    2 %), in the simulation's units (levels +-1, comparable between runs with the same grid), and their ratio; the
    grain along the drawing (std / mean of the smoothed image on it: speckle and unevenness together)."""
    a, b = _blur(sim, 2.0, 1.0), _blur(ref, 2.0, 1.0)
    on = b > 0.25 * b.max()
    off = b < 0.02 * b.max()
    off_mean = float(sim[off].mean()) if off.any() else float("nan")      # a filled scene may leave no background
    return {"correlation": round(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 3),
            "line_to_background": round(float(sim[on].mean() / max(off_mean, 1e-30)), 1) if off.any() else float("nan"),
            "on_mean": float(sim[on].mean()), "off_mean": off_mean,
            "grain_on_lines": round(float(a[on].std() / a[on].mean()), 3),
            "on_share": round(float(on.mean()), 4)}


def marker_ratio(sim, ref, window, centre_xy, side_mm):
    """A filled square against the lines of the drawing, in a simulated view smoothed to about the eye's resolution:
    the means inside the square (its central 70 %) and along the lines away from it, and their ratio."""
    (x0, x1), (y0, y1) = window
    ny, nx = sim.shape
    X = x0 + np.arange(nx) * (x1 - x0) / (nx - 1)
    Y = y1 - np.arange(ny) * (y1 - y0) / (ny - 1)
    dx, dy = np.abs(X - centre_xy[0])[None, :], np.abs(Y - centre_xy[1])[:, None]
    a = _blur(sim, 2.0, 1.0)
    inside = (dx < 0.35 * side_mm) & (dy < 0.35 * side_mm)
    lines = (ref > 0.25 * ref.max()) & ~((dx < 0.8 * side_mm) & (dy < 0.8 * side_mm))
    m, l = float(a[inside].mean()), float(a[lines].mean())
    return {"square_mean": m, "lines_mean": l, "lines_to_square": round(l / max(m, 1e-30), 2)}


def to_png(img, path, gamma=0.5, clip_percentile=99.7, scale=None, aspect_y=1.0, label=None):
    """Save an intensity image (row 0 = top) as an 8-bit PNG with a display gamma; aspect_y stretches rows so that
    both axes are in mm. Returns the scale used (for shared scaling between images)."""
    from PIL import Image, ImageDraw
    v = np.asarray(img, dtype=np.float64)
    s = scale if scale is not None else (np.percentile(v, clip_percentile) or v.max() or 1.0)
    u = np.clip(v / s, 0, 1) ** gamma
    a = (u * 255).astype(np.uint8)
    im = Image.fromarray(a, "L")
    if abs(aspect_y - 1.0) > 1e-3:
        im = im.resize((im.width, max(1, int(round(im.height * aspect_y)))), Image.BILINEAR)
    if label:
        im = im.convert("RGB")
        ImageDraw.Draw(im).text((6, 4), label, fill=(255, 80, 80))
    im.save(path)
    return s


def montage(paths, out, cols):
    from PIL import Image
    ims = [Image.open(p).convert("RGB") for p in paths]
    w = max(i.width for i in ims)
    h = max(i.height for i in ims)
    rows = int(math.ceil(len(ims) / cols))
    m = Image.new("RGB", (cols * w + (cols - 1) * 6, rows * h + (rows - 1) * 6), (40, 40, 40))
    for k, im in enumerate(ims):
        m.paste(im, ((k % cols) * (w + 6), (k // cols) * (h + 6)))
    m.save(out)
