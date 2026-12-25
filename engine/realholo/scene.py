"""Path-traced scenes as disc holograms.

A Mitsuba scene (the XML scenes of HoloPathTracer and Binary Path Tracing; its first sensor is the viewer) is fitted
automatically into the one static frame a disc holds, then sampled into the point cloud of an engine.SceneEngine,
every point with its radiance towards every eye position across the eyebox.

1. Probe. Rays through a grid of the scene camera's film, followed through mirrors and glass (delta lobes) to the
   first non-delta surface: the virtual image points P' = o + OPL d the camera sees (the coherent segment of
   binpath.tracer). They are what the frame holds: the camera's framing crops the scene.
2. Fit. The design frame (mm, origin at the patch centre on the disc, x right, y up, z towards the viewer) and the
   camera frame (Mitsuba: x left, y up, z forward) are joined by (SceneMap)
       cam = centre + diag(-1, 1, -1 / k) (p - offset) / s
   The scene keeps its viewing direction, scaled by s (mm per scene unit) about the centre of what the camera sees,
   its depth further scaled by k, its nearest point near_mm behind the disc and its drawing centred on the patch. s is
   the largest for which every footprint stays in the recordable ring and every grating period in the band a burner
   writes (fit.fit_scale, as for the cubes). k = 1 unless the depth would pass max_depth_mm; then ("auto") the depth
   is compressed, down to min_depth_scale, before s gives way. The eyes (design (x_e, 0, D)) become points of the
   scene near its camera: the perspective changes only as much as the new viewing distance asks.
3. Sampling. From a few eye positions (the centre first, then the edges and the quarters of the eyebox) rays through a
   grid on the disc, spacing_mm across and row_mm up (the engine's rows); their virtual points are the candidates.
   A candidate that an earlier sampling eye also sees is dropped after step 4 (it is there already); what is left of
   a side eye's candidates is what it discovers behind the edges of nearer things.
4. Evaluation. Every candidate from K eye positions spread evenly over the eyebox, spp paths each: the ray from the
   eye towards the point, through mirrors and glass. Where its virtual point is the candidate (within 0.75 sampling
   steps across the ray and max(0.5 mm, 3 % of the depth) along it) the eye sees it, with the radiance leaving its
   surface (emission + next-event estimation + n_amp nested path-traced bounces: the incoherent amplitude of
   binpath.tracer) times the throughput of the delta chain; elsewhere it is hidden (occlusion) or not shown (a
   reflection seen from outside the mirror's angle). L (N, K) is the mean over the paths of one channel of an RGB
   render (r: the red laser) or of its luminance (y).

Points with no light towards any eye are dropped; highlights are clipped at clip_percentile of the points' maxima.
"""
import dataclasses
import math
import os
import time

import numpy as np

from .fit import fits, fit_scale

os.environ.setdefault("OPTIX_CACHE_MAXSIZE", "0")   # as run_dmd.py: no OptiX disk cache (its database errors, 7012)
import drjit as dr                                     # noqa: E402
import mitsuba as mi                                   # noqa: E402

VARIANT = "cuda_ad_rgb"
mi.set_variant(VARIANT)
CHANNELS = {"r": 0, "g": 1, "b": 2, "y": -1}
LANES = 1 << 21                   # paths per launch (a 6 GB card holds several launches of this size)


def _ch(spec, ch):
    return mi.luminance(spec) if ch < 0 else spec[ch]


@dr.syntax
def _coherent(scene, sampler, ray0, ctx, ch, max_delta, enabled=True):
    """Follow delta lobes accumulating the optical path until the first non-delta lobe (binpath.tracer)."""
    n = dr.width(ray0.d)
    ray = mi.Ray3f(ray0)
    active = dr.full(mi.Bool, True, n) & enabled
    found = dr.full(mi.Bool, False, n)
    opl = dr.zeros(mi.Float, n)
    eta = dr.full(mi.Float, 1.0, n)
    beta = dr.full(mi.Float, 1.0, n)
    depth = dr.zeros(mi.UInt32, n)
    si_p = dr.zeros(mi.SurfaceInteraction3f, n)
    wo_p = dr.zeros(mi.Vector3f, n)
    pdf_p = dr.zeros(mi.Float, n)
    while active:
        si = scene.ray_intersect(ray, active)
        active &= si.is_valid()
        bsdf = si.bsdf(ray)
        bs, w = bsdf.sample(ctx, si, sampler.next_1d(active), sampler.next_2d(active), active)
        opl = dr.select(active, opl + eta * si.t, opl)
        stop = active & ~mi.has_flag(bs.sampled_type, mi.BSDFFlags.Delta)
        found |= stop
        si_p = dr.select(stop, si, si_p)
        wo_p = dr.select(stop, si.to_world(bs.wo), wo_p)
        pdf_p = dr.select(stop, bs.pdf, pdf_p)
        active &= ~stop
        beta = dr.select(active, beta * _ch(w, ch), beta)
        refr = active & mi.has_flag(bs.sampled_type, mi.BSDFFlags.Transmission)
        eta = dr.select(refr, eta * bs.eta, eta)
        ray = si.spawn_ray(si.to_world(bs.wo))
        depth += 1
        active &= depth <= max_delta
    return found, opl, beta, si_p, wo_p, pdf_p


@dr.syntax
def _incoherent(scene, sampler, si, found, wo_p, pdf_p, ctx_smooth, integrator, n_amp, ch):
    """Non-delta radiance leaving P towards the viewer, over the non-delta lobe's selection probability
    (binpath.tracer._incoherent_amplitude)."""
    bsdf = si.bsdf()
    pdf_smooth = bsdf.pdf(ctx_smooth, si, si.to_local(wo_p), found)
    sel = dr.select(found & (pdf_p > 0), pdf_smooth / pdf_p, 0.0)
    radiance = dr.select(found, _ch(si.emitter(scene).eval(si, found), ch), 0.0)
    ds, em_w = scene.sample_emitter_direction(si, sampler.next_2d(found), True, found)
    f = bsdf.eval(ctx_smooth, si, si.to_local(ds.d), found)
    radiance += dr.select(found & (ds.pdf > 0), _ch(f, ch) * _ch(em_w, ch), 0.0)
    acc = mi.Float(0.0)
    i = mi.UInt32(0)
    while i < n_amp:
        bs, w = bsdf.sample(ctx_smooth, si, sampler.next_1d(found), sampler.next_2d(found), found)
        ok = found & (bs.pdf > 0)
        ray = mi.RayDifferential3f(si.spawn_ray(si.to_world(bs.wo)))
        li, _, _ = integrator.sample(scene, sampler, ray, None, ok)
        acc += dr.select(ok, _ch(w, ch) * _ch(li, ch), 0.0)
        i += 1
    return (radiance + acc / n_amp) * sel


def _f(a):
    return mi.Float(np.ascontiguousarray(a, dtype=np.float32))


def _vec(cls, v):
    return cls(_f(v[:, 0]), _f(v[:, 1]), _f(v[:, 2]))


def _np3(v):
    return np.stack([np.array(v.x), np.array(v.y), np.array(v.z)], axis=1).astype(np.float64)


def _sampler(seed, n):
    s = mi.load_dict({"type": "independent"})
    s.seed(dr.opaque(mi.UInt32, int(seed) & 0x7FFFFFFF), n)
    return s


def _contexts():
    ctx = mi.BSDFContext()
    smooth = mi.BSDFContext()
    smooth.type_mask = mi.BSDFFlags.Smooth
    return ctx, smooth


def sensor_to_world(scene):
    sensors = scene.sensors()
    if not sensors:
        raise ValueError("the scene has no sensor: its first sensor is the viewer whose view is put on the disc")
    m = np.array(sensors[0].world_transform().matrix, dtype=np.float64)
    return m.reshape(4, 4) if m.size == 16 else m[..., 0]


class SceneMap:
    """Design frame (mm) <-> scene camera frame <-> scene world: cam = centre + diag(-1, 1, -1 / k) (p - offset) / s."""

    def __init__(self, to_world, centre, scale, depth_scale, offset):
        self.to_world = np.asarray(to_world, dtype=np.float64)
        self.to_cam = np.linalg.inv(self.to_world)
        self.centre = np.asarray(centre, dtype=np.float64)
        self.scale, self.depth_scale = float(scale), float(depth_scale)
        self.offset = np.asarray(offset, dtype=np.float64)
        self.lin = np.array([-1.0, 1.0, -1.0 / self.depth_scale]) / self.scale

    def design_to_cam(self, p):
        return self.centre + (np.asarray(p, dtype=np.float64) - self.offset) * self.lin

    def cam_to_design(self, q):
        return (np.asarray(q, dtype=np.float64) - self.centre) / self.lin + self.offset

    def design_to_world(self, p):
        return self.design_to_cam(p) @ self.to_world[:3, :3].T + self.to_world[:3, 3]

    def world_to_design(self, q):
        return self.cam_to_design(np.asarray(q, dtype=np.float64) @ self.to_cam[:3, :3].T + self.to_cam[:3, 3])

    def to_json(self):
        return {"camera_to_world": self.to_world.round(9).tolist(), "centre_camera": self.centre.round(9).tolist(),
                "mm_per_scene_unit": self.scale, "depth_scale": self.depth_scale,
                "offset_mm": self.offset.round(6).tolist(),
                "formula": "camera = centre + diag(-1, 1, -1/depth_scale) (design - offset) / mm_per_scene_unit"}


def probe(scene, n=320, seed=0, max_delta=8):
    """Camera-frame virtual points the scene camera sees (n columns over its film) and the camera's to_world."""
    to_world = sensor_to_world(scene)
    sensor = scene.sensors()[0]
    w, h = (int(v) for v in sensor.film().crop_size())
    ny = max(2, int(round(n * h / w)))
    u, v = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(ny) + 0.5) / ny)
    ray, _ = sensor.sample_ray(0.0, 0.5, mi.Point2f(_f(u.ravel()), _f(v.ravel())), mi.Point2f(0.5, 0.5))
    ctx, _ = _contexts()
    found, opl, *_ = _coherent(scene, _sampler(seed, n * ny), mi.Ray3f(ray), ctx, 0, max_delta)
    ok = np.array(found).astype(bool)
    P = _np3(ray.o) + np.array(opl, dtype=np.float64)[:, None] * _np3(ray.d)
    P = P[ok]
    to_cam = np.linalg.inv(to_world)
    return P @ to_cam[:3, :3].T + to_cam[:3, 3], to_world


def drawing(P_d, D):
    """depth (> 0 behind the disc), xcr, ycr (where the line from the central eye crosses the disc) of design points."""
    d = -P_d[:, 2]
    s = D / (D + d)
    return d, P_d[:, 0] * s, P_d[:, 1] * s


def off_plane(P_d, d_min):
    """Design points with those nearer the disc plane than d_min moved to d_min on their side (a fringe needs some
    depth: Design.d_min_mm), as target.sample_lineset does for lines: a surface that crosses the disc keeps no gap."""
    P = np.array(P_d, dtype=np.float64)
    z = P[:, 2]
    P[:, 2] = np.where(np.abs(z) < d_min, np.where(z > 0, d_min, -d_min), z)
    return P


def cloud_of(P_d, D, **extra):
    d, xcr, ycr = drawing(P_d, D)
    return {"x": P_d[:, 0].copy(), "y": P_d[:, 1].copy(), "d": d, "xcr": xcr, "ycr": ycr,
            "line": np.zeros(len(P_d), dtype=np.int64), **extra}


def place(P_cam, to_world, D, scale, depth_scale, near_mm):
    """The SceneMap that puts the camera-frame points P_cam at this scale: nearest point near_mm behind the disc
    (negative: in front; None: centre the depth range on the disc), drawing centred on the patch."""
    lo, hi = P_cam.min(0), P_cam.max(0)
    centre = 0.5 * (lo + hi)
    oz = 0.0 if near_mm is None else -near_mm - (centre[2] - lo[2]) * depth_scale * scale
    offset = np.array([0.0, 0.0, oz])
    for _ in range(3):
        m = SceneMap(to_world, centre, scale, depth_scale, offset)
        d, xcr, ycr = drawing(m.cam_to_design(P_cam), D)
        k = (D + float(np.median(d))) / D
        offset = offset - np.array([0.5 * (xcr.min() + xcr.max()) * k, 0.5 * (ycr.min() + ycr.max()) * k, 0.0])
    return SceneMap(to_world, centre, scale, depth_scale, offset)


def fit_scene(design, preset, P_cam, to_world, near_mm=6.0, max_depth_mm=40.0, depth_scale=0.0, min_depth_scale=0.1,
              size_mm=0.0, subsample=6000, seed=0, center_depth=False):
    """(SceneMap, y_centre): the largest placement of the probed points that fits the disc (see the module's text).
    depth_scale 0: auto; size_mm > 0: that width (the longest lateral side) instead of the largest."""
    D = design.eye_distance_mm
    rng = np.random.default_rng(seed)
    P = P_cam if len(P_cam) <= subsample else P_cam[rng.choice(len(P_cam), subsample, replace=False)]
    ext = P_cam.max(0) - P_cam.min(0)
    side, depth = float(max(ext[0], ext[1])), float(ext[2])
    room = max_depth_mm - near_mm
    if room <= 0:
        raise ValueError("max depth must be beyond the nearest point")
    if center_depth and near_mm != -max_depth_mm:
        raise ValueError("centred depth needs equal room in front of and behind the disc")
    anchor = None if center_depth else near_mm

    def k_of(s):
        if depth_scale > 0:
            return depth_scale
        return float(np.clip(room / max(s * depth, 1e-12), min_depth_scale, 1.0))

    def make(s):
        return cloud_of(place(P, to_world, D, s, k_of(s), anchor).cam_to_design(P), D)

    if size_mm > 0:
        s = size_mm / side
        if near_mm < 0 and s * depth * k_of(s) > room + 1e-6:
            raise ValueError("the scene is too deep for this placement: reduce Scene width or increase the depth range")
        ok = fits(design, preset, make(s))
        if not ok:
            raise ValueError(f"the scene does not fit the disc {size_mm} mm wide: give a smaller --outer, or 0 for the "
                             f"largest that fits")
        yc = round(0.5 * (ok[0] + ok[-1]), 2)
    else:
        k_min = depth_scale if depth_scale > 0 else min_depth_scale
        hi = min(room / max(k_min * depth, 1e-12), 120.0 / side)
        s, yc = fit_scale(design, preset, make, min(0.5 / side, 0.5 * hi), hi)
    return place(P_cam, to_world, D, s, k_of(s), anchor), yc


def candidates(scene, m, design, P_probe_d, eyes_x, spp=4, max_delta=8, d_max=None, margin_mm=0.3, seed=1,
               d_front=None):
    """Candidate points (design frame) seen through a grid on the disc from each sampling eye, and the index of the
    eye that found each. Virtual points of the same ray within 0.5 mm in depth are one point (glass can send a
    ray's paths to a reflection or through). d_front None: only points at least design.d_min_mm behind the disc are
    kept; else points up to d_front in front of it as well (a relief: the ray meets them before the disc)."""
    D = design.eye_distance_mm
    dp, xcp, ycp = drawing(P_probe_d, D)
    y0, y1 = ycp.min() - margin_mm, ycp.max() + margin_mm
    xc0, xc1 = xcp.min() - margin_mm, xcp.max() + margin_mm
    d_max = float(dp.max()) + 2.0 if d_max is None else d_max
    ys = np.arange(y0, y1, design.row_mm) + 0.5 * design.row_mm
    ctx, _ = _contexts()
    pts, src = [], []
    for si, xe in enumerate(eyes_x):
        Xp = xe + (P_probe_d[:, 0] - xe) * D / (D + dp)
        xs = np.arange(Xp.min() - margin_mm, Xp.max() + margin_mm, design.spacing_mm) + 0.5 * design.spacing_mm
        G = np.stack(np.meshgrid(xs, ys, indexing="xy"), axis=-1).reshape(-1, 2)
        G = np.concatenate([G, np.zeros((len(G), 1))], axis=1)
        E_w = m.design_to_world(np.array([[xe, 0.0, D]]))
        found_pts, ray_id = [], []
        per = max(1, LANES // spp)
        for a in range(0, len(G), per):
            g_w = m.design_to_world(G[a:a + per])
            dirs = g_w - E_w
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            dirs = np.repeat(dirs, spp, axis=0)
            o = np.repeat(E_w, len(dirs), axis=0)
            found, opl, *_ = _coherent(scene, _sampler(seed * 7919 + si * 104729 + a, len(dirs)),
                                       mi.Ray3f(_vec(mi.Point3f, o), _vec(mi.Vector3f, dirs)), ctx, 0, max_delta)
            ok = np.array(found).astype(bool)
            P = m.world_to_design(o[ok] + np.array(opl, dtype=np.float64)[ok, None] * dirs[ok])
            found_pts.append(P)
            ray_id.append(a + np.flatnonzero(ok) // spp)
        P = np.concatenate(found_pts)
        rid = np.concatenate(ray_id)
        d, xcr, ycr = drawing(P, D)
        d_lo = design.d_min_mm if d_front is None else -d_front
        keep = (d >= d_lo) & (d <= d_max) & (xcr >= xc0) & (xcr <= xc1) & (ycr >= y0) & (ycr <= y1)
        P, rid, d = P[keep], rid[keep], d[keep]
        key = rid * 1_000_000 + np.round(d / 0.5).astype(np.int64)
        uniq, inv = np.unique(key, return_inverse=True)
        cnt = np.bincount(inv)
        Pm = np.stack([np.bincount(inv, weights=P[:, c]) / cnt for c in range(3)], axis=1)
        pts.append(Pm)
        src.append(np.full(len(Pm), si))
    return np.concatenate(pts), np.concatenate(src)


def evaluate(scene, m, design, P_d, eyes_x, spp=16, n_amp=1, max_bounces=6, max_delta=8, channel="r", seed=2,
             say=print, progress=None, *, support=None):
    """(L, V) (N, K): radiance of every point towards every eye and the share of its paths that see it.
    progress(done, K), if supplied, is called after every eye position. A false support entry blocks that ray
    without renumbering the sampler lanes of other candidates."""
    D = design.eye_distance_mm
    ch = CHANNELS[channel]
    integrator = mi.load_dict({"type": "path", "max_depth": int(max_bounces), "hide_emitters": True})
    ctx, smooth = _contexts()
    N, K = len(P_d), len(eyes_x)
    L = np.zeros((N, K), dtype=np.float32)
    V = np.zeros((N, K), dtype=np.float32)
    P_w = m.design_to_world(P_d)
    d = -P_d[:, 2]
    tol_lat = 0.75 * design.spacing_mm * (D + d) / D
    tol_along = np.maximum(0.5, 0.03 * np.abs(d))
    per = max(1, LANES // spp)
    t0 = time.time()
    for k, xe in enumerate(eyes_x):
        E_d = np.array([xe, 0.0, D])
        E_w = m.design_to_world(E_d[None, :])[0]
        origin = _vec(mi.Point3f, E_w[None, :])
        for a in range(0, N, per):
            b = min(N, a + per)
            active = tol_lat[a:b] > 0
            if support is not None:
                active &= support[a:b, k]
            if not active.any():
                continue
            dirs = P_w[a:b] - E_w
            distance = np.linalg.norm(dirs, axis=1)
            dirs /= distance[:, None]
            ray = mi.Ray3f(origin, dr.repeat(_vec(mi.Vector3f, dirs), spp))
            sampler = _sampler(seed * 15485863 + k * 7919 + a, (b - a) * spp)
            enabled = True if active.all() else dr.repeat(mi.Bool(active), spp)
            found, opl, beta, si, wo, pdf = _coherent(scene, sampler, ray, ctx, ch, max_delta, enabled)
            # SceneMap is affine: Q = E_d + (P_d - E_d) * opl / distance. The transverse
            # residual is zero, even with depth compression. Convert the along tolerance to world units.
            tol = tol_along[a:b] * distance / np.linalg.norm(P_d[a:b] - E_d, axis=1)
            match = found & (dr.abs(mi.Float64(opl) - dr.repeat(mi.Float64(distance), spp))
                             < dr.repeat(mi.Float64(tol), spp))
            amp = _incoherent(scene, sampler, si, match, wo, pdf, smooth, integrator, int(n_amp), ch)
            rad = dr.select(match, mi.Float64(beta) * mi.Float64(amp), 0.0)
            light = dr.block_sum(rad, spp) / spp
            visible = dr.block_sum(mi.Float64(match), spp) / spp
            dr.eval(light, visible)
            L[a:b, k] = np.maximum(np.asarray(light), 0.0)
            V[a:b, k] = np.asarray(visible)
            del found, opl, beta, si, wo, pdf, amp, sampler
        if k == 0 or (k + 1) % max(1, K // 4) == 0 or k + 1 == K:
            say(f"  eye {k + 1}/{K} ({xe:+.1f} mm): {time.time() - t0:.0f} s")
        if progress is not None:
            progress(k + 1, K)
    dr.flush_malloc_cache()
    return L, V


@dataclasses.dataclass
class SceneOptions:
    near_mm: float = 6.0              # patch: the nearest point behind the disc (< 0: in front of it, a relief)
    max_depth_mm: float = 40.0        # patch: the farthest point behind the disc (< 0: in front of it)
    max_front_mm: float = 100.0       # whole-disc windows: points up to this far in front of the disc are kept
    depth_scale: float = 0.0          # 0: auto (see fit_scene)
    min_depth_scale: float = 0.1
    size_mm: float = 0.0              # 0: the largest that fits
    eye_samples: int = 21             # K eye positions over the eyebox for the radiance profiles
    sample_eyes: int = 5              # of which these find the candidates: centre, edges, quarters
    spp: int = 16                     # paths per point and eye position
    candidate_spp: int = 4
    n_amp: int = 1
    max_bounces: int = 6
    max_delta: int = 8
    channel: str = "r"
    probe: int = 320
    clip_percentile: float = 99.5
    seed: int = 1
    center_depth: bool = False       # patch: centre the probed depth range on the disc, even after shrinking


def sampling_order(K, n):
    """Indices (of K eye positions over the eyebox) of n sampling eyes: centre, edges, quarters, eighths ..."""
    order = [K // 2, 0, K - 1]
    step = (K - 1) / 2.0
    while len(order) < min(n, K):
        step /= 2.0
        for v in np.arange(step, K - 1, 2 * step) if step >= 1 else []:
            i = int(round(v))
            if i not in order:
                order.append(i)
        if step < 1:
            break
    return order[:max(1, min(n, K))]


def trace_scene(path, design, preset, opt=None, say=print):
    """Load, fit, sample and evaluate a Mitsuba scene: (cloud, design with the patch centre set, info). The cloud has
    the keys of target.sample_lineset plus "L" (N, K) radiance and "eyes" (K,) eye positions (design x, mm)."""
    opt = opt or SceneOptions()
    t0 = time.time()
    scene = mi.load_file(str(path))
    P_cam, to_world = probe(scene, opt.probe, seed=opt.seed, max_delta=opt.max_delta)
    if len(P_cam) == 0:
        raise ValueError(f"{path}: the camera sees nothing")
    say(f"scene {os.path.basename(str(path))}: the camera sees {len(P_cam)} points of {opt.probe} columns "
        f"({time.time() - t0:.1f} s)")
    D = design.eye_distance_mm
    K = max(3, int(opt.eye_samples))
    eyes = np.linspace(design.eyebox_rel[0], design.eyebox_rel[1], K)
    order = sampling_order(K, opt.sample_eyes)
    m, yc = fit_scene(design, preset, P_cam, to_world, opt.near_mm, opt.max_depth_mm, opt.depth_scale,
                      opt.min_depth_scale, opt.size_mm, seed=opt.seed, center_depth=opt.center_depth)
    relief = opt.near_mm < design.d_min_mm
    for attempt in range(8):
        dsg = dataclasses.replace(design, center_mm=(0.0, yc))
        P_probe = m.cam_to_design(P_cam)
        t1 = time.time()
        d_front = max(0.0, float(P_probe[:, 2].max())) + 2.0 if relief else None
        d_max = max(opt.max_depth_mm, float(-P_probe[:, 2].max())) + 2.0
        if opt.max_depth_mm < 0:
            d_max = min(d_max, opt.max_depth_mm + 1e-4)
        cand, src = candidates(scene, m, dsg, P_probe, eyes[order], opt.candidate_spp, opt.max_delta,
                               d_max=d_max, seed=opt.seed, d_front=d_front)
        if not len(cand):
            raise ValueError("no surface visible in this depth range: check the scene and depth placement")
        ok = fits(dsg, preset, cloud_of(off_plane(cand, design.d_min_mm) if relief else cand, D))
        if ok:
            yc = round(0.5 * (ok[0] + ok[-1]), 2)
            break
        # what the eyes see from the sides reaches beyond what the camera saw: a little smaller
        m = place(P_cam, to_world, D, 0.95 * m.scale, m.depth_scale, None if opt.center_depth else opt.near_mm)
        say(f"  the candidates from the eyebox's edges do not fit: scale x0.95 ({m.scale:.4g} mm per unit)")
    else:
        raise ValueError("the scene does not fit the disc: try a smaller --eyebox or --max-depth")
    design = dataclasses.replace(design, center_mm=(0.0, yc))
    d_c, xcr_c, ycr_c = drawing(cand, D)
    say(f"fit: {m.scale:.4g} mm per scene unit, depth x{m.depth_scale:.3g}; drawing {np.ptp(xcr_c):.1f} x "
        f"{np.ptp(ycr_c):.1f} mm, depth {d_c.min():.1f}..{d_c.max():.1f} mm, patch centre {yc} mm from the hub; "
        f"{len(cand)} candidates from {len(order)} eyes ({time.time() - t1:.1f} s)")
    t2 = time.time()
    L, V = evaluate(scene, m, design, cand, eyes, opt.spp, opt.n_amp, opt.max_bounces, opt.max_delta, opt.channel,
                    seed=opt.seed + 1, say=say)
    # a candidate an earlier sampling eye sees is a second copy of a point already there
    dup = np.zeros(len(cand), dtype=bool)
    for r in range(1, len(order)):
        mine = src == r
        earlier = np.array([order[q] for q in range(r)])
        dup[mine] = (V[mine][:, earlier] >= 0.5).any(axis=1)
    lmax = L.max(axis=1)
    lit = lmax > 0
    clip = float(np.percentile(lmax[lit], opt.clip_percentile)) if lit.any() else 1.0
    keep = ~dup & (lmax > 1e-3 * clip)
    Lk = np.minimum(L[keep], clip).astype(np.float32)
    kept = off_plane(cand[keep], design.d_min_mm) if relief else cand[keep]
    cloud = cloud_of(kept, D, L=Lk, eyes=eyes.astype(np.float32))
    info = {"scene": os.path.abspath(str(path)), "variant": VARIANT, "mitsuba": mi.__version__, "map": m.to_json(),
            "eyes_mm": eyes.round(3).tolist(), "sampling_eyes_mm": eyes[order].round(3).tolist(),
            "eye_world": [m.design_to_world(np.array([[x, 0.0, D]]))[0].round(9).tolist() for x in eyes[order]],
            "camera_world": to_world[:3, 3].round(9).tolist(),
            "probe_points": int(len(P_cam)), "candidates": int(len(cand)), "duplicates": int(dup.sum()),
            "dark": int((~dup & ~(lmax > 1e-3 * clip)).sum()), "points": int(keep.sum()),
            "points_per_sampling_eye": [int((keep & (src == r)).sum()) for r in range(len(order))],
            "seen_share": float((V[keep] > 0).mean()) if keep.any() else 0.0, "clip": clip,
            "options": dataclasses.asdict(opt), "seconds": {"evaluate": round(time.time() - t2, 1),
                                                            "total": round(time.time() - t0, 1)}}
    say(f"scene cloud: {info['points']} points ({info['duplicates']} seen already, {info['dark']} dark dropped), each "
        f"seen from {100 * info['seen_share']:.0f} % of the {K} eye positions on average; {time.time() - t2:.0f} s")
    return cloud, design, info


# ---------------------------------------------------------------- the whole disc as a window (realholo.window)
def window_map(scene, design, mm_per_unit=1000.0):
    """The SceneMap of a scene written at true scale for a whole-disc window: its camera is the central eye, the disc
    the window eye_distance in front of it, centred on its axis."""
    return SceneMap(sensor_to_world(scene), (0.0, 0.0, design.eye_distance_mm / mm_per_unit), mm_per_unit, 1.0,
                    (0.0, 0.0, 0.0))


def window_candidates(scene, m, design, preset, band, eyes_x, spp=4, max_delta=8, d_max=200.0, seed=1, d_front=0.0):
    """As candidates, for a whole-disc window: from each sampling eye, rays through the grid points of the disc that
    eye can see through (window.sees: on the recordable ring, grating period in the band). Returns the points and
    the index of the eye that found each. Points up to d_max behind the disc and up to d_front in front of it (a
    real image: the ray meets them before the disc) are kept."""
    from . import window
    D = design.eye_distance_mm
    R = preset.outer_mm
    ys = np.arange(-R, R, design.row_mm) + 0.5 * design.row_mm
    xs = np.arange(-R, R, design.spacing_mm) + 0.5 * design.spacing_mm
    ctx, _ = _contexts()
    pts, src = [], []
    for si, xe in enumerate(eyes_x):
        G = np.stack(np.meshgrid(xs, ys, indexing="xy"), axis=-1).reshape(-1, 2)
        G = G[window.sees(design, preset, band, G[:, 0], G[:, 1], xe)]
        G = np.concatenate([G, np.zeros((len(G), 1))], axis=1)
        E_w = m.design_to_world(np.array([[xe, 0.0, D]]))
        found_pts, ray_id = [], []
        per = max(1, LANES // spp)
        for a in range(0, len(G), per):
            g_w = m.design_to_world(G[a:a + per])
            dirs = g_w - E_w
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            dirs = np.repeat(dirs, spp, axis=0)
            o = np.repeat(E_w, len(dirs), axis=0)
            found, opl, *_ = _coherent(scene, _sampler(seed * 7919 + si * 104729 + a, len(dirs)),
                                       mi.Ray3f(_vec(mi.Point3f, o), _vec(mi.Vector3f, dirs)), ctx, 0, max_delta)
            ok = np.array(found).astype(bool)
            found_pts.append(m.world_to_design(o[ok] + np.array(opl, dtype=np.float64)[ok, None] * dirs[ok]))
            ray_id.append(a + np.flatnonzero(ok) // spp)
        P = np.concatenate(found_pts)
        rid = np.concatenate(ray_id)
        d = -P[:, 2]
        keep = (d >= -d_front) & (d <= d_max)
        P, rid, d = P[keep], rid[keep], d[keep]
        key = rid * 1_000_000 + np.round(d / 0.5).astype(np.int64)
        _, inv = np.unique(key, return_inverse=True)
        cnt = np.bincount(inv)
        pts.append(np.stack([np.bincount(inv, weights=P[:, c]) / cnt for c in range(3)], axis=1))
        src.append(np.full(len(pts[-1]), si))
    return np.concatenate(pts), np.concatenate(src)


def trace_window(path, design, preset, band, opt=None, mm_per_unit=1000.0, say=print):
    """A Mitsuba scene seen through the whole disc (realholo.window): (cloud, info). The scene is not fitted: it is
    taken at the scale it is written in (mm_per_unit), its camera at the central eye, the disc as the window in front
    of it. What lies between the eye and the disc (up to opt.max_front_mm from the disc) comes out of the disc: its
    points have d < 0 and are written as converging waves. The cloud is trace_scene's, with
      L        the radiance towards every eye position, 0 where that eye cannot see the point through the disc
               (its line of sight meets the hub, misses the disc or crosses a place whose grating period is outside
               the band): the view profile of the hologram's wave;
      T        the light the point should get in all: the mean over the eyes of L x the efficiency of the places
               its light goes through (the picture fades towards the wedges as the disc does);
      xe_lo, xe_hi   the stretch of the eyebox that sees it (its footprint on the disc)."""
    from . import window
    opt = opt or SceneOptions()
    t0 = time.time()
    scene = mi.load_file(str(path))
    m = window_map(scene, design, mm_per_unit)
    D = design.eye_distance_mm
    K = max(3, int(opt.eye_samples))
    eyes = np.linspace(design.eyebox_rel[0], design.eyebox_rel[1], K)
    order = sampling_order(K, opt.sample_eyes)
    cand, src = window_candidates(scene, m, design, preset, band, eyes[order], opt.candidate_spp, opt.max_delta,
                                  d_max=opt.max_depth_mm, seed=opt.seed, d_front=opt.max_front_mm)
    if len(cand) == 0:
        raise ValueError(f"{path}: nothing is seen through the disc (is the scene {mm_per_unit:g} mm per unit, the "
                         f"window {D:g} mm in front of its camera?)")
    d_c, xcr_c, ycr_c = drawing(cand, D)
    say(f"scene {os.path.basename(str(path))}: {len(cand)} candidates through the window from {len(order)} eyes, depth "
        f"{d_c.min():.1f}..{d_c.max():.1f} mm ({time.time() - t0:.1f} s)")
    t2 = time.time()
    eta = window.support(design, preset, band, cand[:, 0], d_c, ycr_c, eyes)
    open_ = eta > 0
    L, V = evaluate(scene, m, design, cand, eyes, opt.spp, opt.n_amp, opt.max_bounces, opt.max_delta, opt.channel,
                    seed=opt.seed + 1, say=say, support=open_)
    # a candidate that an earlier sampling eye sees through the window is a second copy of a point already there
    dup = np.zeros(len(cand), dtype=bool)
    for r in range(1, len(order)):
        mine = src == r
        earlier = np.array([order[q] for q in range(r)])
        dup[mine] = (V[mine][:, earlier] >= 0.5).any(axis=1)
    lmax = L.max(axis=1)
    lit = lmax > 0
    clip = float(np.percentile(lmax[lit], opt.clip_percentile)) if lit.any() else 1.0
    keep = ~dup & (lmax > 1e-3 * clip)
    Lk = np.minimum(L[keep], clip).astype(np.float32)
    seen = Lk > 0
    first = np.argmax(seen, axis=1)
    last = K - 1 - np.argmax(seen[:, ::-1], axis=1)
    step = eyes[1] - eyes[0]
    cloud = cloud_of(off_plane(cand[keep], design.d_min_mm), D, L=Lk, eyes=eyes.astype(np.float32),
                     T=(Lk * eta[keep]).mean(axis=1).astype(np.float64),
                     xe_lo=np.maximum(eyes[first] - step, eyes[0]), xe_hi=np.minimum(eyes[last] + step, eyes[-1]))
    info = {"scene": os.path.abspath(str(path)), "variant": VARIANT, "mitsuba": mi.__version__, "map": m.to_json(),
            "eyes_mm": eyes.round(3).tolist(), "sampling_eyes_mm": eyes[order].round(3).tolist(),
            "camera_world": m.to_world[:3, 3].round(9).tolist(), "band": band.to_json(),
            "candidates": int(len(cand)), "duplicates": int(dup.sum()),
            "dark": int((~dup & ~(lmax > 1e-3 * clip)).sum()), "points": int(keep.sum()),
            "points_per_sampling_eye": [int((keep & (src == r)).sum()) for r in range(len(order))],
            "seen_share": float(seen.mean()) if keep.any() else 0.0, "clip": clip,
            "options": dataclasses.asdict(opt), "seconds": {"evaluate": round(time.time() - t2, 1),
                                                            "total": round(time.time() - t0, 1)}}
    say(f"window cloud: {info['points']} points ({info['duplicates']} seen already, {info['dark']} dark or hidden "
        f"dropped), each seen through the disc from {100 * info['seen_share']:.0f} % of the {K} eye positions on "
        f"average, depth {cloud['d'].min():.1f}..{cloud['d'].max():.1f} mm; {time.time() - t2:.0f} s")
    return cloud, info
