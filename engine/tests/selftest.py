"""Numerical self-tests of realholo (and of the parts of Disc Diffraction Studio it relies on).

    python tests/selftest.py

1. Viterbi on the card == the plain numpy search (dvdgrating.holo.cprime.check_reference).
2. The batched ECC chain on the card == dvdgrating.dvd_chain.build_recording_frames, byte for byte, and for the
   rewritable media (another first byte of the sector ID: realholo.media) == the same chain in numpy.
3. The field kernel (H, P) == a double-precision numpy evaluation at random bits.
4. The back-projection kernel (V, K2) == numpy.
5. What the burner writes, for a point-cloud and for a wire hologram, on a DVD-R, a DVD-RW and a DVD+RW: the ECC
   blocks with most hologram frames get their payload as in the image, PO steering included, then go through the
   exact chain and the exact EFMPlus modulator with DSV control (dvdgrating.efmplus). In every frame the image
   decides (data frames after the sector header and before PI / EDC, PO frames, hologram or dark; not the rows
   given up to steer the parity) the bytes must be the planned ones and the channel bits the planned ones up to the
   frame's sign: the recorder has no choice there, whatever it writes in the sector header.
6. PO steering: the PO rows the recorder computes from the steered image are the searched / dark bytes.
7. realholo.wire.wire_interval (closed form) == the points of a wire a frame can show, found by sampling.
"""
import os
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cupy as cp                                                   # noqa: E402

from dvdgrating import dvd_chain as dc                              # noqa: E402
from dvdgrating.efmplus import encode_recording_frames              # noqa: E402
from dvdgrating.geometry import resolve_preset                      # noqa: E402
from dvdgrating.holo import cprime                                  # noqa: E402
from dvdgrating.holo.channel import CATEGORY_OF, PAYLOAD_OF, FastEfm  # noqa: E402
from realholo import chain, kernels                                 # noqa: E402
from realholo.config import Design                                  # noqa: E402
from realholo.engine import DARK_PLAN, Engine, dark_sector_q       # noqa: E402
from realholo.media import MEDIA                                    # noqa: E402
from realholo.simulate import iso_levels, render                     # noqa: E402
from realholo.target import cube_lineset, lineset_to_wires, sample_lineset, wires_cloud  # noqa: E402
from realholo.wire import WireEngine, wire_interval                 # noqa: E402

RESULTS = []
CONTROLLED = {k: chain.controlled_bytes(k) for k in range(26)}


def check(name, ok, detail=""):
    RESULTS.append(ok)
    print(f"[{'ok' if ok else 'FAIL'}] {name} {detail}")


def t_viterbi():
    rows = cprime.check_reference(n=4, seed=5)
    check("viterbi gpu == numpy", all(r["same_bytes"] for r in rows))


def t_chain():
    rng = np.random.default_rng(1)
    pay = rng.integers(0, 256, (3, 16, 2048), dtype=np.uint8)
    psn0 = np.array([0x30000, 0x30000 + 16 * 777, 0x30000 + 16 * 54321])
    same = True
    for m in MEDIA.values():
        got = cp.asnumpy(chain.recording_frames(pay, psn0, m.sector_information))
        for b in range(3):
            ref = chain.exact_recording_frames(pay[b], int(psn0[b]), m.sector_information)
            if m.sector_information == 0:
                same &= np.array_equal(ref, dc.build_recording_frames(pay[b], int(psn0[b])))
            ref = ref.reshape(16 * 13 * 2, 91)
            same &= np.array_equal(ref, got[b]) and bool((got[b, ::26, 0] == m.sector_information).all())
    check("ecc chain gpu == dvd_chain", same, f"({', '.join(m.label for m in MEDIA.values())})")


def t_channel():
    rng = np.random.default_rng(39)
    cpu, gpu = FastEfm(), FastEfm(cp)
    data = rng.integers(0, 256, (417, 182), dtype=np.uint8)[:, ::2]
    category = CATEGORY_OF[np.arange(len(data)) % 26]
    land = rng.random(len(data)) < 0.5
    for n in (0, 1, len(data)):
        expected = cpu.encode(data[:n], category[:n], land[:n])
        actual = gpu.encode(data[:n], category[:n], land[:n])
        check(f"EFMPlus GPU == numpy ({n} frames)", np.array_equal(expected, actual.get()))

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "sample.iso")
        rng.integers(0, 256, (48, 2048), dtype=np.uint8).tofile(path)
        reader = chain.IsoReader(path)
        frames = np.array([0, 12, 415, 416, 543, 832, 833])
        keep = np.array([1, 2, 5, 6])
        source = iso_levels(SimpleNamespace(f=frames), reader)
        all_levels = source(0, len(frames))
        subset = source.selected(0, len(frames), keep)
        check("selecting ISO frames preserves their original signs", np.array_equal(all_levels.get()[keep], subset.get()))


def t_shared_views(eng):
    calls, progress = [], []

    def levels(a, b):
        calls.append((a, b))
        return cp.ones((b - a, 1488), dtype=cp.int8)

    eyes, wavelengths = [-10, 10], [520, 560]
    xr, yr = (-2., 2.), (eng.design.center_mm[1] - 2., eng.design.center_mm[1] + 2.)
    opts = dict(nx=32, n_pupil=32, window=(xr, yr), chunk=500, say=lambda *_: None)
    # Use only a few chunks of a real patch, not its entire spiral.
    small = SimpleNamespace(design=eng.design, cloud=eng.cloud, r=eng.r[:1200], th=eng.th[:1200], t_mm=eng.t_mm)
    images, _ = render(small, levels, eyes, wavelengths=wavelengths, chunk_progress=progress.append, **opts)
    check("one level query per chunk across eyes and wavelengths",
          calls == [(0, 500), (500, 1000), (1000, 1200)] and np.allclose(progress, [500 / 1200, 1000 / 1200]))
    for ex in eyes:
        ref = sum(render(small, levels, [ex], wavelengths=[wl], **opts)[0][ex, None] for wl in wavelengths) / 2
        check(f"batched pupil fields == separate views (eye {ex})",
              ref.max() > 0 and np.max(np.abs(images[ex, None] - ref)) < 1e-5 * ref.max())


def t_smoothing():
    x = np.random.default_rng(42).random(4103, dtype=np.float32)
    for width in (7, 188, 257):
        padded = np.pad(x, (width // 2, (width - 1) // 2), mode="edge")
        expected = np.convolve(padded, np.ones(width), mode="valid") / width
        actual = kernels.box_mean(cp.asarray(x), width)
        check(f"running mean across a partial tile (width {width})", np.array_equal(actual.get(), expected.astype(np.float32)))


def small_engine():
    d = Design()
    pts, lines = cube_lineset(1.5, (0, 0, -2.5), 30, 20)
    cloud = sample_lineset(pts, lines, d.eye_distance_mm, d.spacing_mm, d.d_min_mm)
    eng = Engine(d, resolve_preset("auto"), cloud, say=lambda *_: None)
    return eng


def bit_xy(eng, i, s):
    cx, cy = eng.design.center_mm
    x, y, X, Y = kernels.bit_positions_ref(eng.r[i], eng.th[i], s, eng.t_mm, (cx, cy))
    return x, y, X, Y


def t_field(eng):
    rng = np.random.default_rng(2)
    d = eng.design
    w = rng.uniform(0.5, 1.5, eng.n_points).astype(np.float32)
    phi = rng.uniform(-np.pi, np.pi, eng.n_pairs).astype(np.float32)
    with_pairs = np.flatnonzero(np.diff(eng.pstart_h) > 0)
    fr = rng.choice(with_pairs, 6, replace=False)
    worst = 0.0
    for i in fr:
        g, H, P = eng._field(int(i), int(i) + 1, cp.asarray(phi), cp.asarray(w))
        H, P = cp.asnumpy(H), cp.asnumpy(P)
        lamp = np.asarray(d.lamp())
        c = eng.cloud
        ex_lo, ex_hi = d.eyebox_rel
        for s in rng.integers(0, 1488, 40):
            x, y, X, Y = bit_xy(eng, i, s)
            rl = np.sqrt((X - lamp[0]) ** 2 + (Y - lamp[1]) ** 2 + lamp[2] ** 2)
            acc, pw = 0j, 0.0
            for p in range(eng.pstart_h[i], eng.pstart_h[i + 1]):
                j = eng.pj_h[p]
                if abs(c["ycr"][j] - y) > 0.5 * d.row_mm:
                    continue
                dX = x - c["x"][j]
                xe = x + dX * d.eye_distance_mm / c["d"][j]
                if not (ex_lo <= xe <= ex_hi):
                    continue
                rho = np.sqrt(dX ** 2 + (y - c["y"][j]) ** 2 + c["d"][j] ** 2)
                A = w[j] * np.sqrt(d.rho_ref_mm / rho)
                acc += A * np.exp(1j * (np.sign(c["d"][j]) * d.k0 * rho + phi[p] - d.k0 * rl))
                pw += A * A
            scale = max(np.sqrt(pw), 1e-6)
            worst = max(worst, abs(acc.real - H[s]) / scale, abs(pw - P[s]) / max(pw, 1e-6))
    check("field kernel == numpy", worst < 0.03, f"(worst relative error {worst:.4f})")


def t_back(eng):
    rng = np.random.default_rng(3)
    d = eng.design
    counts = np.diff(eng.pstart_h)
    i = int(np.argmax(counts))
    lev = cp.asarray(np.where(rng.random((1, 1488)) < 0.5, -1, 1).astype(np.int8))
    g = kernels.frame_geometry(eng.r[i:i + 1], eng.th[i:i + 1], d.center_mm, eng.lamp, d.k0)
    M = eng.n_pairs
    Vre, Vim, K2 = (cp.zeros(M, dtype=cp.float32) for _ in range(3))
    p0, p1 = int(eng.pstart_h[i]), int(eng.pstart_h[i + 1])
    ex_lo, ex_hi = d.eyebox_rel
    kernels.back(g, lev, i, eng.g_pf, p0, p1 - p0, eng.g_pj, eng.g_pt, 0.5 * d.row_mm, ex_lo, ex_hi,
                 d.eye_distance_mm, d.k0, d.rho_ref_mm, eng.t_mm, Vre, Vim, K2)
    V = cp.asnumpy(Vre + 1j * Vim)
    b = cp.asnumpy(lev)[0].astype(np.float64)
    lamp = np.asarray(d.lamp())
    c = eng.cloud
    worst = 0.0
    for p in range(p0, p1):
        j = eng.pj_h[p]
        acc, k2 = 0j, 0.0
        for s in range(1488):
            x, y, X, Y = bit_xy(eng, i, s)
            if abs(c["ycr"][j] - y) > 0.5 * d.row_mm:
                continue
            dX = x - c["x"][j]
            xe = x + dX * d.eye_distance_mm / c["d"][j]
            if not (ex_lo <= xe <= ex_hi):
                continue
            rho = np.sqrt(dX ** 2 + (y - c["y"][j]) ** 2 + c["d"][j] ** 2)
            rl = np.sqrt((X - lamp[0]) ** 2 + (Y - lamp[1]) ** 2 + lamp[2] ** 2)
            acc += b[s] * np.sqrt(d.rho_ref_mm / rho) * np.exp(-1j * (np.sign(c["d"][j]) * d.k0 * rho - d.k0 * rl))
            k2 += d.rho_ref_mm / rho
        if k2 > 0:
            worst = max(worst, abs(acc - V[p]) / np.sqrt(k2 * 1488))
    check("back-projection kernel == numpy", worst < 0.01, f"(worst error / sqrt(K2 N) {worst:.5f}, {p1 - p0} pairs)")


def small_wire_engine():
    d = Design()
    pts, lines = cube_lineset(3.0, (0, 0, -8.0), 30, 20)
    wires = lineset_to_wires(pts, lines, 0.15)
    cloud = wires_cloud(wires, d.eye_distance_mm, 0.05)
    return WireEngine(d, resolve_preset("auto"), wires, cloud, say=lambda *_: None)


def t_recorder(eng, data, name, n_blocks=3):
    from realholo.iso import po_frames, po_plan, steer_blocks
    lit = np.flatnonzero((data != DARK_PLAN[eng.kind]).any(axis=1))
    ub, cnt = np.unique(eng.f[lit] // 416, return_counts=True)
    blocks = np.sort(ub[np.argsort(-cnt)[:n_blocks]])
    plan = po_plan(eng, int((eng.f.max() // 416 + 40) * 16))
    po_f, po_b = po_frames(eng, data)
    q = np.tile(dark_sector_q(), (blocks.size, 16, 1))
    index = {}
    for bi, blk in enumerate(blocks):
        for i in np.flatnonzero(eng.f // 416 == blk):
            s, k = divmod(int(eng.f[i] - blk * 416), 26)
            ok = PAYLOAD_OF[k] >= 0
            q[bi, s, PAYLOAD_OF[k][ok]] = data[i][ok]
            index[(bi, s * 26 + k)] = i
    before = q.copy()
    steer_blocks(q, blocks, plan, po_f, po_b)
    efm = FastEfm(np)
    for m in MEDIA.values():
        n = dict(lit=0, dark=0, po_lit=0, po_dark=0, given_up=0, bad_bytes=0, bad_bits=0)
        for bi, blk in enumerate(blocks):
            psn0 = int(blk) * 16 + eng.preset.psn_offset
            pay = q[bi] ^ np.stack([dc.scrambler_mask(psn0 + s) for s in range(16)])
            rec = chain.exact_recording_frames(pay, psn0, m.sector_information)
            levels, _ = encode_recording_frames(rec)
            x = levels.astype(np.int8).reshape(416, 1488) * 2 - 1
            fb = rec.reshape(416, 91)
            s_chg, p_chg = np.nonzero(q[bi] != before[bi])          # the half rows given up to steer the parity
            given_up = set((s_chg * 26 + 2 * ((p_chg + 12) // 172) + ((p_chg + 12) % 172 >= 91)).tolist())
            for k_local in range(416):
                kind = k_local % 26
                i = index.get((bi, k_local))
                if k_local in given_up:
                    n["given_up"] += 1
                    n["bad_bytes"] += i is not None                  # never a frame of the patch
                    continue
                want = data[i] if i is not None else DARK_PLAN[kind]
                is_lit = bool((want != DARK_PLAN[kind]).any())
                n[("po_" if kind >= 24 else "") + ("lit" if is_lit else "dark")] += 1
                b0, b1 = CONTROLLED[kind]
                n["bad_bytes"] += not np.array_equal(fb[k_local, b0:b1], want[b0:b1])
                mine = efm.encode(want[None, :], CATEGORY_OF[[kind]], np.ones(1, bool))[0]
                a, b = x[k_local, 32 + 16 * b0:32 + 16 * b1], mine[32 + 16 * b0:32 + 16 * b1]
                n["bad_bits"] += not (np.array_equal(a, b) or np.array_equal(a, -b))
        check(f"burner writes the planned frames exactly, {name}, {m.label} (PO steered, exact DSV modulator)",
              n["lit"] > 0 and n["po_lit"] > 0 and n["bad_bytes"] == 0 and n["bad_bits"] == 0,
              f"({n['lit']} hologram + {n['dark']} dark data frames, {n['po_lit']} hologram + {n['po_dark']} dark PO "
              f"frames, {n['given_up']} given up, in {len(blocks)} ECC blocks: {n['bad_bytes']} with other bytes, "
              f"{n['bad_bits']} with other channel bits)")


def t_wire_interval(n_wires=60, n_frames=400, n_t=20001):
    rng = np.random.default_rng(7)
    D, h, ex_lo, ex_hi = 400.0, 0.15, -50.0, 50.0
    t = np.linspace(0.0, 1.0, n_t)
    worst, n_full, n_empty, wrong = 0.0, 0, 0, 0
    for w in range(n_wires):
        p0 = np.array([rng.uniform(-12, 12), rng.uniform(-12, 12), rng.uniform(1, 40)])
        p1 = np.array([rng.uniform(-12, 12), rng.uniform(-12, 12), rng.uniform(1, 40)])
        if w % 6 == 0:
            p1[1], p1[2] = p0[1], p0[2]                         # along the track, constant depth
        elif w % 6 == 1:
            p1[0], p1[2] = p0[0], p0[2]                         # across the tracks, constant depth
        elif w % 6 == 2:
            p1[0], p1[1] = p0[0], p0[1]                         # straight into the depth
        q = p0[None, :] + t[:, None] * (p1 - p0)[None, :]
        ycr = D * q[:, 1] / (D + q[:, 2])
        k = rng.integers(0, n_t, n_frames)
        X = q[k, 0] + (rng.uniform(ex_lo, ex_hi, n_frames) - q[k, 0]) * q[k, 2] / (D + q[k, 2]) * rng.uniform(0.5, 1.3, n_frames)
        Y = ycr[k] + rng.uniform(-0.7, 0.7, n_frames) * h
        t1, t2 = wire_interval(p0, p1, h, X, Y, D, ex_lo, ex_hi)
        for j in range(n_frames):
            xe = X[j] + (X[j] - q[:, 0]) * D / q[:, 2]
            ok = (np.abs(ycr - Y[j]) <= 0.5 * h) & (xe >= ex_lo) & (xe <= ex_hi)
            idx = np.flatnonzero(ok)
            if idx.size == 0:
                n_empty += 1
                wrong += (t2[j] - t1[j]) > 2.0 / n_t
                continue
            n_full += 1
            wrong += idx[-1] - idx[0] + 1 != idx.size           # the points a frame can show are one stretch
            worst = max(worst, abs(t[idx[0]] - t1[j]), abs(t[idx[-1]] - t2[j]))
    check("wire_interval == sampling", wrong == 0 and worst <= 1.5 / (n_t - 1) and n_full > 1000 and n_empty > 1000,
          f"({n_full} frames that show the wire, {n_empty} that do not; worst end error {worst:.2e} of the wire)")


def t_po_steering(eng, data):
    from realholo.iso import po_frames, po_plan, steer_blocks
    blocks = np.unique(eng.f // 416)[:40]
    total = int((blocks.max() + 40) * 16)
    plan = po_plan(eng, total)
    po_f, po_b = po_frames(eng, data)
    bgq = dark_sector_q()
    q = np.tile(bgq, (blocks.size, 16, 1))
    for bi, blk in enumerate(blocks):
        for i in np.flatnonzero(eng.f // 416 == blk):
            s, k = divmod(int(eng.f[i] - blk * 416), 26)
            ok = PAYLOAD_OF[k] >= 0
            q[bi, s, PAYLOAD_OF[k][ok]] = data[i][ok]
    before = q.copy()
    T = steer_blocks(q, blocks, plan, po_f, po_b)
    psn0 = blocks * 16 + eng.preset.psn_offset
    masks = np.stack([np.stack([dc.scrambler_mask(int(p) + s) for s in range(16)]) for p in psn0])
    po_ok = True
    for m in MEDIA.values():
        rec = cp.asnumpy(chain.recording_frames(q ^ masks, psn0, m.sector_information))    # (B, 416, 91)
        po_ok &= all(np.array_equal(rec[:, j * 26 + 24, 12:91], T[:, j, 12:91]) and
                     np.array_equal(rec[:, j * 26 + 25, 0:77], T[:, j, 91:168]) for j in range(16))
    mine = np.isin(np.arange(16 * 26)[None, :] + blocks[:, None] * 416, eng.f)      # (B, 416) the patch's frames
    untouched = True
    for bi in range(blocks.size):
        for s in range(16):
            for k in range(24):
                if mine[bi, s * 26 + k]:
                    ok = PAYLOAD_OF[k] >= 0
                    untouched &= np.array_equal(q[bi, s, PAYLOAD_OF[k][ok]], before[bi, s, PAYLOAD_OF[k][ok]])
    n_lit = int(sum((po_b[i] != DARK_PLAN[24 + (po_f[i] % 26 == 25)]).any() for i in range(po_f.size)
                    if po_f[i] // 416 in set(blocks.tolist())))
    check("PO steering: the recorder's PO rows == searched / dark bytes, patch frames untouched", po_ok and untouched,
          f"({blocks.size} blocks, {n_lit} PO frames with hologram bytes; {', '.join(m.label for m in MEDIA.values())})")


def main():
    t0 = time.time()
    t_viterbi()
    t_chain()
    t_channel()
    t_smoothing()
    eng = small_engine()
    t_shared_views(eng)
    t_field(eng)
    t_back(eng)
    data, _ = eng.run(iterations=1)
    t_recorder(eng, data, "point cloud")
    t_po_steering(eng, data)
    weng = small_wire_engine()
    wdata, _ = weng.run(iterations=1)
    t_recorder(weng, wdata, "wires")
    t_wire_interval()
    print(f"{sum(RESULTS)}/{len(RESULTS)} passed in {time.time() - t0:.0f} s")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
