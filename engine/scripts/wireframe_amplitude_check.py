"""Does Astarita's wireframe primitive survive a binary-amplitude modulator?

Geometry of the paper (Opt. Express 33, 30162): the hologram sits in the viewer's pupil (SLM image after the
x0.25 relay: 2 um pixels, 2 mm aperture), 532 nm, a planar pentagon 35 cm away. Every line is the astigmatic lens
of Eq. (1)-(9): a cylindrical lens across the line (focus at z), a second one along it that maps the aperture onto
the line's length, a tilt for its position, all in coordinates rotated to the line; lines are added with random
pistons (RS, Eq. 10).

Three modulators show the same superposition U:
  phase-only        exp(i arg U)                               (the paper)
  binary amplitude  1 where cos(arg U) >= 0, else 0            (DMD, or the marks of a disc)
  binary phase      +-1, the same pattern without its mean     (for reference)
The object is placed off axis, so its own tilt is the carrier that separates it from the zero order and from the
conjugate image. The field at z is one Fresnel transform.

    python scripts/wireframe_amplitude_check.py --out out/wireframe_amplitude_check.png
"""
import argparse
import math
import os

import numpy as np

LAM = 532e-6          # mm
PITCH = 2e-3          # mm (8 um SLM pixels behind the x0.25 relay)
N = 1024
Z = 350.0             # mm


def line_phase(x, y, p1, p2, aperture):
    """Astigmatic-lens phase of the segment p1 -> p2 (x, y, z in mm), converging-lens sign convention."""
    (x1, y1, z1), (x2, y2, z2) = p1, p2
    xm, ym, zm = 0.5 * (x1 + x2), 0.5 * (y1 + y2), 0.5 * (z1 + z2)
    alpha = math.atan2(y2 - y1, x2 - x1)
    a = math.hypot(x2 - x1, y2 - y1)                       # projected length
    tan_g = (z2 - z1) / a
    xr = x * math.cos(alpha) + y * math.sin(alpha)         # along the line
    yr = -x * math.sin(alpha) + y * math.cos(alpha)        # across it
    xmr = xm * math.cos(alpha) + ym * math.sin(alpha)
    ymr = -xm * math.sin(alpha) + ym * math.cos(alpha)
    ry = zm + xr * (a / aperture) * tan_g                  # Eq. (5): the focal distance follows the line's depth
    rx_inv = (aperture - a) / (aperture * zm)              # Eq. (4): the aperture is mapped onto the length a
    return (-math.pi * yr ** 2 / (LAM * ry) - math.pi * rx_inv * xr ** 2 / LAM
            + 2 * math.pi * (xmr * xr + ymr * yr) / (LAM * zm))


def fresnel(u, x, y):
    """Field at Z of the hologram field u (single Fresnel transform); output pixel LAM Z / (N PITCH)."""
    chirp = np.exp(1j * math.pi * (x ** 2 + y ** 2) / (LAM * Z))
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(u * chirp))) / N


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/wireframe_amplitude_check.png")
    ap.add_argument("--radius", type=float, default=9.0, help="pentagon circumradius, mm")
    ap.add_argument("--offset", type=float, default=22.0, help="pentagon centre off axis, mm (the carrier)")
    a = ap.parse_args()
    rng = np.random.default_rng(123)
    c = (np.arange(N) - N / 2 + 0.5) * PITCH
    x, y = np.meshgrid(c, c)
    pupil = x ** 2 + y ** 2 <= (N * PITCH / 2) ** 2
    ang = np.pi / 2 + 2 * np.pi * np.arange(5) / 5
    vx, vy = a.offset + a.radius * np.cos(ang), a.radius * np.sin(ang)
    lines = [((vx[i], vy[i], Z), (vx[(i + 1) % 5], vy[(i + 1) % 5], Z)) for i in range(5)]
    U = np.zeros((N, N), dtype=complex)
    for p1, p2 in lines:
        U += np.exp(1j * (line_phase(x, y, p1, p2, N * PITCH) + rng.uniform(0, 2 * np.pi)))
    phase = np.angle(U)
    binary = np.cos(phase) >= 0
    holos = {"phase-only": np.exp(1j * phase) * pupil,
             "binary amplitude 0/1": binary * pupil,
             "binary phase +-1": (2.0 * binary - 1.0) * pupil}
    dX = LAM * Z / (N * PITCH)
    X = (np.arange(N) - N / 2) * dX
    XX, YY = np.meshgrid(X, X)
    # the ideal drawing: distance of every output pixel to the nearest segment
    dist = np.full((N, N), np.inf)
    for (x1, y1, _), (x2, y2, _) in lines:
        t = np.clip(((XX - x1) * (x2 - x1) + (YY - y1) * (y2 - y1)) / ((x2 - x1) ** 2 + (y2 - y1) ** 2), 0, 1)
        dist = np.minimum(dist, np.hypot(XX - x1 - t * (x2 - x1), YY - y1 - t * (y2 - y1)))
    on = dist <= 2 * dX
    near = (dist > 6 * dX) & (np.hypot(XX - a.offset, YY) <= a.radius + 3)
    incident = pupil.sum()
    rows, imgs = [], {}
    for name, h in holos.items():
        I = np.abs(fresnel(h, x, y)) ** 2
        imgs[name] = I
        prof = []
        for (x1, y1, _), (x2, y2, _) in lines:          # intensity along every line (5 % .. 95 % of its length)
            for t in np.linspace(0.05, 0.95, 60):
                i = int(round((y1 + t * (y2 - y1)) / dX + N / 2))
                j = int(round((x1 + t * (x2 - x1)) / dX + N / 2))
                prof.append(I[i - 1:i + 2, j - 1:j + 2].sum())
        prof = np.array(prof)
        rows.append((name, I[on].sum() / incident, I[on].mean() / I[near].mean(), prof.std() / prof.mean()))
    print(f"aperture {N * PITCH:.2f} mm, output pixel {dX * 1e3:.0f} um, field {N * dX:.0f} mm")
    print(f"{'modulator':24s} {'light on the lines':>19s} {'lines / background':>19s} {'CV along lines':>15s}")
    for name, eff, contrast, cv in rows:
        print(f"{name:24s} {eff:19.3f} {contrast:19.0f} {cv:15.2f}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 5.4))
        ext = [X[0], X[-1], X[-1], X[0]]
        for k, (name, I) in enumerate(imgs.items()):
            ax[k].imshow(np.clip(I / np.percentile(I[on], 60), 0, 1) ** 0.5, cmap="gray", extent=ext)
            ax[k].set_title(f"{name}: {rows[k][1] * 100:.1f} % on the lines")
            ax[k].set_xlim(-40, 40)
            ax[k].set_ylim(30, -30)
            ax[k].set_xlabel("mm at z = 350 mm")
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        fig.tight_layout()
        fig.savefig(a.out, dpi=110)
        print("figure:", a.out)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
