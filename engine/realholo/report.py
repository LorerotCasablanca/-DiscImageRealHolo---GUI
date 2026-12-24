"""Viewing key (Markdown, English) and set-up drawing of a disc hologram."""
import math
import os

from .media import DEFAULT, MEDIA, medium_of

V_LAMBDA = {620: 0.381, 625: 0.321, 630: 0.265, 635: 0.217, 640: 0.175, 650: 0.107, 660: 0.061, 670: 0.032}
FAN_RAD = 1.7                      # vertical spread of the light a track scatters (about +-50 degrees)
EFFICIENCY = 0.01                  # assumed share of the light on a DVD-R hologram that goes into the image (unmeasured)
SPOT_M = 0.045                     # diameter of the laser spot on the disc in the examples
SOURCES = (("1 mW laser on a 4.5 cm spot", 1e-3 / (math.pi * (0.5 * SPOT_M) ** 2)),
           ("5 mW laser on the same spot", 5e-3 / (math.pi * (0.5 * SPOT_M) ** 2)),
           ("Bare 3 W red LED (about 1 W optical) at 50 cm", 1.0 / math.pi / 0.5 ** 2))   # W/m2 on the disc
LAYOUT_WIDTH_MM = 130.0


def it(v, n=1):
    """A number with n decimals."""
    return f"{v:.{n}f}"


def pct(share):
    """A share as a percentage with one significant digit: 1, 0.4, 0.07."""
    return f"{share * 100:.1g}"


def with_article(number):
    """The number as it is: the English key puts no article before a percentage (the Italian one did)."""
    return number


def luminance_per_irradiance(design, efficiency=EFFICIENCY):
    """cd/m2 of a fully written area of the hologram per W/m2 falling on the disc: the share `efficiency` of the
    light goes into the eyebox (eyebox / distance wide) times the vertical fan."""
    v = V_LAMBDA.get(int(round(design.wavelength_nm / 5.0) * 5), 0.107)
    solid = design.eyebox_mm / design.eye_distance_mm * FAN_RAD
    return 683.0 * v * efficiency / solid


def clock_text(angle_deg):
    """'12 o'clock', '3 o'clock', '1:30' for a patch angle_deg clockwise from 12 o'clock."""
    from .config import clock
    c = clock(angle_deg)
    return f"{c[:-3]} o'clock" if c.endswith(":00") else c


def draw_layout(eng, path, size=900):
    """Left: the disc seen from its data side with the hologram where it is written (at 12 o'clock unless the design
    puts it elsewhere). Right: seen from above, with the hologram turned to 12 o'clock, the disc edge-on with the
    lamp and the eyes (angles true, distances to scale with each other)."""
    from PIL import Image, ImageDraw
    d = eng.design
    W, H = 2 * size, size
    im = Image.new("RGB", (W, H), (18, 18, 22))
    dr = ImageDraw.Draw(im)
    c0, s = (size // 2, size // 2), size / LAYOUT_WIDTH_MM

    def P(x, y):
        return (c0[0] + x * s, c0[1] - y * s)

    for r, col in ((60, (90, 90, 110)), (eng.preset.outer_mm, (60, 60, 80)), (eng.preset.inner_mm, (60, 60, 80)),
                   (7.5, (90, 90, 110))):
        dr.ellipse([P(-r, r), P(r, -r)], outline=col, width=2)
    cx, cy = d.center_mm
    c = eng.cloud
    step = max(1, c["xcr"].size // 6000)
    X, Y = d.to_disc(cx + c["xcr"][::step], cy + c["ycr"][::step])
    for x, y in zip(X, Y):
        dr.point(P(x, y), fill=(255, 110, 110))
    dr.line([P(-56, 12), P(-41, 12)], fill=(200, 200, 200), width=2)
    dr.polygon([P(-41, 13.2), P(-37, 12), P(-41, 10.8)], fill=(200, 200, 200))
    dr.text(P(-58, 17), "at 12 o'clock the track runs to the right", fill=(200, 200, 200))
    dr.text((10, 10), "Disc seen from the data side (recorded side towards you)", fill=(230, 230, 230))
    w, h = c["xcr"].max() - c["xcr"].min(), c["ycr"].max() - c["ycr"].min()
    where = clock_text(d.angle_deg)
    dr.text((10, 30), f"hologram (red): {w:.0f} x {h:.0f} mm at {where}, from {cy + c['ycr'].min():.0f} to "
                      f"{cy + c['ycr'].max():.0f} mm from the centre", fill=(255, 120, 120))
    if d.angle_deg % 360.0:
        dr.text((10, 50), "to view it, turn the disc until the hologram is at 12 o'clock", fill=(255, 120, 120))
    # top view
    ox, oy = size + size // 2, int(size * 0.86)
    k = size * 0.70 / max(d.lamp_distance_mm, d.eye_distance_mm)
    dr.line([(ox - 60 * k, oy), (ox + 60 * k, oy)], fill=(160, 160, 190), width=5)
    dr.text((ox - 60, oy + 12), "disc (from above)", fill=(160, 160, 190))
    ez = d.eye_distance_mm
    lx, _, lz = d.lamp()
    lx -= cx
    half = 0.5 * d.eyebox_mm
    for e in (-32.5, 32.5):
        dr.line([(ox, oy), (ox + e * k, oy - ez * k)], fill=(120, 200, 255), width=1)
        dr.ellipse([(ox + e * k - 6, oy - ez * k - 6), (ox + e * k + 6, oy - ez * k + 6)], fill=(120, 200, 255))
    dr.line([(ox - half * k, oy - ez * k + 12), (ox + half * k, oy - ez * k + 12)], fill=(120, 200, 255), width=3)
    dr.text((ox - half * k - 250, oy - ez * k - 8), f"eyes at {ez:.0f} mm; viewing zone {d.eyebox_mm:.0f} mm",
            fill=(120, 200, 255))
    dr.line([(ox, oy), (ox + lx * k, oy - lz * k)], fill=(255, 210, 90), width=2)
    dr.ellipse([(ox + lx * k - 9, oy - lz * k - 9), (ox + lx * k + 9, oy - lz * k + 9)], fill=(255, 210, 90))
    dr.text((ox + lx * k - 250, oy - lz * k - 30),
            f"source {d.wavelength_nm:.0f} nm: {d.lamp_angle_deg:.1f} degrees to the right, at {d.lamp_distance_mm:.0f} mm",
            fill=(255, 210, 90))
    dr.line([(ox, oy), (ox - lx * k * 0.45, oy - lz * k * 0.45)], fill=(110, 110, 110), width=1)
    dr.text((ox - lx * k * 0.45 - 190, oy - lz * k * 0.45 - 16), "specular reflection", fill=(130, 130, 130))
    dr.text((size + 10, 10), "Top view", fill=(230, 230, 230))
    im.save(path)


def draw_disc(path, preset, patches, size=900):
    """The disc seen from its data side with several holograms where they are written: patches [(design, cloud,
    label)]."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (size, size), (18, 18, 22))
    dr = ImageDraw.Draw(im)
    c0, s = size / 2, size / LAYOUT_WIDTH_MM

    def P(x, y):
        return (c0 + x * s, c0 - y * s)

    for r, col in ((60, (90, 90, 110)), (preset.outer_mm, (60, 60, 80)), (preset.inner_mm, (60, 60, 80)),
                   (7.5, (90, 90, 110))):
        dr.ellipse([P(-r, r), P(r, -r)], outline=col, width=2)
    colours = ((255, 110, 110), (110, 200, 255), (140, 230, 120), (255, 200, 90), (220, 140, 255), (90, 230, 220),
               (255, 150, 200), (200, 200, 200))
    for k, (d, c, label) in enumerate(patches):
        col = colours[k % len(colours)]
        cx, cy = d.center_mm
        step = max(1, c["xcr"].size // 4000)
        X, Y = d.to_disc(cx + c["xcr"][::step], cy + c["ycr"][::step])
        for x, y in zip(X, Y):
            dr.point(P(x, y), fill=col)
        lx, ly = d.to_disc(cx, cy + float(c["ycr"].max()) + 4.0)
        dr.text(P(lx - 4, ly + 2), f"{k + 1} {label} ({clock_text(d.angle_deg)})", fill=col)
    dr.text((10, 10), "Disc seen from the data side (recorded side towards you)", fill=(230, 230, 230))
    dr.text((10, 30), f"{len(patches)} holograms: to view one, turn the disc until it is at 12 o'clock",
            fill=(230, 230, 230))
    im.save(path)


def arcs_text(arcs):
    """The viewing key's lines about the dark filler's arcs (fit.filler_lines)."""
    if not arcs:
        return ""
    side = {"left": "left", "right": "right"}
    out = ["- On the disc, outside the hologram, you see **bright red arcs**: this is the light of the dark filler, which",
           "  all leaves at two angles just outside those of the hologram. Inside the viewing zone they do not touch the lines:"]
    for name, label in (("weak", "the weaker one"), ("strong", "the stronger one")):
        a = arcs[name]
        g = a["gap_mm"]
        if all(v is None for v in g):
            where = "does not fall on the disc from any point of the viewing zone"
        else:
            parts = [f"{it(v)} mm with the eye {w}" for v, w in zip(g, ("at the left edge", "at the centre", "at the right edge"))
                     if v is not None]
            at = a.get("nearest_at_mm")
            pos = f" at the {'bottom' if at[1] < 0 else 'top'} {'right' if at[0] > 0 else 'left'}" if at else ""
            where = f"passes{pos}, " + ", ".join(parts) + " away from the nearest line"
        b = a["on_drawing_beyond_eyebox"]
        if b:
            where += f"; it reaches the drawing {b['mm']:.0f} mm beyond the {side[b['side']]} edge of the zone"
        out.append(f"  - {label} {where};")
    out.append("  - when an arc enters the drawing you have left the viewing zone on that side.")
    return "\n".join(out) + "\n"


def depth_text(near, far):
    """The viewing key's sentence on where a patch target is (depths in mm, < 0: in front of the disc) and how to tell
    it against the disc's own surface."""
    if near >= 0:
        return (f"Everything stands **behind** the disc, as\nbehind a window: the nearest point at {near:.0f} mm, the "
                f"farthest at {far:.0f} mm.",
                "against the disc's own surface (its edge, the hub, a speck of dust) the drawing follows your head: it "
                "is behind the disc")
    if far <= 0:
        return (f"Everything stands **in front of** the disc, between you and it (a relief): from {it(-far)} to\n"
                f"{it(-near)} mm towards you.",
                "against the disc's own surface (its edge, the hub, a speck of dust) the drawing moves the opposite "
                "way to your head: it is in front of the disc")
    return (f"The target **straddles** the disc: from {it(-near)} mm in front of it (towards you) to {it(far)} mm\n"
            f"behind it.",
            "against the disc's own surface what is in front of the disc moves the opposite way to your head and what "
            "is behind it follows your head")


def write_key(eng, meta, path, iso_path):
    d = eng.design
    medium = medium_of(meta)
    eff = EFFICIENCY * medium.light
    iso_name, iso_full = os.path.basename(iso_path), os.path.abspath(iso_path)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        iso_rel = os.path.relpath(iso_full, root)
    except ValueError:                                              # another drive
        iso_rel = iso_full
    if iso_rel.startswith(".."):
        iso_rel = iso_full
    if iso_rel == os.path.join("out", "cubes", "cubes_hologram.iso"):
        launch = ("Double-click **`BURN.cmd`** in the project folder (for another speed, from a prompt:\n"
                  "   `BURN.cmd 8`).")
    else:
        launch = ("From PowerShell, in the project folder:\n"
                  f"   `powershell -ExecutionPolicy Bypass -File scripts\\burn_wizard.ps1 -Iso \"{iso_rel}\"` (for another\n"
                  "   speed add `-SpeedX 8`).")
    lx, _, lz = d.lamp()
    cx, cy = d.center_mm
    c = eng.cloud
    hist = meta.get("gs_history") or [{}]
    g0, g1 = hist[0], hist[-1]
    near, far = meta.get("cube_depth_mm") or (float(c["d"].min()), float(c["d"].max()))
    wire = meta.get("method") == "wire"
    cubes = meta.get("target_kind", "cubes") == "cubes"
    w, h = c["xcr"].max() - c["xcr"].min(), c["ycr"].max() - c["ycr"].min()
    if wire:
        how = (f"Wire primitive (Astarita's wireframe adapted to the disc): each sync frame carries the zone plate of one\n"
               f"point of the wire. {len(hist) - 1} WGS iterations: CV of the light per stretch of wire "
               f"{it(g0.get('cv_stretches', float('nan')), 3)} (RS) → {it(g1.get('cv_stretches', float('nan')), 3)};\n"
               f"{g1.get('lit_frames', 0)} sync frames written out of {eng.F} ({it(100.0 * g1.get('lit_frames', 0) / eng.F, 0)} %).")
    elif meta.get("optimizer") == "sgd":
        how = (f"Point cloud optimised with the binary SGD of the DMD frames (Binary Path Tracing), with the EFMPlus\n"
               f"Viterbi search in place of the threshold: point amplitudes, then the bits in groups of sync frames with\n"
               f"sequential compensation along the spiral. Error on the light of the points (after the best scale) "
               f"{it(g0.get('fit_error', float('nan')), 4)}\n"
               f"(Viterbi of the fringes) → {it(g1.get('fit_error', float('nan')), 4)}; CV light/target "
               f"{it(g0.get('cv_points', float('nan')), 3)} → {it(g1.get('cv_points', float('nan')), 3)}.")
    else:
        how = (f"Point cloud with random superposition and {len(hist) - 1} WGS iterations: CV of the power of the "
               f"points {it(g0.get('cv_points', float('nan')), 3)} (RS) → {it(g1.get('cv_points', float('nan')), 3)}.")
    if not cubes:
        how += ("\nThe scene was fitted to the disc automatically (the largest that fits in the ring and in the band) and\n"
                "the light from every point towards every eye position comes from path tracing (shadows, occlusions, mirrors)."
                if meta.get("target_kind") == "scene" else "\nThe drawing is the largest that fits in the ring.")
    move = ("the inner cube slides relative to the outer one and the square stays still on the\n  disc" if cubes
            else "the near parts slide relative to the far ones and the hidden ones appear from\n  behind the edges")
    subject = "the cubes" if cubes else "the image"
    mk = meta.get("marker")
    marker_txt = ""
    if mk:
        side = "right" if mk["x_mm"] > 0 else "left"
        marker_txt = (f"\nAt the bottom {side} of the drawing there is a **solid square of {it(mk['side_mm'])} mm**, almost in the plane "
                      f"of the disc ({it(mk['depth_mm'], 0)} mm behind): it is a fully written area, easier to find than "
                      f"a line, and it does not move when you move your head. Look for it first.\n")
    lum = luminance_per_irradiance(d, eff)
    deep = max(abs(near), abs(far))                                  # the points farthest from the disc
    shallow = 0.0 if near < 0 < far else min(abs(near), abs(far))    # and those nearest to it
    blur_far, blur_near = (v * d.carrier_u * 20.0 / d.wavelength_nm for v in (deep, shallow))
    white_far, white_near = (v * d.carrier_u * 260.0 / d.wavelength_nm for v in (deep, shallow))   # 430-690 nm
    if d.wavelength_nm < 600.0:
        white_txt = (f"Designed for the luminous centre of a white LED ({d.wavelength_nm:.0f} nm): each colour leaves at a different angle, "
                     f"so a point farthest from the disc is smeared sideways over up to {it(white_far)} mm and one nearest to it over "
                     f"{it(white_near)} mm, but the smear is centred on the point and its bright core is much shorter, so the lines stay "
                     f"readable ({it(white_far / 2)} mm either way at most). In a simulated test scene (a 10 mm cube, 1–18 mm behind "
                     f"the disc) the correlation with the target under a white LED was 0.87 for a 560 nm design against 0.37 for a "
                     f"650 nm one. Use a "
                     f"small LED, in the dark, and keep the scene within a few mm of the disc for the sharpest lines. The two eyes do "
                     f"not get the same colours (the short ones leave the viewing zone first on the lamp's side). Not measured on a "
                     f"real disc: the contrast of the marks at {d.wavelength_nm:.0f} nm may differ from the contrast at 650 nm")
    else:
        white_txt = (f"Only near the disc: each colour leaves at a different angle, so every point smears sideways into a rainbow "
                     f"up to {it(white_far)} mm long for the points farthest from the disc and {it(white_near)} mm for those nearest "
                     f"to it (its bright core is about half as long), with the colours in opposite order behind the disc and in front "
                     f"of it; within 1–2 mm of the disc {subject} {'stay' if cubes else 'stays'} fairly sharp. The two eyes do not get "
                     f"the same colours: the short ones leave the viewing zone first on the lamp's side (simulated: the eye 32 mm "
                     f"towards the lamp gets nothing below about 600 nm, the other eye every colour), and at some head positions the "
                     f"whole written area lights up in a blue or green band, in the simulation up to 15 times brighter than the "
                     f"lines, which then show dark. The red part of the image keeps the right depth. A hologram designed for 560 nm "
                     f"(the “White LED” light of the application, or `--wavelength 560`) centres the rainbow instead of leaving it "
                     f"all on one side and is much clearer under a white LED")
    where, cue = depth_text(near, far)
    slack = 0.5 * (d.eyebox_mm - 65.0)
    lens_mm = 3.0 * d.lamp_distance_mm / (SPOT_M * 1e3)
    rows = "\n".join(f"| {name} | {it(irr)} | {it(lum * irr)} |" for name, irr in SOURCES)
    sha = meta.get("sha256", "<sha256>")
    mids = [m for m in (meta.get("media_ids") or []) if m]
    names = {"MCC 03RG20": "Verbatim DVD-R AZO"}
    disc_txt = ("with code " + " or ".join(f"`{m}`" + (f" ({names[m]})" if m in names else "") for m in mids)
                if mids else "from the same pack used for the calibration")
    if medium.rewritable:
        reuse = ("erases it (quick erase, one or two minutes) and then writes it" if medium.id == "dvd-rw"
                 else "overwrites it")
        disc = f"**{medium.label} {disc_txt}**, blank or already used"
        refuses = (f"It refuses discs that are not {medium.label}. If the disc is not\n"
                   f"   blank it says so and, instead of `YES`, asks you to type `ERASE`: only then it {reuse};\n"
                   "   whatever was on the disc is lost.")
        media_arg = f" -Media {medium.id}"
        by_hand = ("\n   On a used disc the check stops and says so: add `-Overwrite` to both commands to "
                   + ("erase it and\n   rewrite it (`-FullErase` does the full erase, much longer).\n"
                      if medium.id == "dvd-rw" else "overwrite it.\n"))
        again = " The disc can be reused: just burn another image onto it the same way."
        ref, lo, hi = MEDIA[DEFAULT], *medium.reflectivity
        dimmer = (f" A {medium.label} reflects less than a {ref.label} ({lo * 100:.0f}–{hi * 100:.0f} % against "
                  f"{ref.reflectivity[0] * 100:.0f}–{ref.reflectivity[1] * 100:.0f} %): for the same\ncontrast of the marks "
                  f"the image is about {it(1.0 / medium.light)} times dimmer.")
    else:
        disc = f"**blank {medium.label} {disc_txt}**"
        refuses = f"It refuses discs that are not blank or not {medium.label}."
        media_arg = by_hand = again = dimmer = ""
    written_at = f" (it is written at {clock_text(d.angle_deg)})" if d.angle_deg % 360.0 else ""
    txt = f"""# Hologram on {medium.label}: burning and viewing

Image: `{iso_name}` ({meta['sectors']} sectors, {it(meta['sectors'] * 2048 / 2**30, 2)} GiB, no file system).
SHA-256: `{meta.get('sha256', '')}`. Calibration: `{meta['geometry']['id']}`.

## What it contains

{(lambda t: t[:1].upper() + t[1:])(meta.get('target_text', 'Wireframe'))}. The drawing covers {w:.0f} × {h:.0f} mm at {clock_text(d.angle_deg)}, from
{cy + c['ycr'].min():.0f} to {cy + c['ycr'].max():.0f} mm from the centre of the disc. {where}

Binary-amplitude Fresnel hologram with horizontal parallax only, computed for λ = {d.wavelength_nm:.0f} nm.
{how}
{marker_txt}
## Burning

1. You need a Windows PC with a DVD burner and a {disc}: the image is computed for the
   spiral of those discs (calibration `{meta['geometry']['id']}`); with another type of disc it comes out unreadable.
   Python is not needed.
2. {launch}
   The script reads the code of the disc in the burner and **refuses to write if the code does not match**.
   The code neither identifies the pack nor verifies the spiral: use the calibration's pack. The script then
   checks the burner, the disc and the SHA-256 of the image **without writing anything**, asks you to type
   `YES`, then writes the disc at 4x, once, and closes it. If the disc does not offer 4x the check stops and
   lists the available speeds: use the lowest. {refuses}
3. The same steps by hand (`scripts\\media_id.ps1` reads the code of the disc; then the first command checks, the
   second writes):

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\\burn_iso.ps1 -Iso "{iso_rel}" -ExpectedSha256 {sha} -SpeedX 4{media_arg}
   powershell -ExecutionPolicy Bypass -File scripts\\burn_iso.ps1 -Iso "{iso_rel}" -ExpectedSha256 {sha} -SpeedX 4{media_arg} -Burn -Authorization "hologram"
   ```
{by_hand}
   Alternatives not tried with this image: right-click on the file → Windows' *Burn disc image* (without
   *Verify disc*), or ImgBurn → *Write image file to disc*, minimum speed, *Verify* off.
4. When writing ends Windows cannot read the disc: this is normal, there is no file system. The log of the
   burn is in the `burn-log-…` folder next to the image.{again}

## How to view it

- Dark room. Disc upright, preferably on a stand, **recorded side towards you**. Rotate it in its plane until
  the hologram (a {w:.0f} mm zone that looks different, visible in normal light too) is **at the top, at 12 o'clock**{written_at}.
- Eyes at **{d.eye_distance_mm:.0f} mm**, in front of the hologram and at its height.
- **Red point** source at **{d.lamp_angle_deg:.0f}° to your right** of the line of sight, at the same
  height, 0.5–1.5 m from the disc (design: {d.lamp_distance_mm:.0f} mm, that is {lx - cx:.0f} mm to the right and {lz:.0f} mm
  in front of the disc). The height of the source is not critical.
- The viewing zone is {d.eyebox_mm:.0f} mm wide: both eyes plus {slack:.0f} mm on each side. An error of 1°
  in the angle of the source moves it by {d.eye_distance_mm * math.radians(1.0):.0f} mm. The quickest way to
  find it: head and source still, **slowly rotate the disc about its vertical axis** by a few degrees.
- Move your head left and right: {move}. Up and down the image does not change (no vertical parallax).
- To tell where it stands, {cue}.
{arcs_text(meta.get('filler_lines'))}- The specular reflection of the source leaves {d.lamp_angle_deg:.0f}° to your **left**: do not look into it.

### Source

| Source | Result |
|---|---|
| Diode laser 635–660 nm, 1–5 mW, made divergent with a lens of about {lens_mm:.0f} mm focal length (positive or negative) right after the collimator: a 3 mm beam covers 4–5 cm on the disc at {d.lamp_distance_mm / 10:.0f} cm | Sharp lines at all depths, with graininess (speckle). **First choice.** |
| HeNe 633 nm expanded the same way | As above; the viewing zone moves by {abs(d.carrier_u * (d.wavelength_nm - 633.0) / d.wavelength_nm * d.eye_distance_mm):.0f} mm, the depth grows by {abs(d.wavelength_nm / 633.0 - 1.0) * 100:.0f} % |
| **Bare** red power LED (620–660 nm, 1–3 W), with no lens or diffuser, at 40–60 cm | More light and little speckle; the far lines widen because of the 20 nm band: about {it(blur_far)} mm for the points farthest from the disc, {it(blur_near)} mm for those nearest to it. The source must stay small: seen from the disc, each mm of emitter at 50 cm adds {it(deep / 500.0, 2)} mm of blur to the points farthest from the disc |
| Several red LEDs in a **vertical** row | Averages the speckle without blurring (vertically the light is diffuse anyway) |
| White LED, torch | {white_txt} |

Expected brightness, an order-of-magnitude estimate.{dimmer} If {pct(eff)} % of the light goes into the image (to be
measured: between {pct(0.2 * eff)} and {pct(2 * eff)} % depending on the contrast of the marks at {d.wavelength_nm:.0f} nm), a fully written area like the
square gives about {it(lum)} cd/m² for every W/m² on the disc:

| Illumination | W/m² on the disc | Square, cd/m² |
|---|---|---|
{rows}

The lines are thinner but collect the light of a strip of hologram wider than they are: their ratio to the
square is in the “Simulation” section. Around 1 cd/m² you need real darkness and a few minutes of adaptation. Do not
spread the laser over the whole disc: the light outside the hologram is wasted.

## Safety

The light the hologram sends into the eye is a few nanowatts at most per milliwatt of laser. The danger is the direct
beam or its specular reflection: keep them away from the eyes and use the laser already expanded.

## If you see nothing

- Wrong side or hologram not at the top: at 3 and 9 o'clock the tracks are vertical and it does not work.
- Source on the left instead of the right: you see the conjugate image, with inverted depth, coming out
  in front of the disc. If this happens with the source on the right, the direction of the spiral is opposite to the
  one assumed: keep the source on the left ({subject} {"come out" if cubes else "comes out"} mirrored left-right).
- Angle: slide the source between 15° and 40°, or rotate the disc about its vertical axis.
- Room not dark enough or beam too wide: concentrate the laser on the hologram.
"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(txt)


SIM_HEADING = "\n## Simulation\n"
SIM_HEADINGS = (SIM_HEADING, "\n## Simulazione\n")          # the second one heads keys written in Italian


def strip_simulation(txt):
    """A viewing key without its simulation section (English or, from older keys, Italian)."""
    for heading in SIM_HEADINGS:
        txt = txt.split(heading)[0]
    return txt.rstrip("\n") + "\n"


def add_simulation(path, sim, design, medium=MEDIA[DEFAULT]):
    """Append the simulated figures (scripts/simulate_eye.py) to a viewing key, replacing an earlier such section."""
    eff = EFFICIENCY * medium.light
    with open(path, encoding="utf-8") as fh:
        txt = strip_simulation(fh.read())
    rows = []
    for key, name in (("laser", f"Laser {design.wavelength_nm:.0f} nm"), ("led_20nm", "LED, 20 nm band"),
                      ("white_led", "White LED, 430–690 nm")):
        for ex, m in (sim.get(key) or {}).items():
            v = float(ex)
            eye = "at the centre" if abs(v) < 1e-6 else f"at {'−' if v < 0 else '+'}{it(abs(v))} mm"
            rows.append(f"| {name}, eye {eye} | {it(m['correlation'], 2)} | "
                        f"{m['line_to_background']:.0f} | {it(m['grain_on_lines'], 2)} |")
    out = SIM_HEADING + f"""
From the image `{sim['iso']}` through the whole chain of the burner (ID, EDC, scrambler, PI/PO, EFMPlus, random
sign of each sync frame), then an eye with a {it(design.pupil_mm, 0)} mm pupil focused at mid-depth.

| View | Correlation with the target | Lines / background | Graininess on the lines |
|---|---|---|---|
""" + "\n".join(rows) + "\n"
    mk = sim.get("marker")
    if mk:
        lum = luminance_per_irradiance(design, eff)
        r = mk["lines_to_square"]
        out += (f"\nAt the eye's resolution the lines come out {it(r)} times brighter than the square. With the estimates "
                f"of the “Source” section ({pct(eff)} % efficiency):\n\n"
                "| Illumination | Square, cd/m² | Lines, cd/m² |\n|---|---|---|\n"
                + "\n".join(f"| {name} | {it(lum * irr)} | {it(lum * irr * r)} |" for name, irr in SOURCES) + "\n")
    names = (("sim_stereo.png", "left | right eye, to fuse with parallel eyes"),
             ("sim_eye+0.png", "simulated | target"),
             ("sim_parallax.gif", "the head crossing the viewing zone"), ("sim_eye+0_led.png", "LED"),
             ("sim_eye+0_white.png", "white LED"))
    here = os.path.dirname(os.path.abspath(path))
    shown = ", ".join(f"`{n}` ({what})" for n, what in names if os.path.exists(os.path.join(here, n)))
    out += f"""
Graininess is deviation / mean along the lines: with the laser it is the speckle, plus the non-uniformities.

Images: {shown}.

The simulation does not know the real contrast of the marks (hence the absolute brightness), the residuals of the
geometric calibration or the light scattered by the groove: these are the things to measure on the first disc.
"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(txt + out)


# ---------------------------------------------------------------- whole-disc window (realholo.window, realholo.disc)
WINDOW_SPOT_M = 0.125              # the lamp must light the whole disc
WINDOW_SOURCES = (("5 mW laser expanded over the whole disc (12.5 cm)", 5e-3),
                  ("50 mW laser expanded over the whole disc", 50e-3),
                  ("200 mW laser expanded over the whole disc", 200e-3))


def draw_window_layout(eng, path, size=900):
    """Left: the disc seen from its data side, the scene's points (as the central eye sees them) and where the
    window ends for that eye. Right: seen from above, the disc edge-on with the lamp and the eyes."""
    from PIL import Image, ImageDraw
    from . import window
    d = eng.design
    W, H = 2 * size, size
    im = Image.new("RGB", (W, H), (18, 18, 22))
    dr = ImageDraw.Draw(im)
    c0, s = (size // 2, size // 2), size / 130.0

    def P(x, y):
        return (c0[0] + x * s, c0[1] - y * s)

    for r, col in ((60, (90, 90, 110)), (eng.preset.outer_mm, (60, 60, 80)), (eng.preset.inner_mm, (60, 60, 80)),
                   (7.5, (90, 90, 110))):
        dr.ellipse([P(-r, r), P(r, -r)], outline=col, width=2)
    c = eng.cloud
    step = max(1, c["xcr"].size // 40000)
    for x, y in zip(c["xcr"][::step], c["ycr"][::step]):
        dr.point(P(x, y), fill=(255, 110, 110))
    fa = window.fan_angles(d, eng.band)
    for sign, key in ((1, "lamp_side"), (-1, "far_side")):
        t = math.radians(fa[key]["ends_deg"])
        for up in (1, -1):
            dr.line([P(sign * eng.preset.inner_mm * math.sin(t), up * eng.preset.inner_mm * math.cos(t)),
                     P(sign * eng.preset.outer_mm * math.sin(t), up * eng.preset.outer_mm * math.cos(t))],
                    fill=(255, 210, 90), width=1)
    dr.text((10, 10), "Disc seen from the data side (recorded side towards you)", fill=(230, 230, 230))
    dr.text((10, 30), "scene (red) as the central eye sees it; the window ends at the yellow lines",
            fill=(255, 120, 120))
    dr.text(P(-58, 3), "dark wedge", fill=(150, 150, 150))
    dr.text(P(36, 3), "dark wedge", fill=(150, 150, 150))
    ox, oy = size + size // 2, int(size * 0.86)
    k = size * 0.70 / max(d.lamp_distance_mm, d.eye_distance_mm)
    dr.line([(ox - 60 * k, oy), (ox + 60 * k, oy)], fill=(160, 160, 190), width=5)
    dr.text((ox - 60, oy + 12), "disc (from above)", fill=(160, 160, 190))
    ez = d.eye_distance_mm
    lx, _, lz = d.lamp()
    half = 0.5 * d.eyebox_mm
    for e in (-32.5, 32.5):
        dr.line([(ox, oy), (ox + e * k, oy - ez * k)], fill=(120, 200, 255), width=1)
        dr.ellipse([(ox + e * k - 6, oy - ez * k - 6), (ox + e * k + 6, oy - ez * k + 6)], fill=(120, 200, 255))
    dr.line([(ox - half * k, oy - ez * k + 12), (ox + half * k, oy - ez * k + 12)], fill=(120, 200, 255), width=3)
    dr.text((ox - half * k - 330, oy - ez * k - 8),
            f"eyes at {ez:.0f} mm in front of the centre; viewing zone {d.eyebox_mm:.0f} mm", fill=(120, 200, 255))
    for e in (-60, 60):
        dr.line([(ox + e * k, oy), (ox + lx * k, oy - lz * k)], fill=(255, 210, 90), width=1)
    dr.ellipse([(ox + lx * k - 9, oy - lz * k - 9), (ox + lx * k + 9, oy - lz * k + 9)], fill=(255, 210, 90))
    dr.text((ox + lx * k - 330, oy - lz * k - 30),
            f"source {d.wavelength_nm:.0f} nm: {d.lamp_angle_deg:.1f} degrees to the right, at {d.lamp_distance_mm:.0f} mm, "
            f"over the whole disc", fill=(255, 210, 90))
    dr.line([(ox, oy), (ox - lx * k * 0.45, oy - lz * k * 0.45)], fill=(110, 110, 110), width=1)
    dr.text((ox - lx * k * 0.45 - 190, oy - lz * k * 0.45 - 16), "specular reflection", fill=(130, 130, 130))
    dr.text((size + 10, 10), "Top view", fill=(230, 230, 230))
    im.save(path)


def write_window_key(eng, meta, path, iso_path):
    """The viewing key of a whole-disc window hologram."""
    from . import window
    d = eng.design
    medium = medium_of(meta)
    eff = EFFICIENCY * medium.light
    iso_name, iso_full = os.path.basename(iso_path), os.path.abspath(iso_path)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        iso_rel = os.path.relpath(iso_full, root)
    except ValueError:                                              # another drive
        iso_rel = iso_full
    if iso_rel.startswith(".."):
        iso_rel = iso_full
    lx, _, lz = d.lamp()
    c = eng.cloud
    near, far = float(c["d"].min()), float(c["d"].max())
    out_mm = max(-near, 0.0)                                        # how far the scene comes out of the disc
    reach = max(abs(near), abs(far))
    led_blur = it(reach * d.carrier_u * 20.0 / d.wavelength_nm)
    if near >= 0:
        where = f"Everything stands **behind** the disc, between {near:.0f} and {far:.0f} mm."
        led_txt = f"far points (about {led_blur} mm at the back with a 20 nm band)"
        move = ("the far parts slide relative to the near ones, and what is behind the hole\n"
                "  and behind the edges comes into view")
    else:
        if far <= 0:
            where = (f"Everything stands **in front of** the disc, between {-far:.0f} and {-near:.0f} mm towards you: the scene comes "
                     f"out of the disc.")
            move = ("the scene slides across the disc in the direction opposite to the head, the more\n"
                    "  the further it comes out")
        else:
            where = (f"The scene **straddles** the disc: from {-near:.0f} mm in front (towards you) to {far:.0f} mm "
                     f"behind.")
            move = ("what stands in front of the disc slides in the direction opposite to the head, what\n"
                    "  stands behind follows it")
        led_txt = f"points far from the disc (about {led_blur} mm at {reach:.0f} mm from the disc, with a 20 nm band)"
    peek = ", and as you move your head what was behind\nthe hole or behind the edge comes into view." if far > 0 else "."
    out_txt = ""
    if out_mm > 0:
        astig = 1000.0 / (d.eye_distance_mm - out_mm) - 1000.0 / d.eye_distance_mm
        out_txt = f"""**What comes out of the disc** is a real image: the fringes of those points make the light converge in front of the
disc (up to {out_mm:.0f} mm), and from there it travels on towards the eyes. The source stays where it is. Compared with a scene behind the disc:

- the eyes must converge **in front of the disc**, not on the disc. It helps to hold the tip of a pencil about
  {0.5 * out_mm:.0f} mm from the disc, look at it and then take it away;
- an object in front is seen only where, along the line of sight, there is written disc behind it: the hole, the edge and
  the dark wedges cut it even though they are farther away than it is, and there the relief effect breaks down. This happens
  when you move your head towards the edges of the viewing zone;
- the disc focuses only along the track: the most protruding point is in focus at {d.eye_distance_mm - out_mm:.0f} mm from the eyes
  horizontally and at {d.eye_distance_mm:.0f} mm (on the disc) vertically, {it(astig, 2)} dioptres of astigmatism (geometric estimate). The
  further the scene comes out, the more the fine details smear vertically.

"""
    hist = meta.get("gs_history") or [{}]
    g0 = hist[0]
    g1 = next((h for h in hist if h.get("kept")), hist[-1])
    fa = window.fan_angles(d, eng.band)
    ends = 0.5 * (fa["lamp_side"]["ends_deg"] + fa["far_side"]["ends_deg"])
    full = 0.5 * (fa["lamp_side"]["full_deg"] + fa["far_side"]["full_deg"])
    wedge_in = 2 * eng.preset.inner_mm * math.cos(math.radians(ends))
    wedge_out = 2 * eng.preset.outer_mm * math.cos(math.radians(ends))
    lum = luminance_per_irradiance(d, eff)
    area = math.pi * (0.5 * WINDOW_SPOT_M) ** 2
    rows = "\n".join(f"| {name} | {it(p / area, 2)} | {it(lum * p / area, 2)} |" for name, p in WINDOW_SOURCES)
    sha = meta.get("sha256", "<sha256>")
    mids = [m for m in (meta.get("media_ids") or []) if m]
    names = {"MCC 03RG20": "Verbatim DVD-R AZO"}
    disc_txt = ("with code " + " or ".join(f"`{m}`" + (f" ({names[m]})" if m in names else "") for m in mids)
                if mids else "from the same pack used for the calibration")
    media_arg = f" -Media {medium.id}" if medium.rewritable else ""
    blank = "blank or already used" if medium.rewritable else "blank"
    erase_note = " (the check asks for `ERASE` before rewriting a used one)" if medium.rewritable else ""
    lens_mm = 3.0 * d.lamp_distance_mm / (WINDOW_SPOT_M * 1e3)
    slack = 0.5 * (d.eyebox_mm - 65.0)
    txt = f"""# Whole-disc hologram on {medium.label}: burning and viewing

Image: `{iso_name}` ({meta['sectors']} sectors, {it(meta['sectors'] * 2048 / 2**30, 2)} GiB, no file system).
SHA-256: `{meta.get('sha256', '')}`. Calibration: `{meta['geometry']['id']}`.

## What it contains

{(lambda t: t[:1].upper() + t[1:])(meta.get('target_text', 'A scene'))}. {where}

**The whole disc is the window**: scene and hologram are computed as if the disc were a full circle, and only
the recordable ring is written. As with an analogue hologram whose centre is covered, each eye sees the scene
through the part of the disc its lines of sight cross{peek}

{out_txt}One limit comes from the disc: it deflects light only along the track, and at 3 and 9 o'clock the tracks are vertical. The window
is therefore made of **two fans**, above and below the hole, about ±{ends:.0f}° wide around 12 and 6 o'clock (full brightness
up to about ±{full:.0f}°, then it falls off). To the right and to the left there remain **two dark wedges**, {wedge_in:.0f} mm tall near the
hole and {wedge_out:.0f} mm at the edge. There is no parallax up and down: you cannot look behind the wedges.

Binary-amplitude Fresnel hologram with horizontal parallax only, λ = {d.wavelength_nm:.0f} nm. Cloud of {eng.n_points} points
(Mitsuba path tracing: the light from every point towards {len(c['eyes'])} eye positions, with shadows and occlusions) on
{eng.F} sync frames, {100.0 * eng.F / eng.n_disc_frames:.0f} % of the disc. Point amplitudes optimised in {len(hist) - 1} passes: error on the
light of the points {it(g0.get('fit_error', float('nan')), 4)} → {it(g1.get('fit_error', float('nan')), 4)}, CV light/target {it(g0.get('cv_points', float('nan')), 3)} → {it(g1.get('cv_points', float('nan')), 3)}.

## Burning

1. You need a Windows PC with a DVD burner and a **{blank} {medium.label} {disc_txt}**{erase_note}: the image is computed
   for the spiral of those discs (calibration `{meta['geometry']['id']}`); with another type of disc it comes out unreadable.
2. From PowerShell, in the project folder:
   `powershell -ExecutionPolicy Bypass -File scripts\\burn_wizard.ps1 -Iso "{iso_rel}"`
   The script reads the code of the disc and **refuses to write if the code does not match**. The code neither
   identifies the pack nor verifies the spiral: use the calibration's pack. The script checks the burner,
   the disc and the SHA-256 **without writing anything**, asks for `YES`, then writes at 4x once and closes the disc.
   (`BURN.cmd` works too as long as this is the newest image computed with the disc's calibration: it says
   which image it chose before asking for confirmation.)
3. The same steps by hand:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\\burn_iso.ps1 -Iso "{iso_rel}" -ExpectedSha256 {sha} -SpeedX 4{media_arg}
   powershell -ExecutionPolicy Bypass -File scripts\\burn_iso.ps1 -Iso "{iso_rel}" -ExpectedSha256 {sha} -SpeedX 4{media_arg} -Burn -Authorization "hologram"
   ```
4. When writing ends Windows cannot read the disc: this is normal, there is no file system.

## How to view it

- Dark room. Disc upright, preferably on a stand, **recorded side towards you**.
- Eyes at **{d.eye_distance_mm:.0f} mm**, in front of the **centre of the disc** and at its height.
- **Red point** source at **{d.lamp_angle_deg:.0f}° to your right** of the line of sight, at the same height
  as the centre of the disc, 0.5–1.5 m away (design: {d.lamp_distance_mm:.0f} mm, that is {lx:.0f} mm to the right and {lz:.0f} mm in front of the
  disc). It must light **the whole disc**: a beam at least 12 cm wide on the disc.
- **Rotate the disc in its plane** until the two wedges without image are to the right and to the left and the scene is
  upright. Upside down (rotated by 180°) it does not work: the source would end up on the wrong side.
- The viewing zone is {d.eyebox_mm:.0f} mm wide: both eyes plus {slack:.0f} mm on each side. An error of 1° in the angle
  of the source moves it by {d.eye_distance_mm * math.radians(1.0):.0f} mm. To find it: head and source still, slowly rotate the disc
  about its vertical axis by a few degrees.
- Move your head right and left: {move}. Up and down the image does not change.
- Along the horizontal diameter, in the wedges, there is a **bright red stripe**: it is the light of the source
  scattered by the tracks without being deflected (the same stripe as on any CD under a lamp). This is normal.
- Outside the viewing zone bright red rays appear on the disc (the light of the dark filler): if you see
  one inside the image you are too far to the right or to the left.
- The specular reflection of the source leaves {d.lamp_angle_deg:.0f}° to your **left**: do not look into it.

### Source and brightness

Diode laser 635–660 nm made divergent with a lens of about {lens_mm:.0f} mm focal length right after the collimator:
a 3 mm beam covers 12–13 cm on the disc at {d.lamp_distance_mm / 10:.0f} cm. A bare red LED gives less graininess but blurs the
{led_txt}. No white light.

**It is darker than the cube hologram**, for two reasons: the same light is spread over the whole disc (about 8 times
the area of a 4.5 cm spot) and solid surfaces are less bright than lines. Order-of-magnitude estimate,
if {pct(eff)} % of the light goes into the image (to be measured: between {pct(0.2 * eff)} and {pct(2 * eff)} %):

| Illumination | W/m² on the disc | Brightest surface, cd/m² |
|---|---|---|
{rows}

Below 1 cd/m² you need real darkness and a few minutes of adaptation. With little power you can also narrow the beam
onto one of the two fans at a time.

## Safety

A laser of tens of mW is dangerous as long as the beam is narrow: expand it **before** pointing it, and keep the direct
beam and the specular reflection away from the eyes. The light the hologram sends into the eye is negligible.

## If you see nothing

- Wrong side, or disc upside down: rotate it by 180° in its plane.
- Source on the left instead of the right: you see the conjugate image, with inverted depth. If this happens with
  the source on the right, the direction of the spiral is opposite to the one assumed: keep the source on the left (the scene
  comes out mirrored left-right).
- Angle: slide the source between 20° and 45°, or rotate the disc about its vertical axis.
- Room not dark enough, or beam not covering the disc.
"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(txt)


def add_window_simulation(path, sim):
    """Append the figures of scripts/simulate_window.py for the whole disc to a window's viewing key, replacing an
    earlier such section."""
    with open(path, encoding="utf-8") as fh:
        txt = strip_simulation(fh.read())
    rows = []
    for ex, m in sim["eyes"].items():
        v = float(ex)
        eye = "at the centre" if abs(v) < 1e-6 else f"at {'−' if v < 0 else '+'}{it(abs(v))} mm"
        dark = m.get("scene_to_dark")
        rows.append(f"| Eye {eye} | {it(m.get('correlation', float('nan')), 2)} | "
                    f"{'–' if dark is None else it(dark, 0)} | {it(m.get('grain_on_the_scene', float('nan')), 2)} |")
    out = SIM_HEADING + f"""
From the image `{sim['iso']}` through the whole chain of the burner (ID, EDC, scrambler, PI/PO, EFMPlus, random
sign of each sync frame), then an eye with the pupil sampled in two dimensions, focused on the scene
(`scripts\\simulate_window.py`; all the sync frames of the ring, in tiles of {it(sim['tile_mm'], 0)} mm). The figures are at the
eye's resolution (0.1 mm on the disc); graininess is deviation / mean over the scene (laser speckle
included).

| View | Correlation with the target | Scene / dark | Graininess on the scene |
|---|---|---|---|
""" + "\n".join(rows) + """

Images: `sim_views.png` (left eye, centre, right eye), `sim_whole.png` (simulated | target for each eye).

The simulation does not know the real contrast of the marks (hence the absolute brightness), the residuals of the
geometric calibration, the light scattered by the groove or the stripe of undeflected light along the horizontal
diameter: these are the things to look at on the first disc.
"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(txt + out)
