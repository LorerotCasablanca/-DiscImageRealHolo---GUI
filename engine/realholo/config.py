"""Viewing geometry of the hologram: wavelength, where the patch is, where the eyes and the lamp are.

Canvas coordinates (mm, dvdgrating conventions): the disc seen from its data side, hub at the origin, X to the
right, Y up, Z towards the viewer. The patch sits at 12 o'clock, where the track runs along +X, so the
controllable direction of the diffraction (u = (l + e) . t) is horizontal and the lamp goes to the right of the
line of sight. The design frame used for the target is the canvas shifted to the patch centre.

A patch may also be written elsewhere on the disc (angle_deg, clockwise from 12 o'clock): it is designed exactly as
at 12 o'clock, in the canvas turned by that angle (the patch's own frame), and seen by turning the disc until the
patch is at 12 o'clock. Every coordinate of the design (center_mm, the lamp, the eyes, the engines' boxes) is in
the patch's own frame; to_disc() gives the disc's.
"""
import json
import math
from dataclasses import asdict, dataclass


@dataclass
class Design:
    wavelength_nm: float = 650.0      # red laser diode / DVD-R recording wavelength (mark contrast is specified there)
    center_mm: tuple = (0.0, 40.0)    # canvas (X, Y) of the patch centre: 12 o'clock, 40 mm from the hub
    eye_distance_mm: float = 400.0    # D: eyes straight in front of the patch centre
    eyebox_mm: float = 80.0           # width of the horizontal viewing zone at D (both eyes + some head movement)
    lamp_distance_mm: float = 500.0   # point source (diverging laser / small LED) distance from the patch centre
    carrier_u: float = 0.45           # (l + e) . t at the patch centre for the central eye: sets the lamp angle
    lamp_dy_mm: float = 0.0           # lamp height above the patch centre (free: rows scatter vertically)
    row_mm: float = 0.10              # vertical extent on the disc of the rows that carry one point (~1 arcmin at D)
    spacing_mm: float = 0.10          # spacing of the cloud's points along every line, as seen from the central eye
    d_min_mm: float = 0.4             # points closer to the disc plane are pushed to +-d_min (too short fringes)
    rho_ref_mm: float = 5.0           # reference distance of the 1/sqrt(rho) amplitude of a 2-D cylindrical wave
    pupil_mm: float = 4.0             # eye pupil (simulation only)
    angle_deg: float = 0.0            # where the patch is on the disc: degrees clockwise from 12 o'clock

    # ------------------------------------------------------------ derived
    @property
    def theta_ref(self):
        """The spiral angle (rad) of the patch's 12 o'clock: local angle = spiral angle - theta_ref."""
        return math.radians(self.angle_deg)

    def to_disc(self, x, y):
        """Disc (canvas) coordinates of points (x, y) given in the patch's own frame (numbers or numpy arrays)."""
        a = math.radians(self.angle_deg)
        c, s = math.cos(a), math.sin(a)
        return x * c + y * s, -x * s + y * c

    @property
    def wavelength_mm(self):
        return self.wavelength_nm * 1e-6

    @property
    def k0(self):
        """rad / mm"""
        return 2.0 * math.pi / self.wavelength_mm

    @property
    def lamp_angle_deg(self):
        return math.degrees(math.asin(self.carrier_u))

    def lamp(self):
        """Canvas (x, y, z) of the point source: lamp_distance from the patch centre, asin(carrier_u) to the right."""
        a = math.asin(self.carrier_u)
        cx, cy = self.center_mm
        return (cx + self.lamp_distance_mm * math.sin(a), cy + self.lamp_dy_mm, self.lamp_distance_mm * math.cos(a))

    def eye(self, dx_mm=0.0):
        """Canvas (x, y, z) of an eye moved dx_mm sideways from the central position."""
        cx, cy = self.center_mm
        return (cx + dx_mm, cy, self.eye_distance_mm)

    @property
    def eyebox_rel(self):
        """(lo, hi) of the viewing zone, x relative to the patch centre."""
        return -0.5 * self.eyebox_mm, 0.5 * self.eyebox_mm

    def to_json(self):
        d = asdict(self)
        d["center_mm"] = list(self.center_mm)
        d["lamp_mm"] = [round(v, 3) for v in self.lamp()]
        d["lamp_angle_deg"] = round(self.lamp_angle_deg, 3)
        return d

    @classmethod
    def from_json(cls, d):
        keys = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "center_mm" in keys:
            keys["center_mm"] = tuple(keys["center_mm"])
        return cls(**keys)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, indent=2)


def clock(angle_deg):
    """A position on the disc as on a clock face: 0 -> '12:00', 90 -> '3:00', 45 -> '1:30', 100 -> '3:20'."""
    minutes = int(round((float(angle_deg) % 360.0) * 2.0)) % 720             # 30 degrees per hour, 0.5 per minute
    h, m = divmod(minutes, 60)
    return f"{h or 12}:{m:02d}"


def tangential_u(X, Y, eye, lamp):
    """u = (l + e) . t at canvas points (X, Y) for an eye and a lamp (x, y, z): the along-track component of the
    unit vectors from the point to the lamp and to the eye (as dvdgrating.viewing.tangential_u)."""
    import numpy as np
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    r = np.hypot(X, Y)
    gx = np.zeros_like(X)
    gy = np.zeros_like(X)
    for q in (eye, lamp):
        dx, dy, dz = q[0] - X, q[1] - Y, q[2]
        n = np.sqrt(dx * dx + dy * dy + dz * dz)
        gx += dx / n
        gy += dy / n
    return (gx * Y - gy * X) / r
