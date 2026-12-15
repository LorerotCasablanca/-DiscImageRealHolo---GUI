"""Disc calibrations: which spiral geometry to compute an image with, for the disc and the burner at hand.

A calibration is a spiral geometry (DiscImageStudio's preset numbers) plus what it is known to belong to: the kind of
disc, the manufacturer codes (MIDs) of the discs it was made for, and the burners it was measured or proven with.

Sources, in the order they are listed:
  user      %LOCALAPPDATA%\\DiscImageRealHolo\\calibrations.json, written by this application (imported presets,
            edited entries). An entry with the id of a bundled one replaces it.
  bundled   engine/data/calibrations.json, with geometries from the engine's built-in presets
  disc-probe engine/data/discprobe/*.json and imported disc-probe presets: spiral measurements, tied to the drive
            that made them

The automatic choice is the one scripts/calibration.ps1 makes, in this order:
  1. a preferred calibration for this disc code and kind, regardless of the burner;
  2. a calibration for this code proven with this burner;
  3. a disc-probe measurement of discs with this code made with this burner;
  4. the first calibration for this code (proven with another burner, or with none in particular);
  5. a disc-probe measurement of discs with this code made with another burner.
Neither the MID nor the burner identifies the pack or verifies the spiral: every choice carries that warning.
"""
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from . import paths

CHANNEL_BIT_NM = 133.3
PSN_OFFSET = 0x30000
USER_FORMAT = "discimagerealholo-calibrations"
MEDIA = ("dvd-r", "cd-r")


def norm(text):
    return re.sub(r"\s+", " ", str(text or "")).strip().upper()


@dataclass
class Geometry:
    id: str
    inner_mm: float
    outer_mm: float
    total_sectors: int
    channel_bit_nm: float = CHANNEL_BIT_NM
    pitch_linear: float = 0.0
    pitch_quadratic: float = 0.0
    pitch_cubic: float = 0.0
    psn_offset: int = PSN_OFFSET
    twist_deg_per_mm: float = 0.0
    linear_velocity_mm_s: Optional[float] = None
    usable_sectors: Optional[int] = None

    def to_dict(self):
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_dict(cls, d):
        return cls(id=str(d.get("id", "")), inner_mm=float(d["inner_mm"]), outer_mm=float(d["outer_mm"]),
                   total_sectors=int(d["total_sectors"]), channel_bit_nm=float(d.get("channel_bit_nm", CHANNEL_BIT_NM)),
                   pitch_linear=float(d.get("pitch_linear", 0.0)), pitch_quadratic=float(d.get("pitch_quadratic", 0.0)),
                   pitch_cubic=float(d.get("pitch_cubic", 0.0)), psn_offset=int(d.get("psn_offset", PSN_OFFSET)),
                   twist_deg_per_mm=float(d.get("twist_deg_per_mm", 0.0)),
                   linear_velocity_mm_s=d.get("linear_velocity_mm_s"), usable_sectors=d.get("usable_sectors"))

    @classmethod
    def from_dis(cls, p, fallback_id=""):
        """DiscImageStudio's preset form (innerRadiusMm, outerRadiusMm, totalSectors, ...)."""
        return cls(id=str(p.get("id") or fallback_id), inner_mm=float(p["innerRadiusMm"]),
                   outer_mm=float(p["outerRadiusMm"]), total_sectors=int(p.get("totalSectors") or p["sectors"]),
                   channel_bit_nm=float(p.get("channelBitLengthNm", CHANNEL_BIT_NM)),
                   pitch_linear=float(p.get("pitchLinear", 0.0)), pitch_quadratic=float(p.get("pitchQuadratic", 0.0)),
                   pitch_cubic=float(p.get("pitchCubic", 0.0)), usable_sectors=p.get("usableSectors"),
                   linear_velocity_mm_s=p.get("linearVelocityMmPerSecond"))

    def to_dis(self, display_name=""):
        """DiscImageStudio's preset form: what the hologram engine's --preset takes as a .json file."""
        d = {"id": self.id, "innerRadiusMm": self.inner_mm, "outerRadiusMm": self.outer_mm,
             "totalSectors": self.total_sectors, "channelBitLengthNm": self.channel_bit_nm,
             "pitchLinear": self.pitch_linear, "pitchQuadratic": self.pitch_quadratic, "pitchCubic": self.pitch_cubic}
        if display_name:
            d["displayName"] = display_name
        if self.usable_sectors is not None:
            d["usableSectors"] = self.usable_sectors
        if self.linear_velocity_mm_s is not None:
            d["sectors"] = d.pop("totalSectors")
            d["linearVelocityMmPerSecond"] = self.linear_velocity_mm_s
        return d

    @property
    def size_bytes(self):
        return self.total_sectors * 2048

    def problems(self, media="dvd-r"):
        """Implausible numbers for a 12 cm disc of this kind (each one a sentence)."""
        out = []
        if not self.outer_mm > self.inner_mm:
            out.append("The outer radius must be larger than the inner radius.")
        if media == "dvd-r":
            if not 22.0 <= self.inner_mm <= 26.0:
                out.append(f"Inner radius {self.inner_mm:.3f} mm is outside 22-26 mm.")
            if not 55.0 <= self.outer_mm <= 59.0:
                out.append(f"Outer radius {self.outer_mm:.3f} mm is outside 55-59 mm.")
            if not 2_000_000 <= self.total_sectors <= 2_400_000:
                out.append(f"{self.total_sectors} sectors is not the capacity of a single-layer DVD.")
            if self.total_sectors % 16:
                out.append("The sector count is not a whole number of ECC blocks (16 sectors).")
        if media == "cd-r" and (not self.linear_velocity_mm_s or self.linear_velocity_mm_s <= 0):
            out.append("CD-R requires a positive calibrated linear velocity (mm/s).")
        if self.usable_sectors is not None and not 0 < self.usable_sectors <= self.total_sectors:
            out.append("Usable sectors must be positive and within the disc capacity.")
        if media == "dvd-r" and not 120.0 <= self.channel_bit_nm <= 150.0:
            out.append(f"Channel bit length {self.channel_bit_nm} nm is implausible.")
        return out


@dataclass
class Calibration:
    id: str
    disc: str = ""
    media: str = "dvd-r"
    mids: list = field(default_factory=list)
    recorders: list = field(default_factory=list)
    preferred: bool = False
    note: str = ""
    source: str = "user"                  # user / bundled / disc-probe
    geometry: Optional[Geometry] = None
    measurement: dict = field(default_factory=dict)   # disc-probe: drive, firmware, quality, sigma_deg, measured_span_mm
    origin: str = ""                      # the file it came from

    @property
    def measured_with(self):
        return self.measurement.get("drive", "") if self.measurement else ""

    @property
    def editable(self):
        return self.source == "user"

    def for_disc(self, mid, media=None):
        return norm(mid) in {norm(m) for m in self.mids} and (not media or self.media == media)

    def proven_with(self, recorder):
        return bool(recorder) and norm(recorder) in {norm(r) for r in self.recorders}

    def describe(self):
        bits = [self.disc or "unnamed disc", self.media.upper()]
        if self.mids:
            bits.append("MID " + ", ".join(self.mids))
        return f"{self.id} ({'; '.join(bits)})"

    def to_user_dict(self):
        d = {"calibration": self.id, "disc": self.disc, "media": self.media, "mids": list(self.mids),
             "recorders": list(self.recorders), "preferred": bool(self.preferred), "note": self.note,
             "kind": self.source if self.source == "disc-probe" else "table",
             "geometry": self.geometry.to_dict() if self.geometry else None}
        if self.measurement:
            d["measurement"] = self.measurement
        if self.origin:
            d["origin"] = self.origin
        return d


# ---- loading -------------------------------------------------------------------------------------

def _engine_presets():
    """The hologram engine's built-in presets {id: Geometry} (engine/dvdgrating/geometry.py)."""
    engine = str(paths.engine_dir())
    if engine not in sys.path:
        sys.path.append(engine)
    try:
        from dvdgrating.geometry import PRESETS
    except Exception:
        return {}
    out = {}
    for pid, p in PRESETS.items():
        out[pid] = Geometry(pid, p.inner_mm, p.outer_mm, p.total_sectors, p.channel_bit_nm, p.pitch_linear,
                            p.pitch_quadratic, p.pitch_cubic, p.psn_offset, getattr(p, "twist_deg_per_mm", 0.0))
    return out


def _measurement_entry(path, data, source):
    p = data.get("preset", data)
    meas = dict(data.get("measurement") or {})
    geo = Geometry.from_dis(p, fallback_id=Path(path).stem)
    disc = meas.get("disc", "")
    label = meas.get("label") or p.get("displayName") or ""
    keep = {k: meas[k] for k in ("drive", "firmware", "quality", "sigma_deg", "measured_span_mm", "disc", "label")
            if k in meas}
    return Calibration(id=geo.id, disc=label or disc, media="dvd-r", mids=[disc] if disc else [], recorders=[],
                       note=p.get("description", ""), source=source, geometry=geo, measurement=keep, origin=str(path))


def bundled_table_path():
    return paths.engine_dir() / "data" / "calibrations.json"


def user_table_path():
    return paths.user_dir() / "calibrations.json"


def load_bundled():
    presets = _engine_presets()
    out = []
    try:
        table = json.loads(bundled_table_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        table = {"calibrations": []}
    for e in table.get("calibrations", []):
        out.append(Calibration(id=e["calibration"], disc=e.get("disc", ""), media=e.get("media", "dvd-r"),
                               mids=list(e.get("mids", [])), recorders=list(e.get("recorders", [])),
                               preferred=bool(e.get("preferred", False)), note=e.get("note", ""), source="bundled",
                               geometry=presets.get(e["calibration"]), origin=str(bundled_table_path())))
    probe_dir = paths.engine_dir() / "data" / "discprobe"
    cd_table = paths.engine_dir() / "data" / "cd-presets.json"
    for entry in import_file(cd_table):
        entry.source = "bundled"
        out.append(entry)
    for f in sorted(probe_dir.glob("*.json")) if probe_dir.is_dir() else []:
        try:
            out.append(_measurement_entry(f, json.loads(f.read_text(encoding="utf-8-sig")), "disc-probe"))
        except (OSError, ValueError, KeyError):
            continue
    return out


def load_user():
    path = user_table_path()
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for e in data.get("calibrations", []):
        geo = Geometry.from_dict(e["geometry"]) if e.get("geometry") else None
        source = "disc-probe" if e.get("kind") == "disc-probe" else "user"
        cal = Calibration(id=e["calibration"], disc=e.get("disc", ""), media=e.get("media", "dvd-r"),
                          mids=list(e.get("mids", [])), recorders=list(e.get("recorders", [])),
                          preferred=bool(e.get("preferred", False)), note=e.get("note", ""), source=source,
                          geometry=geo, measurement=dict(e.get("measurement") or {}), origin=e.get("origin", ""))
        cal.user = True
        out.append(cal)
    return out


def load_all():
    """User entries first (they replace bundled entries with the same id), then the bundled ones."""
    user = load_user()
    ids = {c.id for c in user}
    return user + [c for c in load_bundled() if c.id not in ids]


def save_user(calibrations):
    """Write the user's entries (those loaded from or meant for the user table)."""
    path = user_table_path()
    data = {"format": USER_FORMAT, "version": 1,
            "about": "Calibrations added or edited in DiscImageRealHolo. An entry with the id of a bundled calibration "
                     "replaces it. geometry: spiral numbers in mm; mids: disc manufacturer codes; recorders: "
                     "'VENDOR PRODUCT' of the burners the calibration was measured or proven with.",
            "calibrations": [c.to_user_dict() for c in calibrations]}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def is_user(cal):
    return getattr(cal, "user", False)


def upsert_user(cal):
    """Add or replace one user entry (by id) and save the table."""
    cal.user = True
    entries = [c for c in load_user() if c.id != cal.id]
    entries.insert(0, cal)
    save_user(entries)


def delete_user(cal_id):
    save_user([c for c in load_user() if c.id != cal_id])


# ---- imports -------------------------------------------------------------------------------------

def dis_user_presets_path():
    base = os.environ.get("LOCALAPPDATA")
    return Path(base) / "DiscImageStudio" / "disc-presets.json" if base else None


def import_file(path):
    """Calibration drafts (not saved) from a DiscImageStudio presets file (disc-presets.json), a DiscImageStudio
    project (.discproj), a disc-probe preset (with "preset" and "measurement") or a single preset in
    DiscImageStudio's form. Raises ValueError for anything else."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        raise ValueError(f"{path.name}: not a readable JSON file ({e})") from e
    if path.suffix.lower() == ".discproj" or ("geometry" in data and "discFamily" in data):
        family = data.get("discFamily", "dvd").lower()
        if family not in ("cd", "dvd"):
            raise ValueError(f"{path.name}: unsupported disc family {family}.")
        g = data["geometry"]
        name = data.get("name") or path.stem
        geo = Geometry.from_dis(g, fallback_id="discproj-" + re.sub(r"[^\w.-]+", "-", name).strip("-").lower())
        geo.id = "discproj-" + re.sub(r"[^\w.-]+", "-", name).strip("-").lower()
        return [Calibration(id=geo.id, disc=name, geometry=geo, media=family + "-r", note=f"from DiscImageStudio project {path.name}",
                            origin=str(path))]
    if "dvdPresets" in data or "cdPresets" in data:
        out = []
        for p in data.get("dvdPresets", []):
            if "totalSectors" not in p:
                continue
            geo = Geometry.from_dis(p)
            if p["id"] == "user-custom-dvd":
                continue          # DiscImageStudio's generic nominal entry, not a calibration
            out.append(Calibration(id="dis-" + geo.id, disc=p.get("displayName") or geo.id,
                                   geometry=Geometry(**{**geo.to_dict(), "id": "dis-" + geo.id}),
                                   note=f"DiscImageStudio user preset {p.get('displayName') or geo.id}", origin=str(path)))
        for p in data.get("cdPresets", []):
            if p.get("id") != "user-custom-cd" and "sectors" in p:
                geo = Geometry.from_dis(p)
                geo.id = "dis-" + geo.id
                out.append(Calibration(id=geo.id, disc=p.get("displayName") or geo.id, media="cd-r",
                                       geometry=geo, origin=str(path)))
        if not out:
            raise ValueError(f"{path.name}: no supported calibration in this DiscImageStudio presets file")
        return out
    if "measurement" in data and "preset" in data:
        cal = _measurement_entry(path, data, "disc-probe")
        cal.recorders = []
        return [cal]
    p = data.get("preset", data)
    if ("totalSectors" in p or "linearVelocityMmPerSecond" in p) and "innerRadiusMm" in p:
        geo = Geometry.from_dis(p, fallback_id=path.stem)
        return [Calibration(id=geo.id, disc=p.get("displayName", ""), geometry=geo,
                            media="cd-r" if geo.linear_velocity_mm_s is not None else "dvd-r",
                            note=p.get("description", f"imported from {path.name}"), origin=str(path))]
    raise ValueError(f"{path.name}: not a DiscImageStudio preset, project or disc-probe calibration")


# ---- choosing ------------------------------------------------------------------------------------

@dataclass
class Selection:
    calibration: Optional[Calibration]
    rule: int = 0                  # 1-5 as in the module docstring; 0 = nothing found; -1 = chosen by the user
    match: str = ""                # this burner / another burner / no burner in particular
    reason: str = ""
    warnings: list = field(default_factory=list)
    candidates: list = field(default_factory=list)   # every calibration for this disc code


PACK_WARNING = ("The disc code (MID) and the burner do not identify the pack or verify its spiral. Check that the disc "
                "comes from the pack this calibration was made for.")


def choose(mid, media, recorder, entries=None):
    """The automatic choice for a disc code `mid` of kind `media` in the burner `recorder` ('VENDOR PRODUCT')."""
    entries = load_all() if entries is None else entries
    if not mid:
        return Selection(None, reason="The disc code (MID) is not known, so no calibration can be chosen automatically.")
    table = [c for c in entries if c.source != "disc-probe" and c.for_disc(mid, media)]
    probes = [c for c in entries if c.source == "disc-probe" and c.for_disc(mid, media)]
    candidates = table + probes
    preferred = next((c for c in table if c.preferred), None)
    mine = next((c for c in table if c.proven_with(recorder)), None)
    probe_here = next((c for c in probes if recorder and norm(c.measured_with) == norm(recorder)), None)

    def table_match(c):
        if c.proven_with(recorder):
            return "this burner"
        return "another burner" if c.recorders else "no burner in particular"

    if preferred:
        sel = Selection(preferred, 1, table_match(preferred), "Preferred calibration for this disc code.")
    elif mine:
        sel = Selection(mine, 2, "this burner", "Calibration proven with this burner for this disc code.")
    elif probe_here:
        sel = Selection(probe_here, 3, "this burner", "disc-probe measurement made with this burner.")
    elif table:
        sel = Selection(table[0], 4, table_match(table[0]), "Calibration for this disc code.")
    elif probes:
        sel = Selection(probes[0], 5, "another burner", "disc-probe measurement made with another burner.")
    else:
        return Selection(None, reason=f"No calibration is recorded for disc code {mid}"
                                      f"{' (' + media.upper() + ')' if media else ''}. Import or select one manually.",
                         candidates=[])
    sel.candidates = candidates
    sel.warnings.append(PACK_WARNING)
    if sel.match == "another burner":
        who = sel.calibration.measured_with or ", ".join(sel.calibration.recorders)
        sel.warnings.append(f"Proven with another burner ({who}), not with this one. The spiral belongs to the disc and "
                            "this usually works, but it is not verified.")
    if sel.calibration.geometry is None:
        sel.warnings.append(f"The geometry of {sel.calibration.id} is not available in this installation.")
    span = sel.calibration.measurement.get("measured_span_mm") if sel.calibration.measurement else None
    if span and span[1] < 56.5:
        sel.warnings.append(f"The spiral was measured only up to {span[1]} mm; beyond that it is extrapolated.")
    return sel


def manual(cal, mid=None, media=None):
    """The user's own choice, with what it does not prove."""
    sel = Selection(cal, -1, "", "Chosen manually.")
    if cal is None:
        return sel
    sel.warnings.append(PACK_WARNING)
    if mid and not cal.for_disc(mid, None):
        sel.warnings.append(f"{cal.id} is not recorded for disc code {mid}. An image computed with it can only be burned "
                            "on discs whose code the calibration lists; add the code to the calibration if it belongs.")
    if media and cal.media != media:
        sel.warnings.append(f"{cal.id} is a calibration for {cal.media.upper()}, the disc is a {media.upper()}.")
    if cal.geometry is None:
        sel.warnings.append(f"The geometry of {cal.id} is not available in this installation.")
    return sel
