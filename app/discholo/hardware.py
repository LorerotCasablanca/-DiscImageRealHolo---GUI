"""Optical drives and the disc in them, as reported by engine/scripts/drive_status.ps1 (Windows IMAPI2, read-only).

The probe runs in its own PowerShell process with a time limit: a drive that does not answer can block IMAPI2 calls
indefinitely, and only a separate process can be given up on. Its stderr names each step before it runs, so a probe
that timed out still says which call did not return.
"""
import json
import subprocess
import time
from dataclasses import dataclass, field
from typing import Optional

from . import paths

DVD_1X = 676.37        # 2048-byte sectors per second at DVD 1x (1385 kB/s)
CD_1X = 75.0           # 2048-byte sectors per second at CD 1x (150 KiB/s)

# MMC profiles (Get Configuration) -> (kind, label)
PROFILES = {
    0x08: ("cd-rom", "CD-ROM"), 0x09: ("cd-r", "CD-R"), 0x0A: ("cd-rw", "CD-RW"), 0x10: ("dvd-rom", "DVD-ROM"),
    0x11: ("dvd-r", "DVD-R"), 0x12: ("dvd-ram", "DVD-RAM"), 0x13: ("dvd-rw", "DVD-RW"), 0x14: ("dvd-rw", "DVD-RW"),
    0x15: ("dvd-r-dl", "DVD-R DL"), 0x16: ("dvd-r-dl", "DVD-R DL"), 0x1A: ("dvd+rw", "DVD+RW"),
    0x1B: ("dvd+r", "DVD+R"), 0x2A: ("dvd+rw-dl", "DVD+RW DL"), 0x2B: ("dvd+r-dl", "DVD+R DL"),
    0x40: ("bd-rom", "BD-ROM"), 0x41: ("bd-r", "BD-R"), 0x42: ("bd-r", "BD-R"), 0x43: ("bd-re", "BD-RE"),
}
# IMAPI_MEDIA_PHYSICAL_TYPE -> (kind, label)
PHYSICAL_TYPES = {
    1: ("cd-rom", "CD-ROM"), 2: ("cd-r", "CD-R"), 3: ("cd-rw", "CD-RW"), 4: ("dvd-rom", "DVD-ROM"),
    5: ("dvd-ram", "DVD-RAM"), 6: ("dvd+r", "DVD+R"), 7: ("dvd+rw", "DVD+RW"), 8: ("dvd+r-dl", "DVD+R DL"),
    9: ("dvd-r", "DVD-R"), 10: ("dvd-rw", "DVD-RW"), 11: ("dvd-r-dl", "DVD-R DL"), 12: ("disk", "random-access disk"),
    13: ("dvd+rw-dl", "DVD+RW DL"), 17: ("bd-rom", "BD-ROM"), 18: ("bd-r", "BD-R"), 19: ("bd-re", "BD-RE"),
}
LABELS = {kind: label for kind, label in list(PROFILES.values()) + list(PHYSICAL_TYPES.values())}

# what this application writes, and which modes each medium supports
WRITABLE_MEDIA = {"dvd-r": ("hologram", "classic", "lenticular", "color", "mixed"), "cd-r": ("classic",)}

STATUS_BLANK = 0x2
STATUS_APPENDABLE = 0x4
STATUS_FINALIZED = 0x4000
STATUS_UNSUPPORTED = 0x8000

# IMAPI2 recorder errors (imapi2error.h) worth telling apart
HRESULTS = {
    "0xC0AA0202": ("no-media", "There is no disc in the drive."),
    "0xC0AA0203": ("incompatible", "The drive reports the disc as incompatible."),
    "0xC0AA0204": ("upside-down", "The disc is upside down."),
    "0xC0AA0205": ("becoming-ready", "The drive is still getting ready (spinning up). Try again in a few seconds."),
    "0xC0AA0206": ("busy", "The disc is being formatted."),
    "0xC0AA0207": ("busy", "The drive is busy with another operation."),
    "0xC0AA0209": ("write-protected", "The disc is write-protected."),
    "0xC0AA0210": ("busy", "Another application has exclusive access to the drive."),
}


def kind_label(kind):
    return LABELS.get(kind, kind or "unknown disc")


@dataclass
class Speed:
    sectors_per_second: int
    pure_cav: bool = False

    def times(self, kind):
        base = CD_1X if (kind or "").startswith("cd") else DVD_1X
        return self.sectors_per_second / base

    def label(self, kind):
        return f"{self.times(kind):.1f}x ({self.sectors_per_second} sectors/s{', CAV' if self.pure_cav else ''})"


@dataclass
class ProbeError:
    field: str
    hresult: str
    message: str

    @property
    def _key(self):
        h = (self.hresult or "").strip()
        return "0x" + h[2:].upper() if h.lower().startswith("0x") else h.upper()

    @property
    def code(self):
        return HRESULTS.get(self._key, (None, None))[0]

    @property
    def explanation(self):
        return HRESULTS.get(self._key, (None, self.message))[1]


@dataclass
class Medium:
    present: Optional[bool] = None
    profiles: list = field(default_factory=list)
    physical_type: Optional[int] = None
    status: Optional[int] = None
    physically_blank: Optional[bool] = None
    free_sectors: Optional[int] = None
    total_sectors: Optional[int] = None
    next_writable: Optional[int] = None
    supported: Optional[bool] = None
    speeds: list = field(default_factory=list)
    mid: Optional[str] = None
    mid_detail: Optional[str] = None

    @property
    def kind(self):
        """The kind of disc: the physical media type, else the first known current profile."""
        if self.physical_type in PHYSICAL_TYPES:
            return PHYSICAL_TYPES[self.physical_type][0]
        for p in self.profiles:
            if p in PROFILES:
                return PROFILES[p][0]
        return None

    @property
    def label(self):
        return kind_label(self.kind)

    @property
    def blank(self):
        if self.status is None or self.physically_blank is None:
            return None
        return bool(self.status & STATUS_BLANK) and bool(self.physically_blank) and (self.next_writable or 0) == 0

    def speeds_for(self):
        return sorted((s for s in self.speeds if s.sectors_per_second > 0), key=lambda s: s.sectors_per_second)


@dataclass
class Recorder:
    id: str
    vendor: str = ""
    product: str = ""
    revision: str = ""
    volumes: list = field(default_factory=list)
    supported_profiles: list = field(default_factory=list)
    medium: Optional[Medium] = None
    error: Optional[ProbeError] = None
    errors: list = field(default_factory=list)

    @property
    def name(self):
        """'VENDOR PRODUCT', the form the calibration table uses for burners."""
        return " ".join(x for x in (self.vendor, self.product) if x)

    @property
    def display(self):
        letters = ", ".join(v.rstrip("\\") for v in self.volumes)
        rev = f" (firmware {self.revision})" if self.revision else ""
        return f"{self.name or 'Unknown recorder'}{rev}" + (f" [{letters}]" if letters else "")

    def can_write(self, kind):
        wanted = {"dvd-r": 0x11, "cd-r": 0x09}.get(kind)
        return wanted is None or not self.supported_profiles or wanted in self.supported_profiles


@dataclass
class DriveReport:
    recorders: list = field(default_factory=list)
    supported_environment: Optional[bool] = None
    error: Optional[ProbeError] = None
    timed_out: bool = False
    failed: Optional[str] = None
    last_step: str = ""
    seconds: float = 0.0
    time: str = ""

    def recorder(self, recorder_id):
        return next((r for r in self.recorders if r.id == recorder_id), None)


def _error(d):
    if not d:
        return None
    return ProbeError(d.get("Field", ""), d.get("HResult", ""), d.get("Message", ""))


def parse_report(data):
    """A DriveReport from drive_status.ps1's JSON document."""
    rep = DriveReport(supported_environment=data.get("SupportedEnvironment"), error=_error(data.get("Error")),
                      time=data.get("Time", ""))
    recs = data.get("Recorders") or []
    if isinstance(recs, dict):
        recs = [recs]
    for r in recs:
        m = r.get("Medium")
        medium = None
        if m:
            speeds = m.get("Speeds") or []
            if isinstance(speeds, dict):
                speeds = [speeds]
            profiles = m.get("Profiles") or []
            medium = Medium(present=m.get("Present"), profiles=[int(p) for p in (profiles if isinstance(profiles, list) else [profiles])],
                            physical_type=m.get("PhysicalMediaType"), status=m.get("Status"),
                            physically_blank=m.get("PhysicallyBlank"), free_sectors=m.get("FreeSectors"),
                            total_sectors=m.get("TotalSectors"), next_writable=m.get("NextWritable"),
                            supported=m.get("Supported"),
                            speeds=[Speed(int(s.get("SectorsPerSecond", 0)), bool(s.get("PureCav"))) for s in speeds],
                            mid=(m.get("Mid") or None), mid_detail=m.get("MidDetail"))
        errors = r.get("Errors") or []
        if isinstance(errors, dict):
            errors = [errors]
        vols = r.get("Volumes") or []
        sup = r.get("SupportedProfiles") or []
        rep.recorders.append(Recorder(id=r.get("Id", ""), vendor=(r.get("Vendor") or "").strip(),
                                      product=(r.get("Product") or "").strip(), revision=(r.get("Revision") or "").strip(),
                                      volumes=vols if isinstance(vols, list) else [vols],
                                      supported_profiles=[int(p) for p in (sup if isinstance(sup, list) else [sup])],
                                      medium=medium, error=_error(r.get("Error")),
                                      errors=[_error(e) for e in errors]))
    return rep


def probe(timeout=45.0):
    """Run drive_status.ps1 and return a DriveReport; never raises for hardware trouble (see timed_out / failed)."""
    script = paths.engine_script("scripts", "drive_status.ps1")
    start = time.monotonic()
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.Popen(paths.powershell_command(script), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                stdin=subprocess.DEVNULL, creationflags=flags)
    except OSError as e:
        return DriveReport(failed=f"Could not start PowerShell: {e}")
    try:
        out, err = proc.communicate(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        _kill_tree(proc.pid)
        out, err = proc.communicate()
        timed_out = True
    seconds = time.monotonic() - start
    err_text = err.decode("utf-8", "replace")
    steps = [line[6:].strip() for line in err_text.splitlines() if line.startswith("step: ")]
    last = steps[-1] if steps else ""
    if timed_out:
        return DriveReport(timed_out=True, last_step=last, seconds=seconds,
                           failed=f"The optical drive did not answer within {timeout:.0f} s (stopped at: {last or 'start'}).")
    text = out.decode("utf-8", "replace").strip()
    line = next((x for x in reversed(text.splitlines()) if x.lstrip().startswith("{")), "")
    if not line:
        other = [x for x in err_text.splitlines() if not x.startswith("step: ")]
        return DriveReport(failed="The drive probe gave no report. " + " ".join(other[:3]).strip(), last_step=last,
                           seconds=seconds)
    try:
        rep = parse_report(json.loads(line))
    except (ValueError, TypeError) as e:
        return DriveReport(failed=f"The drive probe report could not be read: {e}", last_step=last, seconds=seconds)
    rep.last_step = last
    rep.seconds = seconds
    return rep


def _kill_tree(pid):
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, creationflags=flags)


# ---- what the user is told -------------------------------------------------------------------------

OK, WARN, BLOCK = "ok", "warn", "block"


@dataclass
class DriveState:
    code: str          # no-recorder, comm-error, no-media, busy, unsupported-media, not-blank, no-room, ready, ...
    level: str         # ok / warn / block
    message: str
    detail: str = ""


def assess_report(report):
    """The machine-level state: is there a recorder at all, and did the probe work."""
    if report.timed_out or report.failed:
        return DriveState("comm-error", BLOCK, report.failed or "The drive probe failed.",
                          "Unplug and reconnect the drive (USB drives), wait until it stops spinning, then refresh.")
    if report.error:
        return DriveState("comm-error", BLOCK,
                          f"The Windows recorder scan (IMAPI2) failed: {report.error.message}",
                          f"{report.error.field}: {report.error.hresult}")
    if report.supported_environment is False:
        return DriveState("no-recorder", BLOCK, "Windows reports no environment for disc burning (IMAPI2).")
    if not report.recorders:
        return DriveState("no-recorder", BLOCK, "No optical recorder was found. Connect a DVD recorder and refresh.")
    return DriveState("ok", OK, f"{len(report.recorders)} recorder(s) found.")


def assess_medium(recorder, media=None, sectors_needed=None):
    """The state of one recorder and its disc, for writing `media` (dvd-r, cd-r) when given."""
    if recorder is None:
        return DriveState("no-recorder", BLOCK, "No recorder selected.")
    if recorder.error:
        return DriveState("comm-error", BLOCK, f"The recorder does not answer: {recorder.error.message}",
                          f"{recorder.error.field}: {recorder.error.hresult}")
    m = recorder.medium
    if m is None:
        return DriveState("comm-error", BLOCK, "The disc could not be inspected.")
    busy = next((e for e in recorder.errors if e and e.code in ("becoming-ready", "busy")), None)
    if busy:
        return DriveState("busy", BLOCK, busy.explanation, f"{busy.field}: {busy.hresult}")
    if m.present is False:
        return DriveState("no-media", BLOCK, "There is no disc in the drive.")
    kind = m.kind
    if kind is None:
        hard = next((e for e in recorder.errors if e and e.field == "PhysicalMediaType"), None)
        if hard:
            return DriveState("comm-error", BLOCK, f"The disc type could not be read: {hard.explanation}",
                              f"{hard.field}: {hard.hresult}")
        return DriveState("unknown-media", BLOCK, "The drive does not report the type of the disc.")
    if kind not in WRITABLE_MEDIA:
        return DriveState("unsupported-media", BLOCK,
                          f"The disc is a {kind_label(kind)}. This application writes DVD-R (all modes) and CD-R "
                          "(Classic Images only).")
    if media and kind != media:
        return DriveState("wrong-media", BLOCK, f"The disc is a {kind_label(kind)}, the image is for a {kind_label(media)}.")
    if m.status is not None and m.status & STATUS_UNSUPPORTED:
        return DriveState("unsupported-media", BLOCK, f"The recorder cannot write this {kind_label(kind)}.",
                          f"media status 0x{m.status:X}")
    if m.blank is False:
        return DriveState("not-blank", BLOCK, f"The {kind_label(kind)} is not blank. It is write-once: use a new disc.")
    if m.blank is None:
        return DriveState("unknown-blank", BLOCK, "It could not be read whether the disc is blank.")
    if sectors_needed and m.free_sectors is not None and m.free_sectors < sectors_needed:
        return DriveState("no-room", BLOCK, f"The disc has {m.free_sectors} free sectors; the image needs {sectors_needed}.")
    if not m.speeds_for():
        return DriveState("no-speeds", WARN, "The drive does not list write speeds for this disc.")
    if not m.mid:
        return DriveState("no-mid", WARN, f"Blank {kind_label(kind)}, but its manufacturer code (MID) could not be read.",
                          m.mid_detail or "")
    return DriveState("ready", OK, f"Blank {kind_label(kind)}, code {m.mid}.")
