"""Computed jobs: the image, its sidecar and the checks that decide whether it may be burned (docs/JOB_FORMAT.md)."""
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from . import hardware

FORMAT = "discimagerealholo-job"
VERSION = 1
MODES = ("hologram", "classic", "lenticular", "color", "mixed")
SECTOR = 2048
OK, WARN, BLOCK = "ok", "warn", "block"


class JobError(Exception):
    pass


@dataclass
class Job:
    iso: Path
    sidecar: Path
    mode: str
    effect: str = ""
    engine: str = ""
    name: str = ""
    created: str = ""
    media: str = "dvd-r"
    media_ids: list = field(default_factory=list)
    calibration: str = ""
    geometry: dict = field(default_factory=dict)
    size_bytes: Optional[int] = None
    sha256: Optional[str] = None
    trial: bool = False
    previews: dict = field(default_factory=dict)     # name -> absolute Path (existing files only)
    placement: dict = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)
    legacy: bool = False
    description: str = ""
    raw: dict = field(default_factory=dict)

    @property
    def total_sectors(self):
        return int(self.geometry.get("total_sectors", 0) or 0)

    @property
    def image_sectors(self):
        """Sectors in the image: the whole disc, or (holograms) up to a little past the content, from LBA 0."""
        n = self.raw.get("image_sectors") or self.raw.get("sectors")
        try:
            return int(n) if n else self.total_sectors
        except (TypeError, ValueError):
            return self.total_sectors

    @property
    def expected_bytes(self):
        return self.image_sectors * SECTOR

    @property
    def actual_bytes(self):
        try:
            return self.iso.stat().st_size
        except OSError:
            return None

    @property
    def title(self):
        return self.name or self.iso.stem


def sidecar_for(path):
    """(iso, sidecar) for a path to either of them."""
    path = Path(path)
    if path.name.lower().endswith(".iso.json"):
        return path.with_name(path.name[:-5]), path
    if path.suffix.lower() == ".iso":
        return path, path.with_name(path.name + ".json")
    raise JobError(f"{path.name} is neither a disc image (.iso) nor its description (.iso.json).")


def load(path):
    """The Job for an .iso or its .iso.json. Raises JobError when there is no readable sidecar."""
    iso, side = sidecar_for(path)
    if not side.is_file():
        raise JobError(f"{iso.name} has no description file ({side.name}). Without it there is no way to know which "
                       "disc, calibration and checksum the image was computed for, so it cannot be burned.")
    try:
        data = json.loads(side.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        raise JobError(f"{side.name} cannot be read: {e}") from e
    if not isinstance(data, dict):
        raise JobError(f"{side.name} is not a job description.")
    app = data.get("app_job")
    legacy = app is None
    if legacy:
        kind = str(data.get("kind", ""))
        if not kind.lower().startswith("realholo"):
            raise JobError(f"{side.name} was not written by DiscImageRealHolo or its hologram engine.")
        app = {"mode": "hologram", "engine": "realholo", "effect": data.get("target_kind") or data.get("method", ""),
               "created": data.get("created", ""), "name": iso.stem}
    elif app.get("format") != FORMAT:
        raise JobError(f"{side.name}: unknown format {app.get('format')!r}.")
    elif int(app.get("version", 0)) > VERSION:
        raise JobError(f"{side.name} was written by a newer version of DiscImageRealHolo (job format "
                       f"{app.get('version')}).")
    mode = app.get("mode", "")
    if mode not in MODES:
        raise JobError(f"{side.name}: unknown mode {mode!r}.")
    ids = data.get("media_ids") or []
    if isinstance(ids, str):
        ids = [ids]
    geometry = data.get("geometry") or {}
    previews = {}
    for key, rel in (data.get("previews") or {}).items():
        p = (side.parent / rel) if rel else None
        if p is not None and p.is_file():
            previews[key] = p
    if legacy:
        for key, fname in (("setup", "setup.png"), ("target", "target_views.png")):
            p = side.parent / fname
            if p.is_file():
                previews[key] = p
    sha = data.get("sha256")
    return Job(iso=iso, sidecar=side, mode=mode, effect=app.get("effect", ""), engine=app.get("engine", ""),
               name=app.get("name", "") or iso.stem, created=app.get("created", "") or data.get("created", ""),
               media=data.get("media") or "dvd-r", media_ids=[str(x) for x in ids],
               calibration=data.get("calibration") or geometry.get("id", ""), geometry=geometry,
               size_bytes=data.get("size_bytes"), sha256=sha.lower() if isinstance(sha, str) else None,
               trial=bool(data.get("trial_sha256")) and not sha, previews=previews,
               placement=data.get("placement") or {}, parameters=data.get("parameters") or {}, legacy=legacy,
               description=data.get("target_text") or data.get("kind") or "", raw=data)


def sha256_file(path, progress=None, cancelled=None, chunk=16 << 20):
    """Hex SHA-256 of a file. progress(done_bytes, total_bytes); cancelled() -> True stops it (returns None)."""
    total = os.path.getsize(path)
    h = hashlib.sha256()
    done = 0
    with open(path, "rb", buffering=0) as f:
        while True:
            if cancelled and cancelled():
                return None
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
            done += len(block)
            if progress:
                progress(done, total)
    return h.hexdigest()


def write_sidecar(path, data):
    """Write a sidecar atomically (it marks the job as finished, so it must never be half written)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# ---- burn validation (JOB_FORMAT.md section 3) --------------------------------------------------------

@dataclass
class Check:
    name: str
    level: str          # ok / warn / block / pending
    message: str


def check_job(job, hashed=None):
    """Checks that depend only on the files. `hashed` is the SHA-256 computed for job.iso, if already known."""
    out = []
    if job.trial or not job.sha256:
        out.append(Check("Checksum recorded", BLOCK, "The description has no image checksum (an engine trial run): it "
                                                       "cannot be burned."))
    else:
        out.append(Check("Checksum recorded", OK, job.sha256[:16] + "..."))
    actual = job.actual_bytes
    if actual is None:
        out.append(Check("Image present", BLOCK, f"{job.iso.name} is missing."))
        return out
    problems = []
    if not job.total_sectors:
        problems.append("the description has no disc geometry")
    elif job.image_sectors > job.total_sectors:
        problems.append(f"the description records {job.image_sectors} sectors; the disc geometry holds "
                        f"{job.total_sectors}")
    elif actual != job.expected_bytes:
        problems.append(f"the image has {actual} bytes; the description needs {job.expected_bytes}")
    if job.size_bytes is not None and actual != job.size_bytes:
        problems.append(f"the description records {job.size_bytes} bytes")
    if job.media == "cd-r":
        if job.mode != "classic" or job.raw.get("cd_format") != "mode1-2048":
            problems.append("CD-R requires a Classic cooked Mode 1 job")
        if actual <= 0 or actual % SECTOR:
            problems.append("the image must contain complete Mode 1 sectors")
    elif actual % (SECTOR * 16):
        problems.append("the image is not a whole number of ECC blocks")
    out.append(Check("Image size", BLOCK if problems else OK,
                     "; ".join(problems).capitalize() + "." if problems else f"{actual // SECTOR} sectors."))
    if hashed is None:
        out.append(Check("Image checksum", "pending", "Not verified yet."))
    elif job.sha256 and hashed.lower() == job.sha256:
        out.append(Check("Image checksum", OK, "The image is the one that was computed."))
    else:
        out.append(Check("Image checksum", BLOCK, "The image differs from the one that was computed (SHA-256 "
                                                    f"{hashed[:16]}...). It may be damaged or replaced."))
    return out


def check_hardware(job, report, recorder, speed=None, calibration=None):
    """Checks that depend on the recorder and the disc in it (hardware.Recorder from a fresh probe)."""
    out = []
    machine = hardware.assess_report(report) if report is not None else None
    if machine is None:
        out.append(Check("Recorder", "pending", "The drives have not been inspected yet."))
        return out
    if machine.level == BLOCK:
        out.append(Check("Recorder", BLOCK, machine.message))
        return out
    if recorder is None:
        out.append(Check("Recorder", BLOCK, "Select a recorder."))
        return out
    if recorder.error:
        out.append(Check("Recorder", BLOCK, f"{recorder.display} does not answer: {recorder.error.message}"))
        return out
    out.append(Check("Recorder", OK, recorder.display))
    if job.media not in hardware.WRITABLE_MEDIA or job.mode not in hardware.WRITABLE_MEDIA[job.media]:
        out.append(Check("Disc", BLOCK, f"{job.mode.capitalize()} images cannot be written to "
                                        f"{hardware.kind_label(job.media)} by this application."))
        return out
    if not recorder.can_write(job.media):
        out.append(Check("Disc", BLOCK, f"{recorder.name} does not list {hardware.kind_label(job.media)} writing."))
        return out
    state = hardware.assess_medium(recorder, job.media, job.image_sectors or None)
    if state.level == BLOCK:
        out.append(Check("Disc", BLOCK, state.message + (f" ({state.detail})" if state.detail else "")))
        return out
    m = recorder.medium
    out.append(Check("Disc", OK, f"Blank {m.label}, {m.free_sectors} free sectors."))
    if m.total_sectors and job.total_sectors and m.total_sectors != job.total_sectors:
        out.append(Check("Disc capacity", WARN, f"The disc has {m.total_sectors} sectors, the calibration "
                                                f"{job.total_sectors}: it is probably not the disc the image was "
                                                "computed for."))
    mid = m.mid
    if not mid:
        out.append(Check("Disc code", WARN, "The disc's manufacturer code (MID) could not be read, so it cannot be "
                                            "compared with the calibration."))
    elif not job.media_ids:
        out.append(Check("Disc code", WARN, f"Disc code {mid}; the image is not tied to a disc code."))
    elif hardware_norm(mid) in {hardware_norm(x) for x in job.media_ids}:
        out.append(Check("Disc code", OK, f"{mid} matches the calibration."))
    else:
        out.append(Check("Disc code", BLOCK, f"The disc is {mid}; the image was computed for "
                                             f"{', '.join(job.media_ids)}. Insert a disc of that kind."))
    if calibration is None:
        out.append(Check("Calibration", WARN, f"Calibration {job.calibration or '(none)'} is not in this "
                                              "installation's table; it cannot be told which burners it was proven with."))
    elif calibration.proven_with(recorder.name) or hardware_norm(calibration.measured_with) == hardware_norm(recorder.name):
        out.append(Check("Calibration", OK, f"{calibration.id} was proven with this burner."))
    else:
        who = ", ".join(calibration.recorders) or calibration.measured_with or "no burner in particular"
        out.append(Check("Calibration", WARN, f"{calibration.id} was proven with {who}, not with {recorder.name}."))
    speeds = m.speeds_for()
    if speed is None:
        out.append(Check("Write speed", BLOCK, "Choose a write speed." if speeds else
                         "The drive offers no write speed for this disc."))
    elif not any(s.sectors_per_second == speed for s in speeds):
        out.append(Check("Write speed", BLOCK, f"{speed} sectors/s is not offered by the drive for this disc."))
    else:
        out.append(Check("Write speed", OK, hardware.Speed(speed).label(job.media)))
    return out


def hardware_norm(text):
    return " ".join(str(text or "").split()).upper()


def verdict(checks):
    """block if any check blocks or is still pending, else warn if any warns, else ok."""
    levels = {c.level for c in checks}
    if BLOCK in levels or "pending" in levels:
        return BLOCK
    return WARN if WARN in levels else OK
