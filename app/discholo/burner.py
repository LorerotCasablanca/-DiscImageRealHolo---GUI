"""The burn backend: engine/scripts/burn_iso.ps1 (Windows IMAPI2, settings as in DiscImageStudio 1.4.0).

The script does everything that touches the drive; this module builds its command lines and reads what it reports.
A preflight run (no -Burn) inspects the recorder and the disc and hashes the image, writing nothing. A burn run repeats
the preflight and then makes one write attempt, which cannot be interrupted without ruining a write-once disc.

What the script leaves in its log folder:
  preflight.json     the drive, the disc, the offered speeds, the hash and the problems found
  burn-attempt.json  written just before the write: a folder records one attempt at most
  progress.log       tab-separated rows (also printed): time, seconds, message
  burn-result.json   after a write that IMAPI2 reported as successful
  failure.json       after a write that failed
"""
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import paths

# IMAPI_FORMAT2_DATA_WRITE_ACTION
ACTIONS = {0: "Validating the disc", 1: "Formatting the disc", 2: "Initializing the drive", 3: "Calibrating the laser power",
           4: "Writing", 5: "Closing the disc", 6: "Completed", 7: "Verifying"}

BURN_MEDIA = ("dvd-r", "cd-r")

# A write's share of the whole burn, and where the bar stands in the steps after it: a 4x DVD-R spent 886 s writing
# and 46 s closing and verifying the disc. IMAPI2 counts LastWrittenLba - StartLba, one sector short of the image.
WRITE_SHARE = 0.95
AFTER_WRITE = {5: 0.96, 7: 0.98, 6: 0.99}
SUCCESS = "WRITE RETURNED SUCCESS"


def script():
    return paths.engine_script("scripts", "burn_iso.ps1")


def new_log_dir(job_iso):
    base = paths.logs_dir() / "burns"
    base.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^\w.-]+", "_", Path(job_iso).stem)[:60]
    path = base / f"{time.strftime('%Y%m%d-%H%M%S')}-{stem}"
    n = 1
    while path.exists():
        n += 1
        path = base / f"{time.strftime('%Y%m%d-%H%M%S')}-{stem}-{n}"
    return path


def command(iso, sha256, media, log_dir, recorder_id=None, sectors_per_second=0, burn=False, authorization=""):
    """The command line for a preflight (burn=False) or the one write attempt (burn=True)."""
    if media not in BURN_MEDIA:
        raise ValueError(f"{media} cannot be burned by this application yet.")
    args = ["-Iso", str(iso), "-ExpectedSha256", sha256.upper(), "-Media", media, "-LogDir", str(log_dir)]
    if recorder_id:
        args += ["-RecorderId", recorder_id]
    if sectors_per_second:
        args += ["-SectorsPerSecond", str(int(sectors_per_second))]
    if burn:
        if not authorization.strip():
            raise ValueError("A burn needs an authorization text.")
        args += ["-Burn", "-Authorization", authorization]
    return paths.powershell_command(script(), args)


@dataclass
class ProgressRow:
    time: str
    seconds: float
    message: str
    action: Optional[int] = None
    written: Optional[int] = None
    total: Optional[int] = None

    @property
    def fraction(self):
        if self.written is not None and self.total:
            return self.written / self.total
        return None

    @property
    def stage(self):
        if self.action is not None:
            return ACTIONS.get(self.action, f"Action {self.action}")
        return self.message

    @property
    def burn_fraction(self):
        """How far the whole burn is (0..1): writing fills WRITE_SHARE, closing and verifying the rest, and the
        script's success line is 1. None for rows that say nothing about it."""
        if self.action is None:
            return 1.0 if self.message.startswith(SUCCESS) else None
        if self.action == 4:
            return WRITE_SHARE * min(1.0, self.fraction or 0.0)
        if self.action in AFTER_WRITE:
            return AFTER_WRITE[self.action]
        return 0.0


_ROW = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d)\t([\d.]+)\t(.*)$")
_ACTION = re.compile(r"^action=(\d+)\twritten=(\d+)/(\d+)")


def parse_row(line):
    """A ProgressRow for a progress.log row (as printed by the script), else None."""
    m = _ROW.match(line.rstrip("\r\n"))
    if not m:
        return None
    row = ProgressRow(m.group(1), float(m.group(2)), m.group(3))
    a = _ACTION.match(row.message)
    if a:
        row.action, row.written, row.total = int(a.group(1)), int(a.group(2)), int(a.group(3))
    return row


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


@dataclass
class Outcome:
    state: str            # preflight-ok / preflight-failed / burned / failed / unknown
    message: str
    preflight: Optional[dict] = None
    result: Optional[dict] = None


def outcome(log_dir, exit_code, burn):
    """What happened, from the files the script left in log_dir and its exit code."""
    log_dir = Path(log_dir)
    pre = read_json(log_dir / "preflight.json")
    problems = list((pre or {}).get("problems") or [])
    if not burn:
        if pre is None:
            return Outcome("preflight-failed", "The preflight did not complete; see the log.", pre)
        if problems or exit_code:
            return Outcome("preflight-failed", "Preflight failed: " + "; ".join(problems or ["see the log"]), pre)
        return Outcome("preflight-ok", "Preflight passed. Nothing was written.", pre)
    res = read_json(log_dir / "burn-result.json")
    if res is not None:
        secs = ((res.get("result") or {}).get("ElapsedSeconds") or 0)
        return Outcome("burned", f"IMAPI2 reported a successful write and closed the disc in {secs:.0f} s. The optical "
                                 "result has not been verified: look at the disc under the intended light.", pre, res)
    fail = read_json(log_dir / "failure.json")
    if fail is not None:
        r = fail.get("result") or {}
        stage, action = r.get("Stage"), r.get("LastAction")
        phase = ACTIONS.get(action) if stage == "write" and isinstance(action, int) else None
        context = f"last IMAPI2 phase: {phase}" if phase else f"stage '{stage}'"
        hresult = r.get("HResult")
        code = f" [0x{hresult & 0xFFFFFFFF:08X}]" if isinstance(hresult, int) else ""
        return Outcome("failed", f"The burn failed ({context}){code}: {r.get('Error')}", pre, fail)
    if not (log_dir / "burn-attempt.json").is_file():
        msg = "Nothing was written: " + ("; ".join(problems) if problems else "the script stopped before writing.")
        return Outcome("preflight-failed", msg, pre)
    return Outcome("unknown", "The write attempt ended without a result file. The disc is probably unusable; see the log.",
                   pre)
