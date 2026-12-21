import hashlib
import json

import pytest
from conftest import drive_json

from discholo import burner, calibration, hardware, jobs

SECTORS = 32


def make_job(tmp_path, **extra):
    iso = tmp_path / "j.iso"
    data = bytes(range(256)) * (SECTORS * 8)
    iso.write_bytes(data)
    side = {"app_job": {"format": jobs.FORMAT, "version": 1, "mode": "hologram", "effect": "window",
                        "engine": "realholo", "name": "j"},
            "media": "dvd-r", "media_ids": ["MCC 03RG20"], "calibration": "c",
            "geometry": {"id": "c", "total_sectors": SECTORS}, "size_bytes": SECTORS * 2048,
            "sha256": hashlib.sha256(data).hexdigest()}
    side.update(extra)
    jobs.write_sidecar(tmp_path / "j.iso.json", side)
    return iso, side["sha256"]


def test_iso_without_sidecar_is_refused(tmp_path):
    (tmp_path / "x.iso").write_bytes(b"\0" * 2048)
    with pytest.raises(jobs.JobError, match="no description"):
        jobs.load(tmp_path / "x.iso")


def test_legacy_hologram_sidecar(tmp_path):
    (tmp_path / "old.iso").write_bytes(b"")
    (tmp_path / "old.iso.json").write_text(json.dumps({
        "kind": "realholo laser hologram", "geometry": {"id": "verbatim-dvd-r-azo-43533", "total_sectors": 2297888},
        "media_ids": "MCC 03RG20", "sha256": "AB" * 32, "method": "wire"}))
    job = jobs.load(tmp_path / "old.iso.json")
    assert (job.mode, job.engine, job.media, job.legacy) == ("hologram", "realholo", "dvd-r", True)
    assert job.media_ids == ["MCC 03RG20"] and job.calibration == "verbatim-dvd-r-azo-43533"


def test_file_checks(tmp_path):
    iso, sha = make_job(tmp_path)
    job = jobs.load(iso)
    assert jobs.sha256_file(iso) == sha
    assert jobs.verdict(jobs.check_job(job, sha)) == "ok"
    assert jobs.verdict(jobs.check_job(job)) == "block"                 # not hashed yet
    assert jobs.verdict(jobs.check_job(job, "0" * 64)) == "block"
    iso.write_bytes(iso.read_bytes()[:-2048])
    assert any(c.name == "Image size" and c.level == "block" for c in jobs.check_job(job, sha))


def test_trial_run_is_not_burnable(tmp_path):
    iso, _ = make_job(tmp_path, sha256=None, trial_sha256="ab" * 32)
    job = jobs.load(iso)
    assert job.trial and jobs.check_job(job, "ab" * 32)[0].level == "block"


def test_image_shorter_than_the_disc(tmp_path):
    iso, sha = make_job(tmp_path, geometry={"id": "c", "total_sectors": 2297888}, image_sectors=SECTORS)
    assert jobs.verdict(jobs.check_job(jobs.load(iso), sha)) == "ok"
    iso, sha = make_job(tmp_path, geometry={"id": "c", "total_sectors": 16}, image_sectors=SECTORS)
    assert any(c.name == "Image size" and c.level == "block" for c in jobs.check_job(jobs.load(iso), sha))


@pytest.mark.parametrize("mode", ["hologram", "mixed"])
def test_hardware_checks(tmp_path, mode):
    iso, _ = make_job(tmp_path, app_job={"format": jobs.FORMAT, "version": 1, "mode": mode})
    job = jobs.load(iso)
    job.geometry["total_sectors"] = 2297888
    rep = hardware.parse_report(drive_json())
    rec = rep.recorders[0]
    cal = calibration.Calibration(id="c", mids=["MCC 03RG20"], recorders=["HL-DT-ST DVDRAM GT50N"])
    checks = jobs.check_hardware(job, rep, rec, 2705, cal)
    assert jobs.verdict(checks) == "ok", checks
    assert jobs.verdict(jobs.check_hardware(job, rep, rec, 1234, cal)) == "block"
    other = calibration.Calibration(id="c", mids=["MCC 03RG20"], recorders=["Other"])
    assert jobs.verdict(jobs.check_hardware(job, rep, rec, 2705, other)) == "warn"
    wrong = hardware.parse_report(drive_json(Mid="CMC MAG. AM3"))
    assert jobs.verdict(jobs.check_hardware(job, wrong, wrong.recorders[0], 2705, cal)) == "block"
    nomid = hardware.parse_report(drive_json(Mid=None))
    assert jobs.verdict(jobs.check_hardware(job, nomid, nomid.recorders[0], 2705, cal)) == "warn"


def test_burner_command_and_progress(tmp_path):
    cmd = burner.command(tmp_path / "j.iso", "ab" * 32, "dvd-r", tmp_path / "log", "{rec}", 2705)
    assert "-Burn" not in cmd and cmd[cmd.index("-SectorsPerSecond") + 1] == "2705"
    with pytest.raises(ValueError):
        burner.command(tmp_path / "j.iso", "ab", "dvd-r", tmp_path, burn=True)
    cmd = burner.command(tmp_path / "j.iso", "ab" * 32, "cd-r", tmp_path / "log")
    assert cmd[cmd.index("-Media") + 1] == "cd-r"
    row = burner.parse_row("2026-12-03T10:00:00+01:00\t12.5\taction=4\twritten=1000/2297888\t0.0%")
    assert row.stage == "Writing" and row.written == 1000 and abs(row.fraction - 1000 / 2297888) < 1e-12
    assert burner.parse_row("hashing ...") is None


def test_burner_outcome(tmp_path):
    (tmp_path / "preflight.json").write_text(json.dumps({"problems": []}))
    assert burner.outcome(tmp_path, 0, burn=False).state == "preflight-ok"
    assert burner.outcome(tmp_path, 1, burn=True).state == "preflight-failed"
    (tmp_path / "burn-attempt.json").write_text("{}")
    assert burner.outcome(tmp_path, 1, burn=True).state == "unknown"
    (tmp_path / "burn-result.json").write_text(json.dumps({"result": {"ElapsedSeconds": 900}}))
    assert burner.outcome(tmp_path, 0, burn=True).state == "burned"


@pytest.mark.parametrize(("stage", "last_action", "context"), [
    ("write", 5, "last IMAPI2 phase: Closing the disc"),
    ("write", 7, "last IMAPI2 phase: Verifying"),
    ("configure", -1, "stage 'configure'"),
])
def test_burn_failure_reports_phase_and_hresult(tmp_path, stage, last_action, context):
    failure = {"result": {"Stage": stage, "LastAction": last_action, "HResult": -2147467259, "Error": "COM error"}}
    (tmp_path / "failure.json").write_text(json.dumps(failure), encoding="utf-8")

    out = burner.outcome(tmp_path, 1, burn=True)

    assert out.state == "failed"
    assert out.message == f"The burn failed ({context}) [0x80004005]: COM error"
