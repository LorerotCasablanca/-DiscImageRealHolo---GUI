from conftest import drive_json

from discholo import hardware


def test_ready_dvd_r_with_mid():
    rep = hardware.parse_report(drive_json())
    rec = rep.recorders[0]
    assert rec.name == "HL-DT-ST DVDRAM GT50N"
    assert rec.medium.kind == "dvd-r" and rec.medium.blank
    assert [round(s.times("dvd-r")) for s in rec.medium.speeds_for()] == [4, 8]
    state = hardware.assess_medium(rec, "dvd-r", 2297888)
    assert (state.code, state.level) == ("ready", "ok")


def test_states_that_block_or_warn():
    cases = [
        (dict(Present=False, PhysicalMediaType=None, Profiles=[]), "dvd-r", "no-media", "block"),
        (dict(PhysicalMediaType=7, Profiles=[26]), None, "unsupported-media", "block"),       # DVD+RW
        (dict(PhysicalMediaType=2, Profiles=[9]), "dvd-r", "wrong-media", "block"),            # CD-R for a DVD image
        (dict(Status=0x4004, PhysicallyBlank=False, NextWritable=1000), "dvd-r", "not-blank", "block"),
        (dict(FreeSectors=100), "dvd-r", "no-room", "block"),
        (dict(Mid=None), "dvd-r", "no-mid", "warn"),
    ]
    for medium, media, code, level in cases:
        rec = hardware.parse_report(drive_json(**medium)).recorders[0]
        state = hardware.assess_medium(rec, media, 2297888)
        assert (state.code, state.level) == (code, level), medium


def test_busy_drive_and_recorder_error():
    data = drive_json(PhysicalMediaType=None, Profiles=[])
    data["Recorders"][0]["Errors"] = [{"Field": "PhysicalMediaType", "HResult": "0xC0AA0205", "Message": "x"}]
    state = hardware.assess_medium(hardware.parse_report(data).recorders[0], "dvd-r")
    assert state.code == "busy" and "getting ready" in state.message

    data = drive_json()
    data["Recorders"][0]["Error"] = {"Field": "InitializeDiscRecorder", "HResult": "0x80004005", "Message": "gone"}
    state = hardware.assess_medium(hardware.parse_report(data).recorders[0], "dvd-r")
    assert (state.code, state.level) == ("comm-error", "block")


def test_machine_level_states():
    assert hardware.assess_report(hardware.DriveReport(timed_out=True, failed="no answer")).code == "comm-error"
    assert hardware.assess_report(hardware.parse_report({"SupportedEnvironment": True, "Recorders": []})).code == \
        "no-recorder"
    # a single recorder comes out of ConvertTo-Json as an object, not a list
    single = drive_json()
    single["Recorders"] = single["Recorders"][0]
    assert len(hardware.parse_report(single).recorders) == 1
