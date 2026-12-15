import json

import pytest

from discholo import calibration as cal

GEO = cal.Geometry("g", 24.0, 58.0, 2297888)


def entry(id, mids=("MCC 03RG20",), recorders=(), preferred=False, source="bundled", drive=""):
    return cal.Calibration(id=id, mids=list(mids), recorders=list(recorders), preferred=preferred, source=source,
                           geometry=GEO, measurement={"drive": drive} if drive else {})


def test_rule_order_matches_calibration_ps1():
    here = "HL-DT-ST  dvdram gt50n"
    preferred = entry("pref", recorders=["Other Burner"], preferred=True)
    mine = entry("mine", recorders=["HL-DT-ST DVDRAM GT50N"])
    probe_here = entry("probe-here", source="disc-probe", drive="HL-DT-ST DVDRAM GT50N")
    first = entry("first", recorders=["Other Burner"])
    probe_other = entry("probe-other", source="disc-probe", drive="Other Burner")

    sel = cal.choose("MCC 03RG20", "dvd-r", here, [first, mine, preferred, probe_here, probe_other])
    assert (sel.calibration.id, sel.rule, sel.match) == ("pref", 1, "another burner")
    assert any("another burner" in w for w in sel.warnings) and cal.PACK_WARNING in sel.warnings
    assert sel.calibration.id == "pref" and len(sel.candidates) == 5

    assert cal.choose("MCC 03RG20", "dvd-r", here, [first, mine, probe_here]).rule == 2
    assert cal.choose("MCC 03RG20", "dvd-r", here, [first, probe_here]).calibration.id == "probe-here"
    sel = cal.choose("MCC 03RG20", "dvd-r", here, [first, probe_other])
    assert (sel.calibration.id, sel.rule) == ("first", 4)
    assert cal.choose("MCC 03RG20", "dvd-r", here, [probe_other]).rule == 5
    assert cal.choose("CMC MAG. AM3", "dvd-r", here, [first]).calibration is None
    assert cal.choose("MCC 03RG20", "cd-r", here, [first]).calibration is None


def test_bundled_table_resolves_engine_geometry():
    entries = cal.load_all()
    ids = {c.id: c for c in entries}
    assert ids["verbatim-dvd-r-azo-43533"].geometry.total_sectors == 2297888
    assert not ids["verbatim-dvd-r-azo-43533"].geometry.problems("dvd-r")
    sel = cal.choose("MCC 03RG20", "dvd-r", "HL-DT-ST DVDRAM GT50N", entries)
    assert (sel.calibration.id, sel.match) == ("verbatim-dvd-r-azo-43533", "this burner")


def test_user_entry_overrides_bundled_and_round_trips():
    c = cal.Calibration(id="verbatim-dvd-r-azo-43533", disc="my pack", mids=["MCC 03RG20"],
                        geometry=cal.Geometry("verbatim-dvd-r-azo-43533", 24.0, 58.0, 2297888, pitch_linear=-1.0))
    cal.upsert_user(c)
    got = {x.id: x for x in cal.load_all()}["verbatim-dvd-r-azo-43533"]
    assert got.disc == "my pack" and got.geometry.pitch_linear == -1.0 and cal.is_user(got)
    cal.delete_user(c.id)
    assert {x.id: x for x in cal.load_all()}["verbatim-dvd-r-azo-43533"].source == "bundled"


def test_imports(tmp_path):
    dis = tmp_path / "disc-presets.json"
    dis.write_text(json.dumps({"dvdPresets": [
        {"id": "user-custom-dvd", "innerRadiusMm": 24, "outerRadiusMm": 58, "totalSectors": 2298496},
        {"id": "user-2", "displayName": "Mine", "innerRadiusMm": 23.9, "outerRadiusMm": 57.9, "totalSectors": 2297888,
         "channelBitLengthNm": 133.3, "pitchLinear": -3.9}]}))
    [c] = cal.import_file(dis)
    assert c.id == "dis-user-2" and c.geometry.pitch_linear == -3.9 and c.geometry.id == "dis-user-2"

    proj = tmp_path / "x.discproj"
    proj.write_text(json.dumps({"name": "My Disc", "discFamily": "dvd", "geometry": {
        "innerRadiusMm": 24, "outerRadiusMm": 58, "sectors": 2297888}}))
    assert cal.import_file(proj)[0].id == "discproj-my-disc"

    with pytest.raises(ValueError):
        (tmp_path / "bad.json").write_text("{}")
        cal.import_file(tmp_path / "bad.json")
