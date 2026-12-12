"""Flowsheet description, save and load (format procsigma-flowsheet, version 1)."""

import copy
import json
from pathlib import Path

import pytest

from procsigma import Source, Value
from procsigma.flowsheet import (
    Feed,
    Flowsheet,
    FlowsheetError,
    Stream,
    Unit,
    number_from_json,
    number_to_json,
)

ROOT = Path(__file__).resolve().parents[1]
B1 = ROOT / "benchmarks" / "flowsheets" / "b1_ethanol_water_column.json"
B2 = ROOT / "benchmarks" / "flowsheets" / "b2_butanol_water_decanter.json"


def _d(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", [B1, B2])
def test_benchmark_flowsheets_load_and_save_byte_for_byte(path, tmp_path):
    fs = Flowsheet.load(path)
    assert fs.dumps() == path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    out = tmp_path / "copy.json"
    fs.save(out)
    again = Flowsheet.load(out)
    assert again.to_json() == fs.to_json()
    assert again.sha256() == fs.sha256()
    assert b"\r\n" not in out.read_bytes()


def test_b2_has_two_recycles_and_one_tear_stream():
    fs = Flowsheet.load(B2)
    loops = fs.recycles()
    assert len(loops) == 2
    assert all({"V12", "REC"} <= set(c) for c in loops)
    assert fs.tear_streams() == ["REC"] or fs.tear_streams() == ["V12"]
    assert fs.feeds() == ["F1"] and sorted(fs.products()) == ["BUOH", "WATER"]
    assert Flowsheet.load(B1).recycles() == []


def test_b1_pins_its_parameter_file():
    fs = Flowsheet.load(B1)
    with pytest.raises(NotImplementedError):  # checksum passes, building comes later
        fs.build_package(base_dir=ROOT)
    bad = copy.deepcopy(_d(B1))
    bad["property_package"]["parameters"]["sha256"] = "0" * 64
    with pytest.raises(FlowsheetError, match="SHA-256"):
        Flowsheet.from_json(bad).build_package(base_dir=ROOT)


def test_values_with_uncertainty_round_trip():
    v = Value(0.3, 0.01, Source.MEASURED, "lab sheet 4")
    assert number_from_json(number_to_json(v), "x") == v
    assert number_from_json(2, "x") == 2.0
    d = copy.deepcopy(_d(B2))
    d["streams"]["F1"]["feed"]["flow_kmol_h"] = {"value": 100.0, "sigma": 2.0,
                                                 "source": "MEASURED"}
    fs = Flowsheet.from_json(d)
    assert fs.streams["F1"].feed.flow_kmol_h == Value(100.0, 2.0, Source.MEASURED)
    assert Flowsheet.loads(fs.dumps()).to_json() == fs.to_json()


def test_free_text_and_extension_keys_are_kept():
    d = copy.deepcopy(_d(B2))
    d["x-editor"] = {"positions": {"D1": [100, 200]}}
    d["units"]["M1"]["x-color"] = "blue"
    fs = Flowsheet.from_json(d)
    out = fs.to_json()
    assert out["x-editor"] == d["x-editor"] and out["units"]["M1"]["x-color"] == "blue"


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.update(version=2), "version"),
    (lambda d: d.update(format="other"), "format"),
    (lambda d: d.update(colour="red"), "unknown key"),
    (lambda d: d["units"]["D1"].update(type="reactor"), "unknown unit type"),
    (lambda d: d["units"]["D1"]["params"].pop("T_K"), "missing"),
    (lambda d: d["units"]["D1"]["params"].update(T=300), "unknown parameter"),
    (lambda d: d["units"]["H1"]["params"].update(T_K=300.0), "exactly one of"),
    (lambda d: d["units"]["C1"]["params"].update(stages=10.5), "integer"),
    (lambda d: d["units"]["C1"]["params"].update(bottoms_component="ethanol"), "component"),
    (lambda d: d["streams"]["ORG"].update(to="C9.feed"), "no unit"),
    (lambda d: d["streams"]["ORG"].update(to="C1.top"), "no inlet port"),
    (lambda d: d["streams"]["AQ"].update(to="C1.feed"), "already used"),
    (lambda d: d["streams"].pop("WATER"), "not connected"),
    (lambda d: d["streams"]["F1"]["feed"]["mole_fractions"].update(water=0.6), "sum to 1"),
    (lambda d: d["streams"]["F1"]["feed"]["mole_fractions"].pop("water"), "every component"),
    (lambda d: d["streams"]["F1"]["feed"].update(T_K=300.0), "exactly one of"),
    (lambda d: d["streams"]["F1"].pop("feed"), "needs 'feed'"),
    (lambda d: d["property_package"].update(method="unifac"), "method"),
    (lambda d: d["property_package"]["parameters"].update(source="aspen"), "source"),
    (lambda d: d["property_package"]["parameters"].pop("system"), "needs"),
    (lambda d: d["units"]["D1"]["params"].update(P_Pa={"value": 1e5, "source": "GUESS"}),
     "source"),
])
def test_invalid_files_are_rejected_with_the_key_named(mutate, message):
    d = copy.deepcopy(_d(B2))
    mutate(d)
    with pytest.raises(FlowsheetError, match=message):
        Flowsheet.from_json(d)


def test_not_json_is_a_flowsheet_error():
    with pytest.raises(FlowsheetError, match="not valid JSON"):
        Flowsheet.loads("{")


def test_build_from_python_objects():
    fs = Flowsheet(
        name="flash drum", components=["ethanol", "water"],
        property_package={"method": "nrtl", "parameters": {"source": "chemsep"}},
        units={"V1": Unit("flash", {"T_K": 360.0, "P_Pa": 101325.0})},
        streams={"F": Stream(None, "V1.in1", Feed(10.0, {"ethanol": 0.2, "water": 0.8},
                                                  101325.0, T_K=360.0)),
                 "V": Stream("V1.vapor", None), "L": Stream("V1.liquid", None)})
    again = Flowsheet.loads(fs.dumps())
    assert again.to_json() == fs.to_json()
    pytest.importorskip("thermo")
    pkg = again.build_package()
    assert [c.name for c in pkg.components] == ["ethanol", "water"]


def test_notes_and_x_keys_are_kept_on_feeds_and_guesses():
    d = copy.deepcopy(_d(B2))
    d["streams"]["F1"]["feed"]["x-note"] = {"by": "lab"}
    d["streams"]["F1"]["feed"]["notes"] = "sampled 12 Dec"
    out = Flowsheet.loads(Flowsheet.from_json(d).dumps()).to_json()
    assert out["streams"]["F1"]["feed"]["x-note"] == {"by": "lab"}
    assert out["streams"]["F1"]["feed"]["notes"] == "sampled 12 Dec"
    d["streams"]["REC"]["guess"] = {"flow_kmol_h": 10.0, "P_Pa": 101325.0, "T_K": 320.0,
                                    "mole_fractions": {"1-butanol": 0.3, "water": 0.7},
                                    "x-solver": "warm start"}
    out = json.loads(Flowsheet.from_json(d).dumps())
    assert out["streams"]["REC"]["guess"]["x-solver"] == "warm start"


def test_notes_and_x_keys_inside_a_number_are_refused_not_dropped():
    with pytest.raises(FlowsheetError, match="unknown key 'x-why'"):
        number_from_json({"value": 1.0, "x-why": "gauge"}, "P_Pa")
    with pytest.raises(FlowsheetError, match="unknown key 'notes'"):
        number_from_json({"value": 1.0, "notes": "?"}, "P_Pa")


def test_a_key_written_twice_is_an_error():
    text = B2.read_text(encoding="utf-8")
    dup = text.replace('"streams": {', '"streams": {\n    "F1": {"from": null, "to": null},', 1)
    assert dup != text
    with pytest.raises(FlowsheetError, match="'F1' appears more than once"):
        Flowsheet.loads(dup)
