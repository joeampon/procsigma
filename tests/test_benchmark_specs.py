"""Check that every benchmark specification is complete and consistent.

These tests check the specifications only. They do not run any benchmark.
"""

import hashlib
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parent.parent
SPEC_DIR = ROOT / "benchmarks" / "specs"
REQUIRED = {"id", "name", "tests", "property_method", "components", "feeds",
            "units", "compare", "aspen_blocks", "status", "draft_values", "parameters"}


def _specs():
    return sorted(SPEC_DIR.glob("*.yaml"))


def _load(path):
    return yaml.safe_load(path.read_text())


def test_five_benchmark_specs_exist():
    assert len(_specs()) == 5


@pytest.mark.parametrize("path", _specs(), ids=lambda p: p.stem)
def test_spec_is_complete(path):
    spec = _load(path)
    missing = REQUIRED - spec.keys()
    assert not missing, f"{path.name} is missing {sorted(missing)}"
    assert spec["id"] == path.stem
    for feed in spec["feeds"].values():
        fracs = feed["mole_fractions"]
        assert set(fracs) <= set(spec["components"])
        assert sum(fracs.values()) == pytest.approx(1.0, abs=1e-9)
    for item in spec["compare"]:
        assert {"quantity", "tolerance"} <= item.keys()


@pytest.mark.parametrize("path", _specs(), ids=lambda p: p.stem)
def test_draft_status_matches_open_values(path):
    spec = _load(path)
    assert spec["status"] in {"draft", "frozen"}
    if spec["status"] == "draft":
        assert spec["draft_values"], "a draft spec must list what is still undetermined"
    else:
        assert not spec["draft_values"], "a frozen spec cannot have open values"
        body = path.read_text().split("status:")[0].lower()
        assert "draft" not in body and "placeholder" not in body


@pytest.mark.parametrize("path", _specs(), ids=lambda p: p.stem)
def test_parameters_are_pinned(path):
    spec = _load(path)
    params = spec["parameters"]
    shared = params["shared_set"]
    assert {"file", "sha256"} <= shared.keys()
    assert params["references"], "every spec must cite its parameter sources"
    assert {"aspen_plus", "dwsim"} <= params["reference_tools"].keys()
    if shared["sha256"] is not None:
        data = (ROOT / shared["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == shared["sha256"], (
            f"{shared['file']} changed without updating its pinned hash"
        )
    if spec["status"] == "frozen":
        assert shared["sha256"] is not None
        assert all(v is not None for v in params["reference_tools"].values())
