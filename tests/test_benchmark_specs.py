"""Check that every benchmark spec is complete and consistent."""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

SPEC_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "specs"
REQUIRED = {"id", "name", "tests", "property_method", "components", "feeds",
            "units", "compare", "aspen_blocks"}


def _specs():
    return sorted(SPEC_DIR.glob("*.yaml"))


def test_five_benchmarks_exist():
    assert len(_specs()) == 5


@pytest.mark.parametrize("path", _specs(), ids=lambda p: p.stem)
def test_spec_is_complete(path):
    spec = yaml.safe_load(path.read_text())
    missing = REQUIRED - spec.keys()
    assert not missing, f"{path.name} is missing {sorted(missing)}"
    assert spec["id"] == path.stem
    for feed in spec["feeds"].values():
        fracs = feed["mole_fractions"]
        assert set(fracs) <= set(spec["components"])
        assert sum(fracs.values()) == pytest.approx(1.0, abs=1e-9)
    for item in spec["compare"]:
        assert {"quantity", "tolerance"} <= item.keys()
