"""Measured 1-butanol + water vapor data for the joint fit (benchmark B2)."""

import pytest

from procsigma.data import HERE, load_vle, load_vlle, sha256_lf

# As listed in data/vle/README.md.
SHA256 = "f4c162ffe0d25a14cd60c152cb09c09d54381c6047397e32c7ac9bdf50bfdf27"
LLADOSA = "10.1021/je700411p"


def test_vle_file_is_the_published_one():
    assert sha256_lf(HERE / "vle" / "butanol_water_thermoml.csv") == SHA256
    pts = load_vle("butanol_water")
    assert len(pts) == 15  # the two pure-component rows are dropped
    assert {p["doi"] for p in pts} == {LLADOSA}
    assert len(load_vle("butanol_water", binary_only=False)) == 17


def test_vle_points_are_isobaric_and_carry_their_published_uncertainties():
    pts = load_vle("butanol_water")
    for p in pts:
        assert p["P"] == pytest.approx(101.3e3)
        assert 365.0 < p["T"] < 391.0
        assert sum(p["x"]) == pytest.approx(1.0) and sum(p["y"]) == pytest.approx(1.0)
        assert p["sigma_T"] == pytest.approx(0.085)  # U = 0.17 K
        assert 0.0 < p["sigma_y"] <= 0.05
    # The three dilute aqueous points have large vapor uncertainties (U = 0.085 to 0.099).
    dilute = [p for p in pts if p["x"][0] < 0.01]
    assert len(dilute) == 3 and all(p["sigma_y"] > 0.04 for p in dilute)
    # No point lies inside the two-liquid region at 101.3 kPa.
    assert not any(0.02 < p["x"][0] < 0.37 for p in pts)


def test_other_vle_files_have_no_per_point_uncertainties():
    assert not any("sigma_T" in p or "sigma_y" in p for p in load_vle("ethanol_water"))


def test_three_phase_point_has_its_vapor_composition():
    (p,) = load_vlle("butanol_water")
    assert p["doi"] == "10.1016/j.jct.2014.07.021"
    assert p["T"] == pytest.approx(365.85)
    assert p["y"] == pytest.approx(0.246)
    assert p["sigma_y"] == pytest.approx(0.01)
    assert p["y_doi"] == "10.1016/j.jct.2018.03.024"
