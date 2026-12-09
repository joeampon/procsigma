"""Liquid-liquid equilibrium: stability test, two-liquid flash and its uncertainty."""

import copy

import numpy as np
import pytest

from procsigma.props import PropertyPackage

pytest.importorskip("thermo")


def _sym_pkg(b=900.0, alpha=0.3):
    """A symmetric NRTL binary: its liquid-liquid split must be symmetric, x' = 1 - x''."""
    return PropertyPackage.nrtl(["hexane", "heptane"], b=[[0, b], [b, 0]],
                                alpha=[[0, alpha], [alpha, 0]], ref="symmetric test model")


def test_symmetric_model_splits_symmetrically():
    pkg = _sym_pkg()
    r = pkg.lle_TP(300.0, [0.5, 0.5], uncertainty=False)
    assert r["phase"] == "two liquids"
    xI, xII = float(r["x_I"][0]), float(r["x_II"][0])
    assert xI == pytest.approx(1.0 - xII, abs=1e-9)
    assert float(r["beta"]) == pytest.approx(0.5, abs=1e-9)
    # Equal activities of both components in both liquids.
    th = pkg.params.means()
    for i in range(2):
        a1 = np.log(r["x_I"][i]) + pkg.ln_gamma(th, 300.0, np.array(r["x_I"]))[i]
        a2 = np.log(r["x_II"][i]) + pkg.ln_gamma(th, 300.0, np.array(r["x_II"]))[i]
        assert float(a1) == pytest.approx(float(a2), abs=1e-9)


def test_feed_outside_the_gap_stays_one_liquid():
    pkg = _sym_pkg()
    gap = pkg.lle_TP(300.0, [0.5, 0.5], uncertainty=False)
    x_low = float(gap["x_II"][0])
    r = pkg.lle_TP(300.0, [x_low / 2, 1 - x_low / 2])
    assert r["phase"] == "one liquid"
    assert r["checks"]["stability"]["stable"]


def test_weak_nonideality_and_ideal_solutions_do_not_split():
    with pytest.raises(LookupError):
        _sym_pkg(b=300.0).mutual_solubility(300.0)  # tau = 1 < 2: miscible
    assert PropertyPackage.ideal(["hexane", "heptane"]).lle_TP(300.0, [0.5, 0.5])["phase"] \
        == "one liquid"


def test_lle_uncertainty_matches_finite_difference():
    pkg = _sym_pkg()
    r = pkg.lle_TP(300.0, [0.4, 0.6])
    est = r["x_II"][0]
    c = next(c for c in est.budget if c.param == "nrtl_b" and c.index == (0, 1))
    p = copy.deepcopy(pkg.params)
    h = 1e-3
    p.mean["nrtl_b"][0, 1] += h
    pert = pkg.with_params(p).lle_TP(300.0, [0.4, 0.6], uncertainty=False)
    fd = (float(pert["x_II"][0]) - est.value.value) / h
    assert abs(fd) * pkg.params.sigma["nrtl_b"][0, 1] == pytest.approx(c.variance**0.5, rel=1e-3)


def test_butanol_water_has_a_miscibility_gap():
    pkg = PropertyPackage.nrtl(["1-butanol", "water"])
    r = pkg.mutual_solubility(298.15)
    assert r["phase"] == "two liquids"
    assert float(r["x_I"][0].value.value) > 0.3
    assert float(r["x_II"][0].value.value) < 0.05
    assert r["x_II"][0].value.sigma > 0


def test_lle_needs_an_activity_model():
    pr = PropertyPackage.peng_robinson(["methane", "propane"])
    with pytest.raises(NotImplementedError):
        pr.lle_TP(200.0, [0.5, 0.5])


def test_butanol_water_lle_dataset_is_the_published_one():
    import hashlib

    from procsigma.data import HERE, load_lle

    data = (HERE / "lle" / "butanol_water_thermoml.csv").read_bytes()
    assert hashlib.sha256(data).hexdigest() == \
        "19fe71c00ada422cb8de2e198a520df3482181e19c06daa21523b97187a8d5cf"
    pts = load_lle("butanol_water")
    assert len(pts) == 51 and len({p["doi"] for p in pts}) == 17
    # Organic phase near x = 0.37 to 0.52, aqueous near 0.016 to 0.022.
    assert all((p["x"] > 0.3) == (p["phase"] == "I") for p in pts)


def test_calibrated_butanol_water_lle_covers_the_data():
    import json

    from procsigma.data import HERE, calibrated, load_lle

    saved = json.loads((HERE / "nrtl_fits" / "butanol_water_lle.json").read_text())
    assert saved["n_points"] == 51 and saved["n_studies"] == 17
    # VLE parameters predict the gap badly; the LLE fit does not.
    assert saved["rmse_lnx_all"]["fit"] < 0.1 < saved["rmse_lnx_all"]["chemsep_vle_parameters"]
    me = saved["model_error"]
    assert me["coverage_nested"]["all"]["within_2_sigma"] > me["coverage_held_out_before"]["within_2_sigma"]

    pkg = calibrated("butanol_water", "lle")
    o = pkg.mutual_solubility(298.15)
    est = o["x_II"][0]
    assert "gE_delta" in {c.param for c in est.budget}
    measured = [p["x"] for p in load_lle() if p["phase"] == "II" and abs(p["T"] - 298.2) < 0.1]
    assert measured and all(abs(x - est.value.value) < 3 * est.value.sigma for x in measured)
