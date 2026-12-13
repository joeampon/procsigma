"""Correlated parameters, regression to data, and data-derived vapor pressure sigmas."""

import copy

import jax.numpy as jnp
import numpy as np
import pytest

from procsigma import Source
from procsigma.fit import fit_vle
from procsigma.props import Component, PropertyPackage
from procsigma.props.component import psat_sigma_table
from procsigma.uncertainty import ParamSet, propagate
from procsigma.value import Value

pytest.importorskip("thermo")


def _two(cov=None):
    p = ParamSet()
    p.set("a", [Value(1.0, 1.0, Source.FITTED, "fit"), Value(2.0, 1.0, Source.FITTED, "fit")])
    if cov is not None:
        p.correlate("g", [("a", (0,)), ("a", (1,))], cov)
    return p


def test_correlation_changes_propagated_sigma():
    def f(th):
        return jnp.sum(th["a"])

    assert propagate(f, _two()).value.sigma == pytest.approx(np.sqrt(2))
    anti = propagate(f, _two([[1.0, -1.0], [-1.0, 1.0]]))
    assert anti.value.sigma == pytest.approx(0.0, abs=1e-12)
    pos = propagate(f, _two([[1.0, 0.5], [0.5, 1.0]]))
    assert pos.value.sigma == pytest.approx(np.sqrt(3))
    assert [c.param for c in pos.budget] == ["group:g"]


def test_bad_covariances_are_rejected():
    with pytest.raises(ValueError, match="semi-definite"):
        _two([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(ValueError, match="shape"):
        _two([[1.0]])


@pytest.fixture(scope="module")
def synthetic_fit():
    pkg = PropertyPackage.nrtl(["ethanol", "water"])
    truth = pkg.params.mean["nrtl_b"].copy()
    rng = np.random.default_rng(1)
    pts = []
    for x1 in np.linspace(0.05, 0.95, 12):
        r = pkg.bubble_T(101325.0, [x1, 1 - x1], uncertainty=False)
        y1 = float(r["y"][0]) + rng.normal() * 0.005
        pts.append({"P": 101325.0, "x": [x1, 1 - x1], "T": float(r["T"]) + rng.normal() * 0.1,
                    "y": [y1, 1 - y1]})
    start = copy.deepcopy(pkg.params)
    start.mean["nrtl_b"][0, 1] *= 1.5
    start.mean["nrtl_b"][1, 0] *= 0.7
    free = [("nrtl_b", (0, 1)), ("nrtl_b", (1, 0))]
    return fit_vle(pkg.with_params(start), pts, free, ref="synthetic data"), truth


def test_fit_recovers_parameters_with_honest_sigma(synthetic_fit):
    res, truth = synthetic_fit
    want = np.array([truth[0, 1], truth[1, 0]])
    assert np.all(np.abs(res.values - want) < 3 * res.sigma)
    assert res.correlation[0, 1] < -0.5  # b12 and b21 trade off against each other
    assert 0.2 < res.reduced_chi2 < 3.0


def test_fitted_package_propagates_the_covariance(synthetic_fit):
    res, _ = synthetic_fit
    pkg = res.package
    assert pkg.params.source["nrtl_b"][0, 1] == Source.FITTED
    assert pkg.params.ref["nrtl_b"][1, 0] == "synthetic data"
    est = pkg.bubble_T(101325.0, [0.3, 0.7])["T"]
    assert any(c.param == "group:vle_fit" for c in est.budget)
    assert sum(c.variance for c in est.budget) == pytest.approx(est.value.sigma**2)


def test_psat_sigma_comes_from_reference_eos():
    from procsigma.props.component import open_table

    table = open_table()
    assert table["7732-18-5"]["psat101"]["rel_sigma"] <= 0.005  # water
    eth = Component.from_name("ethanol")
    assert eth.psat_data == "open" and "CoolProp" in eth.psat_ref
    src, rel, why, rng = eth.psat_value_source
    assert src is Source.CORRELATED
    assert rel == table["64-17-5"]["psat101"]["rel_sigma"]
    assert "reference EOS" in why and rng is not None


def test_perrys_tables_only_on_request_or_when_no_open_fit():
    """Perry's Handbook values may not be redistributed, so none are shipped; they are read
    from chemicals at run time only for a compound with no open fit (1-butanol is not in
    CoolProp), or when asked for."""
    eth = Component.from_name("ethanol", data="perrys")
    assert eth.psat_data == eth.hvap_data == "perrys"
    assert psat_sigma_table()["64-17-5"]["rel_sigma"] == eth.psat_value_source[1]
    but = Component.from_name("1-butanol")
    assert but.psat_data == but.hvap_data == "perrys"
    strict = Component.from_name("1-butanol", data="open_only")
    assert strict.psat_coeffs is None and strict.hvap106 is None
    assert strict.psat_ref.startswith("Lee-Kesler")
    with pytest.raises(ValueError):
        Component.from_name("ethanol", data="dippr")


def test_open_fits_match_coolprop_where_process_calculations_sit():
    """Each shipped fit stays close to its reference EOS between 0.5 and 0.9 Tc.

    For the compounds Procsigma uses, the deviation at any point is within 2.5 times the
    fit's own recorded deviation (the part of sigma that is not the EOS's uncertainty), so a
    fit that is locally far worse than its record fails. For every compound it is within
    1.5 times the total sigma."""
    CP = pytest.importorskip("CoolProp.CoolProp")
    from procsigma.props import psat
    from procsigma.props.component import open_table

    used = {"Ethanol", "Water", "Methanol", "Toluene", "n-Hexane", "n-Heptane", "Benzene"}
    for f in open_table().values():
        fluid = f["fluid"]
        Tc = CP.PropsSI("Tcrit", fluid)
        for key in ("psat101", "hvap106"):
            b = f[key]
            lo, hi = b["T_range"]
            fit_dev = max(b["rms_rel_dev"], b["rms_rel_dev_05_09Tc"] or 0.0)
            for T in np.linspace(0.5 * Tc, 0.9 * Tc, 9):
                if not lo <= T <= hi:
                    continue
                if key == "psat101":
                    ref, val = CP.PropsSI("P", "T", T, "Q", 0, fluid), psat.dippr101(T, *b["C"])
                else:
                    ref = (CP.PropsSI("HMOLAR", "T", T, "Q", 1, fluid)
                           - CP.PropsSI("HMOLAR", "T", T, "Q", 0, fluid))
                    val = psat.dippr106(T, *b["C"])
                dev = abs(np.log(float(val) / ref))
                assert dev <= 1.5 * b["rel_sigma"], (fluid, key, T)
                if fluid in used:
                    assert dev <= 2.5 * fit_dev, (fluid, key, T)


def test_open_sigma_includes_the_reference_eos_uncertainty():
    from procsigma.props.component import open_table

    eth = open_table()["64-17-5"]
    assert eth["psat101"]["eos_rel_uncertainty"] == eth["hvap106"]["eos_rel_uncertainty"] == 0.01
    assert "Schroeder, Penoncello and Schroeder" in eth["eos_uncertainty_source"]
    for b in (eth["psat101"], eth["hvap106"]):
        assert b["rel_sigma"] >= b["eos_rel_uncertainty"]
    assert "Air" not in {f["fluid"] for f in open_table().values()}


def test_psat_sigma_table_reproduces_against_coolprop():
    CP = pytest.importorskip("CoolProp.CoolProp")
    from procsigma.props import psat

    eth = Component.from_name("ethanol")
    rel = eth.psat_value_source[1]
    for T in (300.0, 350.0, 450.0):
        dev = np.log(float(psat.dippr101(T, *eth.psat_coeffs)) / CP.PropsSI("P", "T", T, "Q", 0,
                                                                            "Ethanol"))
        assert abs(dev) < 3 * rel


def test_b1_parameter_file_matches_the_code_default_vapor_pressures():
    """The pinned B1 file records what the code uses, so the solver test runs on it."""
    from pathlib import Path

    yaml = pytest.importorskip("yaml")
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "params" / "b1_ethanol_water_column.yaml"
    vp = yaml.safe_load(path.read_text())["vapor_pressure"]
    assert "Perry" not in vp["source"] and "CoolProp" in vp["source"]
    for name in ("ethanol", "water"):
        c = Component.from_name(name)
        row = vp[name]
        assert tuple(row[f"C{i}"] for i in range(1, 6)) == c.psat_coeffs
        assert (row["Tmin_K"], row["Tmax_K"]) == c.psat_range


def test_saved_flowsheets_carry_no_perrys_coefficients():
    """1-butanol still reads Perry's tables at run time; a saved flowsheet names components
    and the property package but stores no pure-component coefficients, so none can leak out."""
    from pathlib import Path

    from procsigma.flowsheet import load

    root = Path(__file__).resolve().parents[1]
    but = Component.from_name("1-butanol")
    assert but.psat_data == "perrys"
    coeffs = [*but.psat_coeffs[:4], *but.hvap106[1:]]
    for path in sorted((root / "benchmarks" / "flowsheets").glob("*.json")):
        text = load(path).dumps()
        for c in coeffs:
            for s in (repr(float(c)), f"{float(c):g}"):
                assert s not in text, (path.name, s)
