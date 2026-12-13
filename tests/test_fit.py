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


def test_open_fits_reproduce_coolprop_heat_of_vaporization():
    CP = pytest.importorskip("CoolProp.CoolProp")
    from procsigma.props import psat

    for name, fluid in (("ethanol", "Ethanol"), ("water", "Water")):
        c = Component.from_name(name)
        rel = c.hvap_value_source[0]
        for T in (300.0, 350.0, 400.0):
            ref = (CP.PropsSI("HMOLAR", "T", T, "Q", 1, fluid)
                   - CP.PropsSI("HMOLAR", "T", T, "Q", 0, fluid))
            assert abs(np.log(float(psat.dippr106(T, *c.hvap106)) / ref)) < 3 * rel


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
