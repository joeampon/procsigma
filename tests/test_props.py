"""Property engine tests: against measured data, against the independent `thermo`
library, and internal consistency (Gibbs-Duhem, round trips, Monte Carlo)."""

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from procsigma import Source
from procsigma.props import Component, PropertyPackage, cubic, nrtl, psat
from procsigma.uncertainty import ParamSet

thermo = pytest.importorskip("thermo")

P_ATM = 101325.0


@pytest.fixture(scope="module")
def etoh_water():
    return PropertyPackage.nrtl(["ethanol", "water"])


@pytest.fixture(scope="module")
def c1_c3():
    return PropertyPackage.peng_robinson(["methane", "propane"])


@pytest.fixture(scope="module")
def benz_tol():
    return PropertyPackage.ideal(["benzene", "toluene"])


# ---------------------------------------------------------------- pure components


def test_component_carries_provenance():
    e = Component.from_name("ethanol")
    assert e.cas == "64-17-5"
    assert e.Tc.value == pytest.approx(514.7, abs=0.5)
    assert e.Tc.sigma > 0
    assert e.Tc.source is Source.MEASURED
    assert "chemicals:" in e.Tc.ref
    assert e.psat_coeffs is not None


def test_water_normal_boiling_point(benz_tol):
    w = Component.from_name("water")
    P = psat.dippr101(373.124, *w.psat_coeffs)  # ITS-90 normal boiling point
    assert float(P) == pytest.approx(P_ATM, rel=0.005)


def test_lee_kesler_close_to_dippr():
    b = Component.from_name("benzene")
    lk = psat.lee_kesler(350.0, b.Tc.value, b.Pc.value, b.omega.value)
    assert float(lk) == pytest.approx(float(psat.dippr101(350.0, *b.psat_coeffs)), rel=0.03)


# ---------------------------------------------------------------- Peng-Robinson


def _pr_args(pkg):
    m = pkg.params.mean
    return m["Tc"], m["Pc"], m["omega"], m["kij"]


@pytest.mark.parametrize("phase,T,P", [("l", 230.0, 4e6), ("v", 300.0, 2e6)])
def test_pr_ln_phi_matches_thermo(c1_c3, phase, T, P):
    Tc, Pc, w, kij = _pr_args(c1_c3)
    x = [0.3, 0.7]
    ref = thermo.PRMIX(Tcs=list(Tc), Pcs=list(Pc), omegas=list(w), zs=x, kijs=kij.tolist(), T=T, P=P)
    want = ref.lnphis_l if phase == "l" else ref.lnphis_g
    got = cubic.ln_phi(T, P, jnp.array(x), Tc, Pc, w, kij, phase)
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-9, atol=1e-12)
    V = cubic.molar_volume(T, P, jnp.array(x), Tc, Pc, w, kij, phase)
    assert float(V) == pytest.approx(ref.V_l if phase == "l" else ref.V_g, rel=1e-9)


def test_pr_derivatives_are_exact(c1_c3):
    Tc, Pc, w, kij = _pr_args(c1_c3)
    x = jnp.array([0.3, 0.7])
    f = lambda T: cubic.ln_phi(T, 4e6, x, Tc, Pc, w, kij, "l")[0]
    h = 1e-4
    fd = (f(230.0 + h) - f(230.0 - h)) / (2 * h)
    assert float(jax.grad(f)(230.0)) == pytest.approx(float(fd), rel=1e-6)


def test_pr_equilibrium_matches_thermo(c1_c3):
    Tc, Pc, w, kij = _pr_args(c1_c3)
    consts, props = thermo.ChemicalConstantsPackage.from_IDs(["methane", "propane"])
    kw = {"Tcs": list(Tc), "Pcs": list(Pc), "omegas": list(w), "kijs": kij.tolist()}
    hc = {"HeatCapacityGases": props.HeatCapacityGases}
    fl = thermo.FlashVL(consts, props, liquid=thermo.CEOSLiquid(thermo.PRMIX, kw, **hc),
                        gas=thermo.CEOSGas(thermo.PRMIX, kw, **hc))

    r = c1_c3.bubble_P(250.0, [0.3, 0.7])
    assert r["P"].value.value == pytest.approx(fl.flash(T=250.0, VF=0, zs=[0.3, 0.7]).P, rel=1e-6)
    r = c1_c3.dew_T(3e6, [0.6, 0.4])
    assert r["T"].value.value == pytest.approx(fl.flash(P=3e6, VF=1, zs=[0.6, 0.4]).T, rel=1e-6)
    ref = fl.flash(T=250.0, P=3e6, zs=[0.5, 0.5])
    f = c1_c3.flash_TP(250.0, 3e6, [0.5, 0.5])
    assert f["beta"].value.value == pytest.approx(ref.VF, rel=1e-6)
    assert f["x"][0].value.value == pytest.approx(ref.liquid0.zs[0], rel=1e-6)
    assert f["y"][0].value.value == pytest.approx(ref.gas.zs[0], rel=1e-6)


# ---------------------------------------------------------------- NRTL


def test_nrtl_matches_thermo(etoh_water):
    m = etoh_water.params.mean
    T, x = 340.0, [0.25, 0.75]
    ref = thermo.nrtl.NRTL(T=T, xs=x, tau_bs=m["nrtl_b"].tolist(), alpha_cs=m["nrtl_alpha"].tolist())
    got = nrtl.ln_gamma(T, jnp.array(x), m["nrtl_a"], m["nrtl_b"], m["nrtl_alpha"])
    np.testing.assert_allclose(np.exp(np.asarray(got)), ref.gammas(), rtol=1e-12)


def test_nrtl_obeys_gibbs_duhem(etoh_water):
    m = etoh_water.params.mean
    lng = lambda x1: nrtl.ln_gamma(330.0, jnp.array([x1, 1 - x1]), m["nrtl_a"], m["nrtl_b"],
                                   m["nrtl_alpha"])
    for x1 in (0.1, 0.5, 0.9):
        d = jax.jacfwd(lng)(x1)
        assert float(x1 * d[0] + (1 - x1) * d[1]) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------- equilibrium


def test_ethanol_water_azeotrope(etoh_water):
    # Measured azeotrope at 1 atm: 78.2 C (351.3 K), 89.4 mol% ethanol.
    r = etoh_water.bubble_T(P_ATM, [0.894, 0.106])
    assert r["T"].value.value == pytest.approx(351.3, abs=0.5)
    assert r["y"][0].value.value == pytest.approx(0.894, abs=0.01)
    assert r["T"].value.source is Source.FITTED


def test_ideal_bubble_and_dew_pressure_are_raoult(benz_tol):
    T, x = 360.0, np.array([0.4, 0.6])
    Ps = np.asarray(benz_tol.psat(benz_tol.params.means(), T))
    assert benz_tol.bubble_P(T, x)["P"].value.value == pytest.approx(x @ Ps, rel=1e-10)
    assert benz_tol.dew_P(T, x)["P"].value.value == pytest.approx(1 / np.sum(x / Ps), rel=1e-10)


@pytest.mark.parametrize("pkg_name", ["etoh_water", "benz_tol"])
def test_round_trips(pkg_name, request):
    pkg = request.getfixturevalue(pkg_name)
    z = [0.3, 0.7]
    Tb = pkg.bubble_T(P_ATM, z)["T"].value.value
    Td = pkg.dew_T(P_ATM, z)["T"].value.value
    assert Tb < Td
    assert pkg.bubble_P(Tb, z)["P"].value.value == pytest.approx(P_ATM, rel=1e-8)
    assert pkg.dew_P(Td, z)["P"].value.value == pytest.approx(P_ATM, rel=1e-8)
    f = pkg.flash_TP(0.5 * (Tb + Td), P_ATM, z)
    assert 0.0 < f["beta"].value.value < 1.0
    assert f["checks"]["mass_balance"] < 1e-12
    assert pkg.flash_TP(Tb - 5, P_ATM, z)["phase"] == "liquid"
    assert pkg.flash_TP(Td + 5, P_ATM, z)["phase"] == "vapor"


# ---------------------------------------------------------------- uncertainty


def _resample(params: ParamSet, rng) -> ParamSet:
    p = copy.deepcopy(params)
    for k in p.mean:
        p.mean[k] = p.mean[k] + rng.standard_normal(p.mean[k].shape) * p.sigma[k]
    return p


def test_linear_uncertainty_matches_monte_carlo(etoh_water):
    x = [0.3, 0.7]
    est = etoh_water.bubble_T(P_ATM, x)["T"]
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(400):
        pkg = etoh_water.with_params(_resample(etoh_water.params, rng))
        samples.append(pkg.bubble_T(P_ATM, x, uncertainty=False)["T"])
    assert est.value.sigma == pytest.approx(np.std(samples), rel=0.15)
    assert np.sum([c.variance for c in est.budget]) == pytest.approx(est.value.sigma**2)


def test_uncertainty_budget_and_sensitivity(benz_tol):
    est = benz_tol.bubble_T(P_ATM, [0.5, 0.5])["T"]
    # An ideal-solution bubble point depends only on the vapor pressures.
    assert {c.param for c in est.top(2)} == {"psat_f"}
    assert est.value.source is Source.CORRELATED

    # Check the implicit derivative against a finite difference.
    contrib = next(c for c in est.budget if c.param == "psat_f" and c.index == (0,))
    dT = np.sqrt(contrib.variance) / benz_tol.params.sigma["psat_f"][0]
    p = copy.deepcopy(benz_tol.params)
    p.mean["psat_f"][0] += 1e-6
    pert = benz_tol.with_params(p)
    fd = (pert.bubble_T(P_ATM, [0.5, 0.5], uncertainty=False)["T"] - est.value.value) / 1e-6
    assert abs(float(fd)) == pytest.approx(dT, rel=1e-4)


def test_assumed_parameter_weakens_result_source():
    pkg = PropertyPackage.peng_robinson(["methane", "propane"], kij=[[0, 0], [0, 0]],
                                        source=Source.ASSUMED, ref="no data")
    assert pkg.bubble_P(250.0, [0.3, 0.7])["P"].value.source is Source.ASSUMED


# ---------------------------------------------------------------- review follow-ups


def test_pure_component_saturation_has_K_equal_one():
    water = PropertyPackage.ideal(["water"])
    r = water.bubble_T(P_ATM, [1.0])
    assert r["T"].value.value == pytest.approx(373.124, abs=0.5)
    assert r["y"][0].value.value == pytest.approx(1.0)
    assert water.dew_T(P_ATM, [1.0])["T"].value.value == pytest.approx(r["T"].value.value, rel=1e-10)


def test_pure_component_pr_saturation_matches_thermo(c1_c3):
    propane = PropertyPackage.peng_robinson(["propane"], kij=[[0.0]])
    m = propane.params.mean
    ref = thermo.PR(Tc=m["Tc"][0], Pc=m["Pc"][0], omega=m["omega"][0], T=250.0, P=1e5)
    Pb = propane.bubble_P(250.0, [1.0])["P"].value.value
    assert Pb == pytest.approx(ref.Psat(250.0), rel=1e-6)
    assert propane.dew_P(250.0, [1.0])["P"].value.value == pytest.approx(Pb, rel=1e-8)


def test_exact_azeotrope(etoh_water):
    from scipy.optimize import brentq

    def gap(x1):
        return etoh_water.bubble_T(P_ATM, [x1, 1 - x1], uncertainty=False)["y"][0] - x1

    x_az = brentq(gap, 0.8, 0.99, xtol=1e-12)
    x = [x_az, 1 - x_az]
    b = etoh_water.bubble_T(P_ATM, x)
    d = etoh_water.dew_T(P_ATM, x)
    assert b["y"][0].value.value == pytest.approx(x_az, abs=1e-9)
    assert d["T"].value.value == pytest.approx(b["T"].value.value, abs=1e-6)
    assert b["T"].value.value == pytest.approx(351.3, abs=0.5)


@pytest.mark.parametrize(
    "z,match",
    [([0.5, 0.6], "sum to 1"), ([1.2, -0.2], "non-negative"), ([np.nan, 1.0], "finite"),
     ([0.2, 0.3, 0.5], "2 entries")],
)
def test_bad_feeds_are_rejected(benz_tol, z, match):
    with pytest.raises(ValueError, match=match):
        benz_tol.flash_TP(360.0, P_ATM, z)
    with pytest.raises(ValueError, match=match):
        benz_tol.bubble_T(P_ATM, z)


@pytest.mark.parametrize("T,P", [(-1.0, P_ATM), (360.0, 0.0), (np.inf, P_ATM)])
def test_bad_conditions_are_rejected(benz_tol, T, P):
    with pytest.raises(ValueError, match="positive"):
        benz_tol.flash_TP(T, P, [0.5, 0.5])


def test_dippr_extrapolation_is_flagged_and_widened(benz_tol):
    inside = benz_tol.bubble_P(330.0, [0.5, 0.5])
    assert inside["warnings"] == []
    assert inside["P"].value.source is Source.CORRELATED
    lo = benz_tol.components[0].psat_range[0]  # benzene's fit starts near its triple point
    outside = benz_tol.bubble_P(lo - 5.0, [0.5, 0.5])
    assert any("outside the vapor pressure fit for benzene" in w for w in outside["warnings"])
    assert outside["P"].value.source is Source.PREDICTED
    assert outside["P"].value.rel_sigma > 2 * inside["P"].value.rel_sigma


@pytest.mark.parametrize("pkg_name", ["etoh_water", "c1_c3"])
def test_flash_near_phase_boundary(pkg_name, request):
    pkg = request.getfixturevalue(pkg_name)
    z, P = [0.4, 0.6], (P_ATM if pkg_name == "etoh_water" else 3e6)
    Tb = pkg.bubble_T(P, z)["T"].value.value
    above = pkg.flash_TP(Tb + 0.05, P, z)
    assert above["phase"] == "two-phase"
    assert 0.0 < above["beta"].value.value < 0.05
    below = pkg.flash_TP(Tb - 0.05, P, z)
    assert below["phase"] == "liquid"
    assert below["checks"]["stability"]["stable"]
    assert below["boundary_margin_K"].value == pytest.approx(0.05, abs=1e-6)
    assert 0.5 < below["phase_probability"] < 0.99  # 0.05 K is well inside the uncertainty
    far = pkg.flash_TP(Tb - 30.0, P, z)
    assert far["phase_probability"] > 0.999


def test_stability_test_catches_an_unstable_liquid(etoh_water):
    from procsigma.props.equilibrium import stability_test

    z = np.array([0.4, 0.6])
    Tb = etoh_water.bubble_T(P_ATM, z, uncertainty=False)["T"]
    th = etoh_water.params.means()
    for T, expect in ((Tb - 1.0, True), (Tb + 1.0, False)):
        stable, tm, _ = stability_test(etoh_water._model, th, T, P_ATM, z, "l",
                                       etoh_water._wilson(T, P_ATM))
        assert stable is expect
        assert (tm >= 0) is expect
