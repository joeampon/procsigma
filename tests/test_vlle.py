"""Vapor + two-liquid equilibrium: three-phase point, three-phase flash, phase split and
the joint VLE/LLE/three-phase fit."""

import copy

import jax.numpy as jnp
import numpy as np
import pytest

from procsigma.props import PropertyPackage

pytest.importorskip("thermo")

P_ATM = 101325.0


@pytest.fixture(scope="module")
def bw():
    from procsigma.data import calibrated

    return calibrated("butanol_water", "lle")


def _ternary(bw):
    """1-butanol + water + ethanol: fitted butanol-water LLE parameters, ChemSep
    ethanol-water, and an ideal butanol-ethanol pair (test model, not a recommendation)."""
    th = bw.params.means()
    ew = PropertyPackage.nrtl(["ethanol", "water"]).params.means()
    a, b = np.zeros((3, 3)), np.zeros((3, 3))
    al = np.full((3, 3), 0.3)
    np.fill_diagonal(al, 0.0)
    for i, j in ((0, 1), (1, 0)):
        a[i, j], b[i, j] = th["nrtl_a"][i, j], th["nrtl_b"][i, j]
    al[0, 1] = al[1, 0] = th["nrtl_alpha"][0, 1]
    b[2, 1], b[1, 2] = ew["nrtl_b"][0, 1], ew["nrtl_b"][1, 0]
    al[1, 2] = al[2, 1] = ew["nrtl_alpha"][0, 1]
    return PropertyPackage.nrtl(["1-butanol", "water", "ethanol"], a=a, b=b, alpha=al,
                                ref="test ternary")


def _ln_f_liquid(pkg, T, x):
    th = pkg.params.means()
    x = jnp.asarray(np.asarray(x, float))
    return np.asarray(jnp.log(x) + pkg.ln_gamma(th, T, x) + jnp.log(pkg.psat(th, T)))


def test_three_phase_point_has_equal_fugacities_in_all_three_phases(bw):
    r = bw.three_phase_point(P_ATM, uncertainty=False)
    T = float(r["T"])
    xI, xII, y = (np.asarray(r[k], float) for k in ("x_I", "x_II", "y"))
    fI, fII = _ln_f_liquid(bw, T, xI), _ln_f_liquid(bw, T, xII)
    fV = np.log(y) + np.log(P_ATM)
    assert np.allclose(fI, fII, atol=1e-9) and np.allclose(fI, fV, atol=1e-9)
    assert r["heteroazeotrope"]  # vapor lies between the two liquids
    assert 360.0 < T < 372.0


def test_binary_three_phase_temperature_does_not_depend_on_the_feed(bw):
    gap = bw.mutual_solubility(360.0, uncertainty=False)
    lo, hi = float(gap["x_II"][0]), float(gap["x_I"][0])
    Ts = [float(bw.hetero_bubble_T(P_ATM, [z, 1 - z], uncertainty=False)["T"])
          for z in (lo + 0.05, 0.5 * (lo + hi), hi - 0.05)]
    assert max(Ts) - min(Ts) < 1e-6


def test_three_phase_uncertainty_matches_finite_difference(bw):
    r = bw.three_phase_point(P_ATM)
    c = next(c for c in r["T"].budget if c.param == "psat_f" and c.index == (1,))
    p = copy.deepcopy(bw.params)
    h = 1e-4
    p.mean["psat_f"][1] += h
    T2 = float(bw.with_params(p).three_phase_point(P_ATM, uncertainty=False)["T"])
    fd = (T2 - r["T"].value.value) / h
    assert abs(fd) * bw.params.sigma["psat_f"][1] == pytest.approx(c.variance**0.5, rel=1e-3)


def test_binary_phase_split_below_and_above_the_three_phase_temperature(bw):
    T3 = float(bw.three_phase_point(P_ATM, uncertainty=False)["T"])
    z = [0.3, 0.7]
    below = bw.phase_split(T3 - 1.0, P_ATM, z, uncertainty=False)
    above = bw.phase_split(T3 + 1.0, P_ATM, z, uncertainty=False)
    assert below["phase"] == "two liquids"
    assert above["phase"] == "vapor + liquid"
    assert bw.phase_split(313.15, P_ATM, [0.01, 0.99], uncertainty=False)["phase"] == "liquid"
    assert bw.phase_split(400.0, P_ATM, z, uncertainty=False)["phase"] == "vapor"


def test_ternary_passes_through_three_phases(bw):
    t = _ternary(bw)
    z = [0.25, 0.70, 0.05]
    hb = t.hetero_bubble_T(P_ATM, z, uncertainty=False)
    Tb = float(hb["T"])
    assert t.phase_split(Tb - 0.5, P_ATM, z, uncertainty=False)["phase"] == "two liquids"
    r = t.phase_split(Tb + 0.5, P_ATM, z)
    assert r["phase"] == "vapor + two liquids"
    assert r["checks"]["mass_balance"] < 1e-10
    T = Tb + 0.5
    xI = np.array([e.value.value for e in r["x_I"]])
    xII = np.array([e.value.value for e in r["x_II"]])
    y = np.array([e.value.value for e in r["y"]])
    assert np.allclose(_ln_f_liquid(t, T, xI), _ln_f_liquid(t, T, xII), atol=1e-8)
    assert np.allclose(_ln_f_liquid(t, T, xI), np.log(y) + np.log(P_ATM), atol=1e-8)
    assert 0 < r["beta_V"].value.value < 1 and 0 < r["beta_II"].value.value < 1
    assert r["beta_V"].value.sigma > 0
    assert t.phase_split(Tb + 1.5, P_ATM, z, uncertainty=False)["phase"] == "vapor + liquid"
    assert t.phase_split(Tb + 4.0, P_ATM, z, uncertainty=False)["phase"] == "vapor"


def test_peng_robinson_has_no_vlle():
    with pytest.raises(NotImplementedError):
        PropertyPackage.peng_robinson(["methane", "propane"]).three_phase_point(P_ATM)


def test_joint_fit_recovers_parameters_from_synthetic_vle_lle_and_three_phase_data(bw):
    """Data made by a known model; one fit to all three kinds must give it back."""
    from procsigma.fit import fit_vle_lle

    truth = bw
    free = [("nrtl_a", (0, 1)), ("nrtl_a", (1, 0)), ("nrtl_b", (0, 1)), ("nrtl_b", (1, 0)),
            ("nrtl_alpha", (0, 1))]
    vle = []
    for x in (0.005, 0.01, 0.6, 0.8, 0.9):  # outside the gap, both sides
        o = truth.bubble_T(P_ATM, [x, 1 - x], uncertainty=False)
        vle.append({"P": P_ATM, "x": [x, 1 - x], "T": float(o["T"]),
                    "y": [float(o["y"][0]), float(o["y"][1])], "doi": "synthetic"})
    lle = []
    for T in (300.0, 330.0, 355.0):
        o = truth.mutual_solubility(T, uncertainty=False)
        lle += [{"T": T, "x": float(o["x_I"][0]), "phase": "I"},
                {"T": T, "x": float(o["x_II"][0]), "phase": "II"}]
    tp = truth.three_phase_point(P_ATM, uncertainty=False)
    vlle = [{"P": P_ATM, "T": float(tp["T"]), "y": float(tp["y"][0])}]
    p = copy.deepcopy(truth.params)
    p.mean["nrtl_b"][0, 1] *= 1.05
    p.mean["nrtl_b"][1, 0] *= 0.95
    res = fit_vle_lle(truth.with_params(p), free, vle, lle, vlle)
    assert res.chi2 < 1e-6
    assert len(res.residuals) == len(vle) * 2 + len(lle) + 2
    for k, (n, i) in enumerate(free):
        assert res.values[k] == pytest.approx(float(truth.params.mean[n][i]), rel=1e-4, abs=1e-6)


def test_vlle_points_come_from_studies_that_report_three_phases():
    from procsigma.data import VLLE_STUDIES, load_vlle

    pts = load_vlle("butanol_water")
    assert pts and all(p["doi"] in VLLE_STUDIES["butanol_water"] for p in pts)
    assert all(95e3 < p["P"] < 105e3 and 360.0 < p["T"] < 370.0 for p in pts)


def test_coverage_target_reaches_95_percent_on_its_own_rows():
    from procsigma.calibrate import solve_sigma_delta

    rng = np.random.default_rng(0)
    R = rng.standard_t(3, size=400) * 0.1
    Vp, Vu = np.full(400, 1e-4), np.ones(400)
    sd_rms = solve_sigma_delta(R, Vp, Vu, "rms")
    sd_cov = solve_sigma_delta(R, Vp, Vu, "coverage95")
    z = np.abs(R) / np.sqrt(Vp + Vu * sd_cov**2)
    assert np.mean(z < 2) >= 0.95
    assert sd_cov > 0 and sd_rms > 0
    with pytest.raises(ValueError):
        solve_sigma_delta(R, Vp, Vu, "median")


def test_saved_joint_fit_reports_its_held_out_coverage_honestly():
    """The numbers quoted in the PR come from this file; keep them checkable."""
    import json

    from procsigma.data import HERE, calibrated

    saved = json.loads((HERE / "nrtl_fits" / "butanol_water_vle_lle.json").read_text())
    assert saved["n_lle_points"] == 51 and saved["n_vlle_points"] == 1
    assert saved["n_vle_points"] == 15
    me = saved["model_error"]
    for target in ("rms", "coverage95"):
        nested = me["targets"][target]["coverage_nested"]
        assert nested["T3"]["n"] == 1 and nested["lnx"]["n"] == 51
        assert nested["T"]["n"] == 15 and nested["y"]["n"] == 15 and nested["y3"]["n"] == 1
        # The saved numbers must follow from the saved held-out rows (no hand edits).
        sd, cov = _recalibrate(saved, target)
        assert sd == pytest.approx(me["targets"][target]["sigma_delta"], rel=1e-9)
        for kind in ("all", "lnx", "T3", "T", "y", "y3"):
            assert cov[kind]["within_2_sigma"] == pytest.approx(
                nested[kind]["within_2_sigma"], abs=1e-12)
    pkg = calibrated("butanol_water", "vle_lle")
    assert pkg.params.sigma["gE_delta"][0] == pytest.approx(me["targets"]["rms"]["sigma_delta"])
    tp = pkg.three_phase_point(P_ATM, uncertainty=False)
    assert float(tp["T"]) == pytest.approx(saved["three_phase_point_101325_Pa"]["T"], abs=1e-6)


def _recalibrate(saved, target, kinds=None):
    """sigma_delta and nested coverage by kind, recomputed from a saved fit's held-out rows
    (optionally only rows of the given kinds)."""
    from procsigma.calibrate import (
        Calibration,
        coverage_by_kind,
        nested_rows,
        solve_sigma_delta,
    )

    h = saved["held_out"]
    lab, kind = np.array(h["study"]), np.array(h["kind"])
    R, Vp, Vu = (np.array(h[k]) for k in ("residual", "var_param", "var_unit"))
    m = np.isin(kind, kinds) if kinds else np.ones(len(kind), bool)
    lab, kind, R, Vp, Vu = lab[m], kind[m], R[m], Vp[m], Vu[m]
    sd = solve_sigma_delta(R, Vp, Vu, target)
    cal = Calibration(sd, {}, {}, len(R), sorted(set(lab.tolist())), R, Vp, Vu, lab)
    Rn, Vn = nested_rows(cal, target)
    return sd, coverage_by_kind(kind, Rn, Vn)


def test_held_out_vle_is_what_the_error_term_cannot_cover():
    """Where the joint fit's coverage stands, kept checkable. All 30 VLE rows come from one
    study, so leaving it out means predicting VLE from liquid-liquid data alone; those
    predictions miss the boiling temperature by up to about 3 K and the vapor by up to
    about 0.06. Calibrated on all rows, nested coverage is 63 of 83 (6 of 15 T, 4 of 15 y,
    51 of 51 LLE). Calibrated on the LLE and three-phase rows alone, it is 48 of 51 LLE,
    the same count the joint fit without VLE had."""
    import json

    from procsigma.data import HERE

    saved = json.loads((HERE / "nrtl_fits" / "butanol_water_vle_lle.json").read_text())
    _, cov_all = _recalibrate(saved, "rms")
    count = {k: round(cov_all[k]["within_2_sigma"] * cov_all[k]["n"]) for k in ("T", "y", "lnx")}
    assert count == {"T": 6, "y": 4, "lnx": 51}
    assert round(cov_all["all"]["within_2_sigma"] * 83) == 63
    sd_liq, cov_liq = _recalibrate(saved, "rms", kinds=["lnx", "T3", "y3"])
    assert sd_liq < saved["model_error"]["targets"]["rms"]["sigma_delta"]
    assert round(cov_liq["lnx"]["within_2_sigma"] * 51) == 48