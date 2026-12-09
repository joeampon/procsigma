"""Model-error term and its calibration on held-out studies."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from procsigma import Source
from procsigma.calibrate import solve_sigma_delta
from procsigma.data import HERE, ethanol_water_calibrated
from procsigma.props.package import _discrepancy_ln_gamma

pytest.importorskip("thermo")


@pytest.mark.parametrize("n", [2, 3])
def test_model_error_term_is_thermodynamically_consistent(n):
    rng = np.random.default_rng(n)
    x = jnp.asarray(rng.dirichlet(np.ones(n)))
    lng = _discrepancy_ln_gamma(0.3, x)
    # g^E/RT = sum x_i ln gamma_i = delta * sum_{i<j} x_i x_j
    pair = 0.5 * (1.0 - jnp.sum(x**2))
    assert float(x @ lng) == pytest.approx(0.3 * float(pair))
    # Gibbs-Duhem along any composition direction that keeps sum(x) = 1
    d = jnp.asarray(rng.standard_normal(n))
    d = d - d.mean()
    dlng = jax.jvp(lambda xx: _discrepancy_ln_gamma(0.3, xx), (x,), (d,))[1]
    assert float(x @ dlng) == pytest.approx(0.0, abs=1e-12)
    # vanishes for a pure component
    assert float(_discrepancy_ln_gamma(0.3, jnp.eye(n)[0])[0]) == pytest.approx(0.0)


def test_solve_sigma_delta():
    rng = np.random.default_rng(0)
    unit = np.full((2000, 2), 4.0)
    R = rng.normal(0, np.sqrt(1.0 + 4.0 * 0.5**2), (2000, 2))
    sd = solve_sigma_delta(R, np.ones((2000, 2)), unit)
    assert sd == pytest.approx(0.5, rel=0.05)
    assert solve_sigma_delta(0.1 * R, np.ones((2000, 2)), unit) == 0.0


def test_saved_calibration_covers_held_out_studies():
    me = json.loads((HERE / "nrtl_fits" / "ethanol_water.json").read_text())["model_error"]
    assert me["coverage_held_out_before"]["within_2_sigma"] < 0.7
    assert me["coverage_nested"]["all"]["within_2_sigma"] > 0.9
    assert me["sigma_delta"] > 0


def test_calibrated_package_carries_fit_and_model_error():
    pkg = ethanol_water_calibrated()
    assert "ethanol_water_fit" in pkg.params.groups
    assert pkg.params.source["gE_delta"][0] == Source.FITTED
    est = pkg.bubble_T(101325.0, [0.5, 0.5])["T"]
    params = {c.param for c in est.budget}
    assert "gE_delta" in params and "group:ethanol_water_fit" in params
    assert sum(c.variance for c in est.budget) == pytest.approx(est.value.sigma**2)


def test_nested_coverage_matches_rows_by_study_label():
    from procsigma.calibrate import _calibration, nested_coverage

    # Study "b" is badly off; rows are deliberately not grouped or sorted by study.
    labels = np.array(["b", "a", "c", "b", "a", "c"])
    R = np.array([[5.0], [0.1], [-0.2], [5.0], [-0.1], [0.2]])
    ones = np.ones_like(R)
    cal = _calibration(labels, R, ones, ones)
    nested = nested_coverage(cal)
    # Scoring "b" with sigma_delta from "a" and "c" (which need none) must miss both b rows.
    assert nested["all"]["within_2_sigma"] == pytest.approx(4 / 6)
