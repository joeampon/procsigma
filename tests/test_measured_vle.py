"""NRTL regressed to measured ethanol-water VLE from the ThermoML archive."""

import hashlib

import numpy as np
import pytest

from procsigma import Source
from procsigma.data import HERE, load_vle
from procsigma.fit import fit_vle
from procsigma.props import PropertyPackage

pytest.importorskip("thermo")


def test_dataset_is_the_published_one():
    data = (HERE / "vle" / "ethanol_water_thermoml.csv").read_bytes()
    want = "9141c4e4a6be2bce94cc136cdd17a8fb9772dd811e1b48952dccaa719c9ed75b"
    assert hashlib.sha256(data).hexdigest() == want
    pts = load_vle()
    assert len(pts) == 107
    assert len({p["doi"] for p in pts}) == 5


@pytest.fixture(scope="module")
def fitted():
    pkg = PropertyPackage.nrtl(["ethanol", "water"])
    free = [("nrtl_b", (0, 1)), ("nrtl_b", (1, 0)), ("nrtl_alpha", (0, 1))]
    return pkg, fit_vle(pkg, load_vle(), free, ref="ThermoML: 5 studies, see data/vle/README.md")


def _rmse_T(pkg, pts):
    return float(np.sqrt(np.mean([(pkg.bubble_T(p["P"], p["x"], uncertainty=False)["T"]
                                   - p["T"]) ** 2 for p in pts])))


def test_fit_to_measured_data(fitted):
    pkg, res = fitted
    pts = load_vle()
    assert _rmse_T(res.package, pts) < _rmse_T(pkg, pts)
    # The studies disagree with each other by more than 0.1 K / 0.005: the fit says so,
    # and its covariance is inflated by the reduced chi-square.
    assert res.reduced_chi2 > 2
    assert res.package.params.source["nrtl_b"][0, 1] == Source.FITTED
    az = res.package.bubble_T(101325.0, [0.894, 0.106])["T"].value
    assert az.value == pytest.approx(351.3, abs=0.3)


def test_fitted_parameters_file_is_current(fitted):
    import json

    _, res = fitted
    saved = json.loads((HERE / "nrtl_fits" / "ethanol_water.json").read_text())
    np.testing.assert_allclose(saved["values"], res.values, rtol=1e-6)
    np.testing.assert_allclose(saved["cov"], res.cov, rtol=1e-4)
