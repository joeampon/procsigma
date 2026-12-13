"""NRTL regressed to measured VLE from the ThermoML archive."""


import numpy as np
import pytest

from procsigma import Source
from procsigma.data import HERE, load_vle, sha256_lf
from procsigma.fit import fit_vle
from procsigma.props import PropertyPackage

pytest.importorskip("thermo")


# system: (SHA-256 of the CSV, binary points, studies), as listed in data/vle/README.md
DATASETS = {
    "ethanol_water": ("084b68990cc3716b77c1e18bb8f06b165a66558e32d7fb7569043fb6c794d1d5", 214, 12),
    "methanol_water": ("64fb85a75bfbd24244054c5cc6c8f16002d0cf4c23d0794d18c57ef5462ca0e4", 71, 5),
}
FREE = [("nrtl_b", (0, 1)), ("nrtl_b", (1, 0)), ("nrtl_alpha", (0, 1))]


@pytest.mark.parametrize("system", sorted(DATASETS))
def test_dataset_is_the_published_one(system):
    sha, n, k = DATASETS[system]
    assert sha256_lf(HERE / "vle" / f"{system}_thermoml.csv") == sha
    pts = load_vle(system)
    assert len(pts) == n
    assert len({p["doi"] for p in pts}) == k


@pytest.fixture(scope="module")
def fitted():
    pkg = PropertyPackage.nrtl(["ethanol", "water"])
    return pkg, fit_vle(pkg, load_vle(), FREE, ref="ThermoML: 12 studies, see data/vle/README.md")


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


@pytest.mark.parametrize("system", sorted(DATASETS))
def test_fitted_parameters_file_is_current(system, request):
    import copy
    import json

    from procsigma.data import SYSTEMS

    saved = json.loads((HERE / "nrtl_fits" / f"{system}.json").read_text())
    pkg = PropertyPackage.nrtl(list(SYSTEMS[system]))
    # scripts/fit_binary.py fits from fixed starts (ChemSep's parameters, and ChemSep's b with
    # alpha = 0.05) and keeps the lowest chi2; the saved values must be a minimum of the
    # current objective (refitting from them changes nothing) and no worse than the ChemSep
    # start's minimum. Rerunning the low-alpha start itself takes minutes, so it is not redone.
    p = copy.deepcopy(pkg.params)
    for (name, idx), v in zip(FREE, saved["values"], strict=True):
        p.mean[name][idx] = v
        if name == "nrtl_alpha":
            p.mean[name][idx[::-1]] = v
    res = fit_vle(pkg.with_params(p), load_vle(system), FREE)
    if system == "ethanol_water":
        _, chemsep = request.getfixturevalue("fitted")
    else:
        chemsep = fit_vle(pkg, load_vle(system), FREE)
    assert res.reduced_chi2 <= chemsep.reduced_chi2 * (1 + 1e-9)
    assert saved["reduced_chi2"] == pytest.approx(res.reduced_chi2, rel=1e-6)
    assert saved["start"] in saved["fixed_starts"]
    assert saved["reduced_chi2"] == pytest.approx(min(saved["reduced_chi2_by_start"].values()))
    assert saved["n_points"] == DATASETS[system][1]
    assert saved["n_studies"] == DATASETS[system][2]
    # Compare in units of each parameter's own sigma: a poorly determined parameter (methanol-
    # water b12 = 8 ± 121 K) moves by ~1e-4 relative between platforms, which is no change.
    sigma = np.sqrt(np.diag(res.cov))
    assert np.all(np.abs(np.asarray(saved["values"]) - res.values) < 1e-3 * sigma)
    np.testing.assert_allclose(saved["cov"], res.cov, rtol=1e-3, atol=1e-6 * np.abs(res.cov).max())


def test_dataset_checksum_ignores_crlf_line_endings(tmp_path):
    src = HERE / "vle" / "ethanol_water_thermoml.csv"
    crlf = tmp_path / "crlf.csv"
    crlf.write_bytes(src.read_bytes().replace(b"\n", b"\r\n"))
    assert sha256_lf(crlf) == sha256_lf(src) == DATASETS["ethanol_water"][0]
