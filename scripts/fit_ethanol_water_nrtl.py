"""Fit NRTL (b12, b21, alpha) for ethanol-water to the shipped ThermoML data, then
calibrate the model-error term on held-out studies.

Writes src/procsigma/data/nrtl_fits/ethanol_water.json with values, covariance, fit
statistics, leave-one-study-out RMSE, the calibrated sigma of the model-error term and
coverage before, after, and in a nested check (calibrate on 4 studies, test on the 5th).
Takes about 6 minutes. Run from the repo root.
"""

import json

import numpy as np

from procsigma.calibrate import _coverage, held_out_predictions, loso_calibrate, solve_sigma_delta
from procsigma.data import HERE, load_vle
from procsigma.fit import fit_vle
from procsigma.props import PropertyPackage

FREE = [("nrtl_b", (0, 1)), ("nrtl_b", (1, 0)), ("nrtl_alpha", (0, 1))]


def rmse(pkg, pts):
    dT, dy = [], []
    for p in pts:
        o = pkg.bubble_T(p["P"], p["x"], uncertainty=False)
        dT.append(float(o["T"]) - p["T"])
        dy.append(float(o["y"][0]) - p["y"][0])
    return {"T_K": float(np.sqrt(np.mean(np.square(dT)))),
            "y": float(np.sqrt(np.mean(np.square(dy))))}


def main():
    pkg = PropertyPackage.nrtl(["ethanol", "water"])
    pts = load_vle()
    res = fit_vle(pkg, pts, FREE, ref="ThermoML: 5 studies, see data/vle/README.md")
    loso = {}
    for doi in sorted({p["doi"] for p in pts}):
        train = [p for p in pts if p["doi"] != doi]
        test = [p for p in pts if p["doi"] == doi]
        r = fit_vle(pkg, train, FREE)
        loso[doi] = {"n": len(test), "chemsep": rmse(pkg, test), "refit": rmse(r.package, test)}
    cal = loso_calibrate(pkg, pts, FREE)
    doi = np.array([p["doi"] for p in pts])
    nested_R, nested_V = [], []
    for s in cal.studies:
        _, R, Vp, Vu = held_out_predictions(pkg, [p for p in pts if p["doi"] != s], FREE)
        sd = solve_sigma_delta(R, Vp, Vu)
        m = doi == s
        nested_R.append(cal.residuals[m])
        nested_V.append(cal.var_param[m] + cal.var_unit[m] * sd**2)
    nR, nV = np.vstack(nested_R), np.vstack(nested_V)
    out = {
        "entries": [[n, list(i)] for n, i in FREE],
        "values": res.values.tolist(),
        "cov": res.cov.tolist(),
        "sigma": res.sigma.tolist(),
        "reduced_chi2": res.reduced_chi2,
        "dof": res.dof,
        "assumed_data_sigma": {"T_K": 0.1, "y": 0.005},
        "rmse_all": {"chemsep": rmse(pkg, pts), "fit": rmse(res.package, pts)},
        "leave_one_study_out": loso,
        "model_error": {
            "sigma_delta": cal.sigma_delta,
            "coverage_held_out_before": cal.coverage_before,
            "coverage_held_out_after": cal.coverage_after,
            "coverage_nested": {"all": _coverage(nR.ravel(), nV.ravel()),
                                "T": _coverage(nR[:, 0], nV[:, 0]),
                                "y": _coverage(nR[:, 1], nV[:, 1])},
        },
    }
    path = HERE / "nrtl_fits" / "ethanol_water.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
