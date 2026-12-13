"""Fit NRTL (b12, b21, alpha) for a binary to the shipped ThermoML data, then
calibrate the model-error term on held-out studies.

    python scripts/fit_binary.py ethanol_water

Writes src/procsigma/data/nrtl_fits/<system>.json with values, covariance, fit
statistics, leave-one-study-out RMSE, the calibrated sigma of the model-error term and
coverage before, after, and in a nested check.

Nested check: for each study s, sigma_delta is calibrated without s and then scored on s.
With --full-nested the held-out predictions are recomputed without s as well (one LOSO
round per study, n_studies**2 fits). The default, fast version reuses the single LOSO
round, so the predictions for the other studies came from fits that saw s; only the
sigma_delta step is nested. Use --full-nested for small systems or final numbers.
Run from the repo root.
"""

import copy
import json
import sys

import numpy as np

from procsigma.calibrate import (
    _coverage,
    held_out_predictions,
    loso_calibrate,
    nested_coverage,
    solve_sigma_delta,
)
from procsigma.data import HERE, SYSTEMS, load_vle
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


def warm_start(pkg, values):
    """``pkg`` with the free parameters' means moved to ``values``; sigmas and sources unchanged.

    Only the starting point of later refits changes, not their minimum: it cuts the
    Levenberg-Marquardt iterations from about 80 to a few for each left-out study."""
    p = copy.deepcopy(pkg.params)
    for (name, idx), v in zip(FREE, values, strict=True):
        p.mean[name][idx] = v
        if name == "nrtl_alpha":
            p.mean[name][idx[::-1]] = v
    return pkg.with_params(p)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def main(system, full_nested=False):
    pkg = PropertyPackage.nrtl(list(SYSTEMS[system]))
    pts = load_vle(system)
    studies = {p["doi"] for p in pts}
    ref = f"ThermoML: {len(studies)} studies, see data/vle/README.md"
    # The objective has more than one minimum (alpha is poorly determined), so the fit is
    # started from ChemSep's parameters and from the shipped fit, and the lower chi2 kept.
    starts = {"ChemSep parameters": pkg}
    path = HERE / "nrtl_fits" / f"{system}.json"
    if path.exists():
        starts["shipped fit"] = warm_start(pkg, json.loads(path.read_text())["values"])
    fits = {name: fit_vle(p0, pts, FREE, ref=ref) for name, p0 in starts.items()}
    for name, r in fits.items():
        log(f"{system}: start from {name}: reduced chi2 {r.reduced_chi2:.3f}")
    start_name = min(fits, key=lambda k: fits[k].reduced_chi2)
    res = fits[start_name]
    log(f"{system}: full fit done, reduced chi2 {res.reduced_chi2:.2f} (from {start_name})")
    start = warm_start(pkg, res.values)
    cal = loso_calibrate(start, pts, FREE)
    log(f"{system}: {len(pts)} points, {len(studies)} studies; held-out refits done")
    # Held-out RMSE of the refits comes from the same refits as the calibration.
    loso = {}
    for s in cal.studies:
        m = cal.labels == s
        test = [p for p in pts if p["doi"] == s]
        loso[s] = {"n": int(m.sum()), "chemsep": rmse(pkg, test),
                   "refit": {"T_K": float(np.sqrt(np.mean(cal.residuals[m, 0] ** 2))),
                             "y": float(np.sqrt(np.mean(cal.residuals[m, 1] ** 2)))}}
    if full_nested:
        log("nested check: full (one more round of refits per study)")
        nR, nV = [], []
        for s in cal.studies:
            m = cal.labels == s
            _, R, Vp, Vu = held_out_predictions(start, [p for p in pts if p["doi"] != s], FREE)
            sd = solve_sigma_delta(R, Vp, Vu)
            nR.append(cal.residuals[m])
            nV.append(cal.var_param[m] + cal.var_unit[m] * sd**2)
        nR, nV = np.vstack(nR), np.vstack(nV)
        nested = {"all": _coverage(nR.ravel(), nV.ravel()),
                  "T": _coverage(nR[:, 0], nV[:, 0]), "y": _coverage(nR[:, 1], nV[:, 1])}
    else:
        nested = nested_coverage(cal)
    out = {
        "system": system,
        "n_points": len(pts),
        "n_studies": len(studies),
        "entries": [[n, list(i)] for n, i in FREE],
        "values": res.values.tolist(),
        "cov": res.cov.tolist(),
        "sigma": res.sigma.tolist(),
        "reduced_chi2": res.reduced_chi2,
        "start": start_name,
        "reduced_chi2_by_start": {k: r.reduced_chi2 for k, r in fits.items()},
        "dof": res.dof,
        "assumed_data_sigma": {"T_K": 0.1, "y": 0.005},
        "rmse_all": {"chemsep": rmse(pkg, pts), "fit": rmse(res.package, pts)},
        "leave_one_study_out": loso,
        "model_error": {
            "sigma_delta": cal.sigma_delta,
            "coverage_held_out_before": cal.coverage_before,
            "coverage_held_out_after": cal.coverage_after,
            "nested_method": "full" if full_nested else "fast (only sigma_delta nested)",
            "coverage_nested": nested,
        },
        "held_out": {"study": cal.labels.tolist(), "residual": cal.residuals.tolist(),
                     "var_param": cal.var_param.tolist(), "var_unit": cal.var_unit.tolist()},
    }
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else "ethanol_water", full_nested="--full-nested" in sys.argv)
