"""Fit NRTL to binary liquid-liquid data from ThermoML and calibrate its error bars.

    python scripts/fit_lle_binary.py butanol_water

Fits a12, a21, b12, b21 and alpha (tau_ij = a_ij + b_ij / T): with b and alpha alone,
NRTL cannot follow how mutual solubilities change with temperature. Then one round of
leave-one-study-out refits gives held-out residuals in ln x, the calibrated sigma of the
model-error term, and a nested check in which sigma_delta is calibrated without the
scored study (the refits themselves are not redone). Writes
src/procsigma/data/nrtl_fits/<system>_lle.json. Run from the repo root.
"""

import copy
import json
import sys

import numpy as np

from procsigma.calibrate import _coverage, loso_calibrate_lle, solve_sigma_delta
from procsigma.data import HERE, LLE_SYSTEMS, load_lle
from procsigma.fit import fit_lle
from procsigma.props import PropertyPackage

FREE = [("nrtl_a", (0, 1)), ("nrtl_a", (1, 0)), ("nrtl_b", (0, 1)), ("nrtl_b", (1, 0)),
        ("nrtl_alpha", (0, 1))]
SIGMA_LNX = 0.03


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def rmse_lnx(pkg, pts):
    d = []
    for T in sorted({p["T"] for p in pts}):
        o = pkg.mutual_solubility(T, uncertainty=False)
        d += [np.log(float(o["x_" + p["phase"]][0])) - np.log(p["x"]) for p in pts if p["T"] == T]
    return float(np.sqrt(np.mean(np.square(d))))


def main(system):
    names, _ = LLE_SYSTEMS[system]
    pkg = PropertyPackage.nrtl(list(names))
    pts = load_lle(system)
    studies = sorted({p["doi"] for p in pts})
    res = fit_lle(pkg, pts, FREE, sigma_lnx=SIGMA_LNX,
                  ref=f"ThermoML LLE: {len(studies)} studies, see data/lle/README.md")
    log(f"{system}: full fit done, reduced chi2 {res.reduced_chi2:.2f}")
    p = copy.deepcopy(pkg.params)
    for (name, idx), v in zip(FREE, res.values, strict=True):
        p.mean[name][idx] = v
        if name == "nrtl_alpha":
            p.mean[name][idx[::-1]] = v
    start = pkg.with_params(p)
    cal = loso_calibrate_lle(pkg, pts, FREE, SIGMA_LNX, start=start)
    log("calibration done")
    doi = np.array([q["doi"] for q in sorted(pts, key=lambda q: (q["doi"], q["T"]))])
    nR, nV = [], []
    for s in cal.studies:
        m = doi == s
        sd = solve_sigma_delta(cal.residuals[~m], cal.var_param[~m], cal.var_unit[~m])
        nR.append(cal.residuals[m])
        nV.append(cal.var_param[m] + cal.var_unit[m] * sd**2)
    nR, nV = np.vstack(nR).ravel(), np.vstack(nV).ravel()
    per_study = {s: {"n": int(np.sum(doi == s)),
                     "rmse_lnx_refit": float(np.sqrt(np.mean(cal.residuals[doi == s] ** 2)))}
                 for s in cal.studies}
    try:
        chemsep = rmse_lnx(pkg, pts)
    except LookupError as err:
        chemsep = f"no split predicted: {err}"
    out = {
        "system": system,
        "kind": "lle",
        "n_points": len(pts),
        "n_studies": len(studies),
        "entries": [[n, list(i)] for n, i in FREE],
        "values": res.values.tolist(),
        "cov": res.cov.tolist(),
        "sigma": res.sigma.tolist(),
        "reduced_chi2": res.reduced_chi2,
        "dof": res.dof,
        "assumed_data_sigma": {"ln_x": SIGMA_LNX},
        "rmse_lnx_all": {"chemsep_vle_parameters": chemsep, "fit": rmse_lnx(res.package, pts)},
        "leave_one_study_out": per_study,
        "model_error": {
            "sigma_delta": cal.sigma_delta,
            "coverage_held_out_before": cal.coverage_before,
            "coverage_held_out_after": cal.coverage_after,
            "nested_method": "fast (only sigma_delta nested)",
            "coverage_nested": {"all": _coverage(nR, nV)},
        },
    }
    path = HERE / "nrtl_fits" / f"{system}_lle.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "butanol_water")
