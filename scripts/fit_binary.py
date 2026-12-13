"""Fit NRTL (b12, b21, alpha) for a binary to the shipped ThermoML data, then
calibrate the model-error term on held-out studies.

    python scripts/fit_binary.py ethanol_water

Writes src/procsigma/data/nrtl_fits/<system>.json with values, covariance, fit
statistics, leave-one-study-out RMSE, the calibrated sigma of the model-error term and
coverage before, after, and in a nested check.

Fit starts: the objective has more than one minimum (alpha is poorly determined), so every
fit, the full one and each held-out refit, is run from the same fixed starts (FIXED_STARTS:
ChemSep's parameters, and ChemSep's b with alpha = 0.05) and the lowest chi2 on its own
training data is kept. Nothing depends on a previously saved fit, so a clean checkout
reproduces the result, and a held-out study cannot steer its own refit into a minimum.
The held-out refits run in parallel processes (PROCSIGMA_FIT_WORKERS, default 4).

Nested check: for each study s, sigma_delta is calibrated without s and then scored on s.
With --full-nested the held-out predictions are recomputed without s as well (one LOSO
round per study, n_studies**2 fits). The default, fast version reuses the single LOSO
round, so the predictions for the other studies came from fits that saw s; only the
sigma_delta step is nested. Use --full-nested for small systems or final numbers.
Run from the repo root.
"""

import copy
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from procsigma.calibrate import (
    _calibration,
    _coverage,
    held_out_predictions,
    nested_coverage,
    solve_sigma_delta,
)
from procsigma.data import HERE, SYSTEMS, load_vle
from procsigma.fit import fit_vle
from procsigma.props import PropertyPackage

FREE = [("nrtl_b", (0, 1)), ("nrtl_b", (1, 0)), ("nrtl_alpha", (0, 1))]
# Fixed starts: name -> alpha (None keeps ChemSep's). b12 and b21 always start at ChemSep's.
FIXED_STARTS = {"ChemSep parameters": None, "ChemSep b, alpha 0.05": 0.05}
MAXITER = 600  # the low-alpha start needs about 150 iterations for ethanol-water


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

    Used to build the fixed starts."""
    p = copy.deepcopy(pkg.params)
    for (name, idx), v in zip(FREE, values, strict=True):
        p.mean[name][idx] = v
        if name == "nrtl_alpha":
            p.mean[name][idx[::-1]] = v
    return pkg.with_params(p)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def fixed_starts(pkg):
    out = {}
    for name, alpha in FIXED_STARTS.items():
        b12, b21 = pkg.params.mean["nrtl_b"][0, 1], pkg.params.mean["nrtl_b"][1, 0]
        a = pkg.params.mean["nrtl_alpha"][0, 1] if alpha is None else alpha
        out[name] = warm_start(pkg, [b12, b21, a])
    return out


def _held_out_one(system, study, exclude=None):
    """Held-out predictions for one study, refit from the fixed starts (runs in a worker).
    ``exclude``: a further study to drop from the data first (full nested check)."""
    pkg = PropertyPackage.nrtl(list(SYSTEMS[system]))
    pts = [p for p in load_vle(system) if p["doi"] != exclude]
    return held_out_predictions(pkg, pts, FREE, starts=list(fixed_starts(pkg).values()),
                                only=[study], maxiter=MAXITER)


def held_out_parallel(system, studies, exclude=None):
    workers = int(os.environ.get("PROCSIGMA_FIT_WORKERS", "4"))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        parts = list(ex.map(_held_out_one, [system] * len(studies), studies,
                            [exclude] * len(studies)))
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(4))


def main(system, full_nested=False):
    pkg = PropertyPackage.nrtl(list(SYSTEMS[system]))
    pts = load_vle(system)
    studies = {p["doi"] for p in pts}
    ref = f"ThermoML: {len(studies)} studies, see data/vle/README.md"
    path = HERE / "nrtl_fits" / f"{system}.json"
    fits = {name: fit_vle(p0, pts, FREE, ref=ref, maxiter=MAXITER)
            for name, p0 in fixed_starts(pkg).items()}
    for name, r in fits.items():
        log(f"{system}: start from {name}: reduced chi2 {r.reduced_chi2:.3f}, "
            f"{r.iterations} iterations")
    start_name = min(fits, key=lambda k: fits[k].reduced_chi2)
    res = fits[start_name]
    if res.iterations >= MAXITER:
        raise RuntimeError(f"{system}: best fit did not converge in {MAXITER} iterations")
    log(f"{system}: full fit done, reduced chi2 {res.reduced_chi2:.2f} (from {start_name})")
    studies_sorted = sorted(studies)
    cal = _calibration(*held_out_parallel(system, studies_sorted))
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
            others = [t for t in cal.studies if t != s]
            _, R, Vp, Vu = held_out_parallel(system, others, exclude=s)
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
        "fixed_starts": {k: "ChemSep" if a is None else {"alpha": a}
                         for k, a in FIXED_STARTS.items()},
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
