"""Calibrate uncertainty on studies held out from the fit.

A fit's covariance only says how well the parameters are pinned down by the data it
saw. It does not say how far a new, independent study will land from the model:
studies disagree with each other (calibration, purity, apparatus) and the activity
model has a fixed form. Both show up only on data the fit has not seen.

``loso_calibrate`` refits the parameters with one study left out at a time, predicts
the left-out study, and chooses the sigma of a model-error term (``gE_delta``, see
``procsigma.props.package``) so that the held-out residuals, divided by the predicted
total sigma, have unit mean square. It reports how often measurements fall within
1 and 2 sigma before and after, which is the check that matters.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from procsigma.fit import fit_lle, fit_vle
from procsigma.value import Source


@dataclass
class Calibration:
    sigma_delta: float
    coverage_before: dict
    coverage_after: dict
    n_points: int
    studies: list
    residuals: np.ndarray  # held-out residuals per point, one column per quantity
    var_param: np.ndarray  # predicted variance without the error term
    var_unit: np.ndarray  # variance per unit sigma_delta^2
    labels: np.ndarray  # study of each row of residuals, var_param and var_unit


def _coverage(r, var):
    z = np.abs(r) / np.sqrt(var)
    return {"within_1_sigma": float(np.mean(z < 1)), "within_2_sigma": float(np.mean(z < 2)),
            "rms_z": float(np.sqrt(np.mean(z**2)))}


def held_out_predictions(pkg, points, free, sigma_meas=(0.1, 0.005), study_key="doi"):
    """Leave-one-study-out residuals and predicted variances for T and y.

    Returns ``(labels, R, Vp, Vu)``: ``labels[k]`` is the study that row k of the arrays
    belongs to. Rows are grouped by study, not in the order of ``points``."""
    studies = sorted({p[study_key] for p in points})
    R, Vp, Vu, labels = [], [], [], []
    for s in studies:
        train = [p for p in points if p[study_key] != s]
        test = [p for p in points if p[study_key] == s]
        fitted = fit_vle(pkg, train, free, sigma_T=sigma_meas[0], sigma_y=sigma_meas[1]).package
        probe = copy.deepcopy(fitted.params)
        probe.sigma["gE_delta"][0] = 1.0
        probe_pkg = fitted.with_params(probe)
        for p in test:
            labels.append(s)
            o = probe_pkg.bubble_T(p["P"], p["x"])
            for est, meas, sm in ((o["T"], p["T"], sigma_meas[0]),
                                  (o["y"][0], p["y"][0], sigma_meas[1])):
                unit = sum(c.variance for c in est.budget if c.param == "gE_delta")
                R.append(est.value.value - meas)
                Vp.append(est.value.sigma**2 - unit + sm**2)
                Vu.append(unit)
    return np.array(labels), np.array(R).reshape(-1, 2), np.array(Vp).reshape(-1, 2), \
        np.array(Vu).reshape(-1, 2)


def solve_sigma_delta(R, Vp, Vu):
    """Smallest sigma_delta with mean(z^2) <= 1 over all held-out residuals."""
    R, Vp, Vu = R.ravel(), Vp.ravel(), Vu.ravel()

    def excess(sd):
        return float(np.mean(R**2 / (Vp + Vu * sd**2))) - 1.0

    if excess(0.0) <= 0.0:
        return 0.0
    hi = 1e-3
    while excess(hi) > 0.0:
        hi *= 2.0
    return float(brentq(excess, 0.0, hi, xtol=1e-12))


def loso_calibrate(pkg, points, free, sigma_meas=(0.1, 0.005), study_key="doi"):
    labels, R, Vp, Vu = held_out_predictions(pkg, points, free, sigma_meas, study_key)
    return _calibration(labels, R, Vp, Vu)


def _calibration(labels, R, Vp, Vu):
    sd = solve_sigma_delta(R, Vp, Vu)
    return Calibration(sd, _coverage(R.ravel(), Vp.ravel()),
                       _coverage(R.ravel(), (Vp + Vu * sd**2).ravel()), len(R),
                       sorted(set(labels.tolist())), R, Vp, Vu, labels)


def nested_coverage(cal: Calibration) -> dict:
    """Coverage when sigma_delta is calibrated without the study being scored.

    For each study s, sigma_delta is solved from the other studies' held-out rows and
    applied to the rows of s; rows are matched by ``cal.labels``. The refits behind the
    held-out predictions are reused, so only the sigma_delta step is nested."""
    R, V = [], []
    for s in cal.studies:
        m = cal.labels == s
        sd = solve_sigma_delta(cal.residuals[~m], cal.var_param[~m], cal.var_unit[~m])
        R.append(cal.residuals[m])
        V.append(cal.var_param[m] + cal.var_unit[m] * sd**2)
    R, V = np.vstack(R), np.vstack(V)
    out = {"all": _coverage(R.ravel(), V.ravel())}
    if R.shape[1] == 2:
        out["T"] = _coverage(R[:, 0], V[:, 0])
        out["y"] = _coverage(R[:, 1], V[:, 1])
    return out


def apply_calibration(pkg, sigma_delta, ref):
    """A copy of ``pkg`` whose model-error term carries the calibrated sigma."""
    p = copy.deepcopy(pkg.params)
    p.sigma["gE_delta"][0] = sigma_delta
    p.source["gE_delta"][0] = int(Source.FITTED)
    p.ref["gE_delta"][0] = ref
    return pkg.with_params(p)


def held_out_lle_predictions(pkg, points, free, sigma_lnx=0.03, study_key="doi",
                             start=None):
    """Like ``held_out_predictions`` for binary liquid-liquid data, in ln x.

    Studies with a single point are kept: each still tests the model on data the
    refit has not seen. ``start``, if given, is the package refits start from."""
    studies = sorted({p[study_key] for p in points})
    R, Vp, Vu, labels = [], [], [], []
    for s in studies:
        train = [p for p in points if p[study_key] != s]
        test = [p for p in points if p[study_key] == s]
        fitted = fit_lle(start or pkg, train, free, sigma_lnx=sigma_lnx).package
        probe = copy.deepcopy(fitted.params)
        probe.sigma["gE_delta"][0] = 1.0
        probe_pkg = fitted.with_params(probe)
        for T in sorted({p["T"] for p in test}):
            o = probe_pkg.mutual_solubility(T)
            for p in (q for q in test if q["T"] == T):
                est = o["x_" + p["phase"]][0]
                x = est.value.value
                unit = sum(c.variance for c in est.budget if c.param == "gE_delta") / x**2
                labels.append(s)
                R.append(np.log(x) - np.log(p["x"]))
                Vp.append(est.value.sigma**2 / x**2 - unit + sigma_lnx**2)
                Vu.append(unit)
    return np.array(labels), np.array(R)[:, None], np.array(Vp)[:, None], np.array(Vu)[:, None]


def loso_calibrate_lle(pkg, points, free, sigma_lnx=0.03, study_key="doi", start=None):
    """``loso_calibrate`` for binary liquid-liquid data (residuals in ln x)."""
    labels, R, Vp, Vu = held_out_lle_predictions(pkg, points, free, sigma_lnx, study_key, start)
    return _calibration(labels, R, Vp, Vu)
