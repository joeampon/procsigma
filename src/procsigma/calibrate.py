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

from procsigma.fit import fit_lle, fit_vle, fit_vle_lle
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


def held_out_predictions(pkg, points, free, sigma_meas=(0.1, 0.005), study_key="doi",
                         starts=None, only=None, maxiter=100):
    """Leave-one-study-out residuals and predicted variances for T and y.

    Returns ``(labels, R, Vp, Vu)``: ``labels[k]`` is the study that row k of the arrays
    belongs to. Rows are grouped by study, not in the order of ``points``.
    ``starts`` (packages): each refit is run from every one and the lowest chi2 on the
    training data is kept, so which minimum a refit lands in does not depend on the left-out
    study. Default: ``[pkg]``. ``only`` restricts which studies are left out (to split the
    loop across processes)."""
    studies = sorted({p[study_key] for p in points})
    if only is not None:
        studies = [s for s in studies if s in set(only)]
    R, Vp, Vu, labels = [], [], [], []
    for s in studies:
        train = [p for p in points if p[study_key] != s]
        test = [p for p in points if p[study_key] == s]
        fits = [fit_vle(p0, train, free, sigma_T=sigma_meas[0], sigma_y=sigma_meas[1],
                        maxiter=maxiter) for p0 in (starts or [pkg])]
        fitted = min(fits, key=lambda r: r.chi2).package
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


def solve_sigma_delta(R, Vp, Vu, target="rms"):
    """Smallest sigma_delta that calibrates the held-out residuals.

    ``target="rms"``: mean(z^2) <= 1 (the default; right for Gaussian scatter).
    ``target="coverage95"``: at least 95 % of |z| < 2, which is the coverage the error
    bars claim. With heavy-tailed scatter between studies the two differ: the rms target
    then leaves 2-sigma coverage short, the coverage target widens the 1-sigma band."""
    R, Vp, Vu = R.ravel(), Vp.ravel(), Vu.ravel()
    if target == "coverage95":
        def excess(sd):
            return 0.95 - float(np.mean(np.abs(R) / np.sqrt(Vp + Vu * sd**2) < 2.0)) - 1e-12
    elif target == "rms":
        def excess(sd):
            return float(np.mean(R**2 / (Vp + Vu * sd**2))) - 1.0
    else:
        raise ValueError(f"unknown target {target!r}")

    if excess(0.0) <= 0.0:
        return 0.0
    hi = 1e-3
    while excess(hi) > 0.0:
        hi *= 2.0
        if hi > 1e6:
            raise ValueError("held-out residuals cannot be covered by the model-error term")
    if target == "coverage95":  # a step function: bisect to the smallest passing value
        lo = 0.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if excess(mid) > 0.0 else (lo, mid)
        return float(hi)
    return float(brentq(excess, 0.0, hi, xtol=1e-12))


def loso_calibrate(pkg, points, free, sigma_meas=(0.1, 0.005), study_key="doi", starts=None,
                   maxiter=100):
    labels, R, Vp, Vu = held_out_predictions(pkg, points, free, sigma_meas, study_key,
                                             starts=starts, maxiter=maxiter)
    return _calibration(labels, R, Vp, Vu)


def _calibration(labels, R, Vp, Vu, target="rms"):
    sd = solve_sigma_delta(R, Vp, Vu, target)
    return Calibration(sd, _coverage(R.ravel(), Vp.ravel()),
                       _coverage(R.ravel(), (Vp + Vu * sd**2).ravel()), len(R),
                       sorted(set(labels.tolist())), R, Vp, Vu, labels)


def nested_coverage(cal: Calibration, target="rms") -> dict:
    """Coverage when sigma_delta is calibrated without the study being scored.

    For each study s, sigma_delta is solved from the other studies' held-out rows and
    applied to the rows of s; rows are matched by ``cal.labels``. The refits behind the
    held-out predictions are reused, so only the sigma_delta step is nested."""
    R, V = [], []
    for s in cal.studies:
        m = cal.labels == s
        sd = solve_sigma_delta(cal.residuals[~m], cal.var_param[~m], cal.var_unit[~m], target)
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


def held_out_joint_predictions(pkg, free, vle_points=(), lle_points=(), vlle_points=(),
                               sigmas=None, study_key="doi", start=None, only=None):
    """Leave-one-study-out predictions for a joint VLE + LLE + three-phase fit.

    Every study is left out in turn: the joint fit is redone on the rest and the study's
    points are predicted. Returns ``(labels, kinds, R, Vp, Vu)`` with one row per compared
    quantity: kinds are "T" and "y" (VLE, in K and mole fraction), "lnx" (LLE) and "T3",
    "y3" (three-phase point). Residuals keep their own units; z = R / sqrt(Vp + Vu sd^2)
    is unit-free, so one sigma_delta can be calibrated over all of them. ``only`` (a list of
    study keys) restricts which studies are left out and predicted, so the loop can be split
    across processes; the rows of each study are the same either way."""
    sig = {"sigma_T": 0.1, "sigma_y": 0.005, "sigma_lnx": 0.03, "sigma_T3": 0.2}
    sig.update(sigmas or {})
    groups = {"vle": list(vle_points), "lle": list(lle_points), "vlle": list(vlle_points)}
    studies = sorted({p[study_key] for pts in groups.values() for p in pts})
    labels, kinds, R, Vp, Vu = [], [], [], [], []

    def row(s, kind, est, meas, sm, scale=None):
        """One held-out row; ``scale`` converts to ln x (divide by the predicted value)."""
        unit = sum(c.variance for c in est.budget if c.param == "gE_delta")
        val, var = est.value.value, est.value.sigma**2
        if scale is not None:
            unit, var, r = unit / val**2, var / val**2, np.log(val) - np.log(meas)
        else:
            r = val - meas
        labels.append(s)
        kinds.append(kind)
        R.append(r)
        Vp.append(var - unit + sm**2)
        Vu.append(unit)

    for s in studies:
        if only is not None and s not in only:
            continue
        train = {k: [p for p in v if p[study_key] != s] for k, v in groups.items()}
        test = {k: [p for p in v if p[study_key] == s] for k, v in groups.items()}
        fitted = fit_vle_lle(start or pkg, free, train["vle"], train["lle"], train["vlle"],
                             sigma_T=sig["sigma_T"], sigma_y=sig["sigma_y"],
                             sigma_lnx=sig["sigma_lnx"], sigma_T3=sig["sigma_T3"]).package
        probe = copy.deepcopy(fitted.params)
        probe.sigma["gE_delta"][0] = 1.0
        m = fitted.with_params(probe)
        for p in test["vle"]:
            o = m.bubble_T(p["P"], p["x"])
            row(s, "T", o["T"], p["T"], p.get("sigma_T", sig["sigma_T"]))
            row(s, "y", o["y"][0], p["y"][0], p.get("sigma_y", sig["sigma_y"]))
        for T in sorted({p["T"] for p in test["lle"]}):
            o = m.mutual_solubility(T)
            for p in (q for q in test["lle"] if q["T"] == T):
                row(s, "lnx", o["x_" + p["phase"]][0], p["x"], sig["sigma_lnx"], scale=True)
        for p in test["vlle"]:
            o = m.three_phase_point(p["P"])
            row(s, "T3", o["T"], p["T"], sig["sigma_T3"])
            if p.get("y") is not None:
                row(s, "y3", o["y"][0], p["y"], p.get("sigma_y", sig["sigma_y"]))
    col = lambda a: np.array(a, float)[:, None]
    return np.array(labels), np.array(kinds), col(R), col(Vp), col(Vu)


def coverage_by_kind(kinds, R, V) -> dict:
    """2-sigma coverage and rms z for each kind of quantity and for all rows."""
    out = {"all": _coverage(R.ravel(), V.ravel())}
    for k in sorted(set(kinds.tolist())):
        m = kinds == k
        out[k] = _coverage(R[m].ravel(), V[m].ravel()) | {"n": int(m.sum())}
    return out


def nested_rows(cal: Calibration, target="rms"):
    """Held-out rows with sigma_delta calibrated without each row's own study:
    ``(R, V)`` in the order of ``cal.labels``."""
    V = np.empty_like(cal.var_param)
    for s in cal.studies:
        m = cal.labels == s
        sd = solve_sigma_delta(cal.residuals[~m], cal.var_param[~m], cal.var_unit[~m], target)
        V[m] = cal.var_param[m] + cal.var_unit[m] * sd**2
    return cal.residuals, V
