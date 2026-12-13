"""Regress property parameters to measured data and keep their full covariance.

The fitted parameters come out as FITTED values whose uncertainty is the
covariance of the weighted least-squares estimate, ``(J^T W J)^-1``, inflated by
the reduced chi-square when the model fits worse than the stated data
uncertainty allows (never deflated). Their correlations are stored in the
``ParamSet`` so that later predictions propagate them.

Phase-equilibrium residuals are differentiated exactly with the same implicit
Newton step the property engine uses, so the Jacobian costs one solve per point.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from procsigma.value import Source


@dataclass
class FitResult:
    """Outcome of a regression. ``package`` carries the fitted parameters."""

    package: object
    entries: list[tuple[str, tuple[int, ...]]]
    values: np.ndarray
    cov: np.ndarray
    chi2: float
    dof: int
    residuals: np.ndarray  # weighted, at the optimum
    iterations: int

    @property
    def sigma(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    @property
    def correlation(self) -> np.ndarray:
        return self.cov / np.outer(self.sigma, self.sigma)

    @property
    def reduced_chi2(self) -> float:
        return self.chi2 / max(self.dof, 1)


def levenberg_marquardt(fun, x0, maxiter=100, tol=1e-10):
    """Minimize ||r(x)||^2. ``fun(x)`` returns (r, J). Returns x, r, J, iterations."""
    x = np.array(x0, float)
    r, J = fun(x)
    cost = float(r @ r)
    lam = 1e-3
    for it in range(1, maxiter + 1):
        A = J.T @ J
        g = J.T @ r
        step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-300), -g)
        try:
            r_new, J_new = fun(x + step)
            cost_new = float(r_new @ r_new)
        except (RuntimeError, ValueError, LookupError, np.linalg.LinAlgError):  # left the domain
            cost_new = np.inf
        if cost_new < cost:
            converged = cost - cost_new < tol * max(cost, 1e-300) and np.max(
                np.abs(step) / np.maximum(np.abs(x), 1e-8)) < 1e-6
            x, r, J, cost = x + step, r_new, J_new, cost_new
            lam = max(lam / 10, 1e-12)
            if converged or np.max(np.abs(g)) < 1e-12:
                return x, r, J, it
        else:
            lam *= 10
            if lam > 1e12:
                return x, r, J, it
    return x, r, J, maxiter


def fit_vle(pkg, points, free, sigma_T=0.1, sigma_P_rel=0.005, sigma_y=0.005,
            ref="", scale_by_chi2=True, group="vle_fit", maxiter=100):
    """Fit parameters of a ``PropertyPackage`` to bubble-point data with vapor compositions.

    ``points``: dicts with ``x`` and ``y`` (mole fractions) and either
    ``P`` + ``T`` (isobaric: T is computed and compared) or ``T`` + ``P`` with
    ``spec="P"`` (isothermal: P is computed). ``free``: list of (param, index)
    entries to fit, e.g. [("nrtl_b", (0, 1)), ("nrtl_b", (1, 0))].
    The light component's y (index 0 .. n-2) is compared; the last is dependent.
    """
    return fit_vle_lle(pkg, free, vle_points=points, sigma_T=sigma_T, sigma_P_rel=sigma_P_rel,
                       sigma_y=sigma_y, ref=ref or "fit_vle", scale_by_chi2=scale_by_chi2,
                       group=group, maxiter=maxiter)


def fit_lle(pkg, points, free, sigma_lnx=0.03, ref="", scale_by_chi2=True, group="lle_fit"):
    """Fit parameters to binary liquid-liquid data (mutual solubilities).

    ``points``: dicts with ``T`` [K], ``x`` (measured mole fraction of the first
    component in that liquid) and ``phase``: "I" for the liquid richer in the first
    component, "II" for the other. Residuals are in ln x with sigma ``sigma_lnx``
    (3 % relative by default), so the dilute side counts as much as the rich side.
    """
    return fit_vle_lle(pkg, free, lle_points=points, sigma_lnx=sigma_lnx,
                       ref=ref or "fit_lle", scale_by_chi2=scale_by_chi2, group=group)


def fit_vle_lle(pkg, free, vle_points=(), lle_points=(), vlle_points=(), sigma_T=0.1,
                sigma_P_rel=0.005, sigma_y=0.005, sigma_lnx=0.03, sigma_T3=0.2, ref="",
                scale_by_chi2=True, group="vle_lle_fit", maxiter=100):
    """One fit to vapor-liquid, liquid-liquid and three-phase data at once.

    ``vle_points`` and ``lle_points`` are as in ``fit_vle`` and ``fit_lle``. A VLE or
    three-phase point may carry its own ``sigma_T`` / ``sigma_y``, used instead of the
    defaults.
    ``vlle_points`` (binaries) are measured three-phase points: dicts with ``P`` [Pa] and
    ``T`` [K], optionally ``y`` (vapor mole fraction of the first component). Their
    residuals are (T_model - T) / ``sigma_T3`` and (y_model - y) / ``sigma_y``.

    Residual rows come out in the order vle_points, lle_points, vlle_points, each in the
    order given (VLE points give one T or P row then n - 1 y rows).
    """
    free = [(n, tuple(i)) for n, i in free]
    vle_points, lle_points, vlle_points = list(vle_points), list(lle_points), list(vlle_points)
    if not (vle_points or lle_points or vlle_points):
        raise ValueError("no data to fit")
    base = copy.deepcopy(pkg.params)
    x0 = np.array([base.mean[n][i] for n, i in free])
    theta_of = _theta_of(base, free)
    temps = sorted({p["T"] for p in lle_points})
    feeds: dict = {}  # T or ("vlle", P) -> a feed inside the gap, carried between iterations

    def fun(xv):
        trial = copy.deepcopy(base)
        for k, (n, i) in enumerate(free):
            trial.mean[n][i] = xv[k]
        model = pkg.with_params(trial)
        xj = jnp.asarray(xv)
        rows, jrows = [], []

        def add(g):
            rows.append(np.atleast_1d(np.asarray(g(xj))))
            jrows.append(np.atleast_2d(np.asarray(jax.jacfwd(g)(xj))))

        for p in vle_points:
            spec = p.get("spec", "T")
            fixed = p["P"] if spec == "T" else p["T"]
            fn = model._saturation_fn("bubble", spec, fixed, p["x"])
            add(partial(_point_g, fn=fn, theta_of=theta_of, p=p, spec=spec,
                        sigmas=(sigma_T, sigma_P_rel, sigma_y)))
        lle_rows, lle_j = [], []
        for T in temps:
            fn = model._mutual_solubility_fn(T, feeds.get(T))
            mid = fn(theta_of(xv))
            feeds[T] = np.asarray(0.5 * (mid["x_I"] + mid["x_II"]))
            pts = [p for p in lle_points if p["T"] == T]

            def g(v, fn=fn, pts=pts):
                o = fn(theta_of(v))
                return jnp.stack([(jnp.log(o["x_" + p["phase"]][0]) - np.log(p["x"])) / sigma_lnx
                                  for p in pts])

            lle_rows.append(np.asarray(g(xj)))
            lle_j.append(np.asarray(jax.jacfwd(g)(xj)))
        if lle_points:
            # Rows come out grouped by temperature; put them back in the order given.
            order = np.argsort([i for T in temps for i, p in enumerate(lle_points) if p["T"] == T])
            rows.append(np.concatenate(lle_rows)[order])
            jrows.append(np.vstack(lle_j)[order])
        from procsigma.props import vlle

        for p in vlle_points:
            key = ("vlle", p["P"])
            feed, T0 = feeds.get(key, (None, None))
            fn, feed, T3 = vlle.three_phase_fn(model, p["P"], feed, T0)
            feeds[key] = (feed, T3)
            add(partial(_vlle_g, fn=fn, theta_of=theta_of, p=p, sigma_T3=sigma_T3,
                        sigma_y=sigma_y))
        return np.concatenate(rows), np.vstack(jrows)

    xv, r, J, its = levenberg_marquardt(fun, x0, maxiter=maxiter)
    return _result(pkg, base, free, xv, r, J, its, ref or "fit_vle_lle", scale_by_chi2, group)


def _vlle_g(xv, fn, theta_of, p, sigma_T3, sigma_y):
    o = fn(theta_of(xv))
    out = [(o["T"] - p["T"]) / sigma_T3]
    if p.get("y") is not None:
        out.append((o["y"][0] - p["y"]) / p.get("sigma_y", sigma_y))
    return jnp.stack(out)


def _theta_of(base, free):
    def theta_of(xv):
        th = {k: jnp.asarray(v) for k, v in base.mean.items()}
        for k, (n, i) in enumerate(free):
            th[n] = th[n].at[i].set(xv[k])
        return th

    return theta_of


def _result(pkg, base, free, xv, r, J, its, ref, scale_by_chi2, group):
    chi2 = float(r @ r)
    dof = len(r) - len(free)
    cov = np.linalg.inv(J.T @ J)
    if scale_by_chi2 and dof > 0:
        cov *= max(1.0, chi2 / dof)

    out = copy.deepcopy(base)
    for gname in [g for g, (ents, _) in out.groups.items() if set(ents) & set(free)]:
        del out.groups[gname]
    for k, (n, i) in enumerate(free):
        out.mean[n][i] = xv[k]
        out.source[n][i] = int(Source.FITTED)
        out.ref[n][i] = ref
    out.correlate(group, free, cov)
    fitted = pkg.with_params(out)
    return FitResult(fitted, free, xv, cov, chi2, dof, r, its)


def _point_g(xv, fn, theta_of, p, spec, sigmas):
    return _point_res(fn(theta_of(xv)), p, spec, *sigmas)


def _point_res(o, p, spec, sigma_T, sigma_P_rel, sigma_y):
    # A point's own standard uncertainties (from the data file) override the defaults.
    sigma_T, sigma_y = p.get("sigma_T", sigma_T), p.get("sigma_y", sigma_y)
    n = len(p["y"])
    y_res = (o["y"][: n - 1] - jnp.asarray(p["y"][: n - 1])) / sigma_y
    if spec == "T":
        first = (o["T"] - p["T"]) / sigma_T
    else:
        first = (o["P"] / p["P"] - 1.0) / sigma_P_rel
    return jnp.concatenate([jnp.atleast_1d(first), y_res])
