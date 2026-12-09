"""Vapor-liquid equilibrium: bubble, dew and isothermal flash.

Every calculation is split in two stages:

1. ``solve_*`` finds the solution numerically, with plain Python control flow
   (phase decisions, damping, fallbacks), at fixed parameter values.
2. ``implicit_step`` takes one Newton step of the full residual from that
   solution with live JAX parameters. The step leaves the value unchanged but
   carries exact first derivatives with respect to every parameter (implicit
   function theorem), which is what uncertainty propagation and later
   flowsheet optimization need.

A K-value model is any pure function ``ln_K(theta, T, P, x, y) -> array``.
The unknown vector is ``u = [ln K_1 .. ln K_n, s]``, where ``s`` is T, ln P or
the vapor fraction depending on the problem.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

LnK = Callable[..., jnp.ndarray]


class ConvergenceError(RuntimeError):
    """An equilibrium solver did not converge."""


# ---------------------------------------------------------------- residuals


def _bubble_res(spec: str):
    def res(u, theta, ln_K, fixed, x):
        lnK, s = u[:-1], u[-1]
        T, P = (s, fixed) if spec == "T" else (fixed, jnp.exp(s))
        K = jnp.exp(lnK)
        y = x * K / jnp.sum(x * K)
        return jnp.concatenate([lnK - ln_K(theta, T, P, x, y), jnp.array([jnp.sum(x * K) - 1.0])])

    return res


def _dew_res(spec: str):
    def res(u, theta, ln_K, fixed, y):
        lnK, s = u[:-1], u[-1]
        T, P = (s, fixed) if spec == "T" else (fixed, jnp.exp(s))
        K = jnp.exp(lnK)
        x = y / K / jnp.sum(y / K)
        return jnp.concatenate([lnK - ln_K(theta, T, P, x, y), jnp.array([jnp.sum(y / K) - 1.0])])

    return res


def _flash_xy(lnK, beta, z):
    K = jnp.exp(lnK)
    x = z / (1.0 + beta * (K - 1.0))
    return x, K * x


def _flash_res(u, theta, ln_K, T, P, z):
    lnK, beta = u[:-1], u[-1]
    x, y = _flash_xy(lnK, beta, z)
    rr = jnp.sum(y - x)
    return jnp.concatenate([lnK - ln_K(theta, T, P, x, y), jnp.array([rr])])


RESIDUALS = {
    ("bubble", "T"): _bubble_res("T"),
    ("bubble", "P"): _bubble_res("P"),
    ("dew", "T"): _dew_res("T"),
    ("dew", "P"): _dew_res("P"),
    ("flash", "TP"): _flash_res,
}


def implicit_step(res, u_star, theta, *args):
    """One Newton step from a converged root, differentiable in ``theta``."""
    u = jnp.asarray(u_star)
    J = jax.jacfwd(res)(u, theta, *args)
    return u - jnp.linalg.solve(J, res(u, theta, *args))


# ---------------------------------------------------------------- concrete solvers


@dataclass
class _Compiled:
    """Jitted residual and Jacobian for one K-value model."""

    ln_K: LnK
    ln_phi: Callable | None = None  # (theta, T, P, comp, phase) -> ln fugacity coefficients

    def __post_init__(self):
        self.lnK = jax.jit(self.ln_K)
        self._cache: dict = {}
        if self.ln_phi is not None:
            self.lnphi = jax.jit(self.ln_phi, static_argnums=4)

    def fj(self, key):
        if key not in self._cache:
            res = RESIDUALS[key]
            f = jax.jit(lambda u, th, *a: res(u, th, self.ln_K, *a))
            j = jax.jit(jax.jacfwd(lambda u, th, *a: res(u, th, self.ln_K, *a)))
            self._cache[key] = (f, j)
        return self._cache[key]

    def sat_g(self, kind, spec):
        key = ("g", kind, spec)
        if key not in self._cache:
            self._cache[key] = _sat_g(kind, spec, self.ln_K)
        return self._cache[key]

    def implicit(self, key, out):
        """Jitted ``theta, u, *args -> out(u_after_implicit_step, theta, *args)``."""
        ckey = ("implicit", key, out)
        if ckey not in self._cache:
            res = RESIDUALS[key]

            def fn(theta, u, *args):
                return out(implicit_step(res, u, theta, self.ln_K, *args), theta, *args)

            self._cache[ckey] = jax.jit(fn)
        return self._cache[ckey]


def _newton(f, j, u, theta, args, max_step, tol=1e-10, maxiter=60, bounds=None):
    u = np.array(u, float)
    for _ in range(maxiter):
        r = np.asarray(f(u, theta, *args))
        if not np.all(np.isfinite(r)):
            raise ConvergenceError("residual is not finite")
        if np.max(np.abs(r)) < tol:
            return u
        du = np.linalg.solve(np.asarray(j(u, theta, *args)), -r)
        scale = min(1.0, float(np.min(max_step / np.maximum(np.abs(du), 1e-300))))
        u = u + scale * du
        if bounds is not None:
            u[-1] = np.clip(u[-1], *bounds)
    raise ConvergenceError(f"Newton did not converge, max residual {np.max(np.abs(r)):.2e}")


def _scalar_newton(vg, s0, lo=-np.inf, hi=np.inf, tol=1e-12, maxiter=100):
    """Newton on a scalar function; ``vg(s)`` returns (value, derivative)."""
    s = float(s0)
    for _ in range(maxiter):
        v, d = vg(s)
        v, d = float(v), float(d)
        if not np.isfinite(v):
            raise ConvergenceError("scalar residual is not finite")
        if abs(v) < tol:
            return s
        step = float(np.clip(-v / d, -0.5 * abs(s) - 1.0, 0.5 * abs(s) + 1.0))
        s = float(np.clip(s + step, lo, hi))
    raise ConvergenceError("scalar Newton did not converge")


def _sat_g(kind, spec, ln_K):
    """ln(sum x K) (bubble) or ln(sum y / K) (dew) as a function of s = T or ln P."""

    def g(s, theta, fixed, comp, other):
        T, P = (s, fixed) if spec == "T" else (fixed, jnp.exp(s))
        if kind == "bubble":
            return jnp.log(jnp.sum(comp * jnp.exp(ln_K(theta, T, P, comp, other))))
        return jnp.log(jnp.sum(comp / jnp.exp(ln_K(theta, T, P, other, comp))))

    return jax.jit(jax.value_and_grad(g))


def solve_saturation(model: _Compiled, theta, kind, spec, fixed, comp, s0, K0):
    """Bubble or dew point. ``comp`` is x (bubble) or y (dew); ``s0`` is T or ln P."""
    comp = jnp.asarray(comp, float)
    lnK = np.log(K0)
    s = s0

    def TP(s):
        return (s, fixed) if spec == "T" else (fixed, jnp.exp(s))

    vg = model.sat_g(kind, spec)
    lo = 1.0 if spec == "T" else -np.inf
    # Successive substitution on the other phase, scalar Newton on s inside.
    for _ in range(100):
        other = comp * np.exp(lnK) if kind == "bubble" else comp / np.exp(lnK)
        other = jnp.asarray(other / other.sum())
        s = _scalar_newton(partial(vg, theta=theta, fixed=fixed, comp=comp, other=other), s, lo=lo)
        T, P = TP(s)
        args = (comp, other) if kind == "bubble" else (other, comp)
        new = np.asarray(model.lnK(theta, T, P, *args))
        converged = np.max(np.abs(new - lnK)) < 1e-9
        lnK = new
        if converged:
            break
    f, j = model.fj((kind, spec))
    max_step = np.r_[np.full(len(lnK), 1.0), 20.0 if spec == "T" else 0.5]
    return _newton(f, j, np.r_[lnK, s], theta, (fixed, comp), max_step)


def _rachford_rice(K, z):
    """Vapor fraction from RR by bisection; clipped to [0, 1] for one-phase states."""
    f = lambda b: np.sum(z * (K - 1.0) / (1.0 + b * (K - 1.0)))
    if f(0.0) <= 0.0:
        return 0.0
    if f(1.0) >= 0.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def solve_flash(model: _Compiled, theta, T, P, z, K0):
    """Isothermal flash. Returns (u, beta); beta is 0 or 1 for a single phase."""
    z = np.asarray(z, float)
    K = np.asarray(K0, float)
    beta = 0.5
    for _ in range(500):
        beta = _rachford_rice(K, z)
        x = z / (1.0 + beta * (K - 1.0))
        y = K * x
        x, y = x / x.sum(), y / y.sum()
        K_new = np.exp(np.asarray(model.lnK(theta, T, P, jnp.asarray(x), jnp.asarray(y))))
        if np.max(np.abs(np.log(K_new / K))) < 1e-10:
            K = K_new
            break
        K = K_new
    beta = _rachford_rice(K, z)
    if beta in (0.0, 1.0) or np.max(np.abs(np.log(K))) < 1e-6:
        return np.r_[np.log(K), beta], (1.0 if beta == 1.0 else 0.0)
    f, j = model.fj(("flash", "TP"))
    u = _newton(f, j, np.r_[np.log(K), beta], theta, (T, P, jnp.asarray(z)),
                np.r_[np.full(len(z), 0.5), 0.1], bounds=(0.0, 1.0))
    return u, None


def stability_test(model: _Compiled, theta, T, P, z, feed_phase, K_wilson, tol=-1e-8):
    """Michelsen tangent-plane test of a single-phase feed against the other phase.

    ``feed_phase`` is "l" or "v"; the trial phase is the other one. Returns
    ``(stable, tm, K)``, where ``tm`` is the modified tangent-plane distance at the
    stationary point (negative means unstable) and ``K`` = y/x from the trial phase,
    a starting point for a two-phase flash. For liquid-liquid splits see lle_stability.
    """
    z = np.asarray(z, float)
    trial = "v" if feed_phase == "l" else "l"
    with np.errstate(divide="ignore"):
        d = np.log(z) + np.asarray(model.lnphi(theta, T, P, jnp.asarray(z), feed_phase))
        W = z * K_wilson if trial == "v" else z / K_wilson
        for _ in range(300):
            w = W / W.sum()
            lnW = d - np.asarray(model.lnphi(theta, T, P, jnp.asarray(w), trial))
            W_new = np.where(z > 0, np.exp(lnW), 0.0)
            if np.max(np.abs(W_new - W)) < 1e-12 * max(W.sum(), 1.0):
                W = W_new
                break
            W = W_new
    tm = 1.0 - W.sum()
    w = W / W.sum()
    trivial = np.max(np.abs(w - z)) < 1e-5
    with np.errstate(divide="ignore", invalid="ignore"):
        K = np.where(z > 0, w / z if trial == "v" else z / w, 1.0)
    return bool(tm >= tol or trivial), float(tm), K


def lle_stability(lngamma, theta, T, z, tol=-1e-8):
    """Tangent-plane test of a liquid feed against a second liquid (activity models).

    ``lngamma(theta, T, x)`` gives ln activity coefficients. Trial phases start near each
    pure component and at the feed's "mirror" (z_i / gamma_i), because a liquid-liquid
    split can hide from a trial started on the wrong side. Returns ``(stable, tm, K)``
    for the trial with the lowest tangent-plane distance; ``K`` = w / z is a start for
    the two-liquid flash.
    """
    z = np.asarray(z, float)
    n = len(z)
    pos = z > 0
    d = np.where(pos, np.log(np.where(pos, z, 1.0)) + np.asarray(lngamma(theta, T, jnp.asarray(z))),
                 -np.inf)
    starts = []
    for i in range(n):
        w = np.full(n, 0.02 / max(n - 1, 1))
        w[i] = 0.98
        starts.append(w)
    starts.append(np.exp(d - np.max(d[pos])) * pos)
    best = (np.inf, z.copy())
    for W in starts:
        W = np.where(pos, W, 0.0)
        for _ in range(500):
            w = W / W.sum()
            W_new = np.where(pos, np.exp(d - np.asarray(lngamma(theta, T, jnp.asarray(w)))), 0.0)
            if np.max(np.abs(W_new - W)) < 1e-12 * max(W.sum(), 1.0):
                W = W_new
                break
            W = W_new
        w = W / W.sum()
        tm = 1.0 - W.sum()
        if np.max(np.abs(w - z)) > 1e-5 and tm < best[0]:
            best = (float(tm), w)
    tm, w = best
    if not np.isfinite(tm):
        return True, 0.0, np.ones(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        K = np.where(pos, w / z, 1.0)
    return bool(tm >= tol), tm, K
