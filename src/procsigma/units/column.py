"""Rigorous equilibrium-stage distillation column (MESH equations, simultaneous Newton).

Stage numbering follows Aspen RadFrac: stage 1 is a total condenser, stage N a
kettle reboiler. Specs: molar reflux ratio and distillate flow. One feed, given
as a saturated liquid at the column pressure. Pressure is uniform.

Unknowns per stage: liquid mole fractions x (n), T, liquid flow L, vapor flow V,
plus the feed's bubble temperature. Equations per stage: component balances,
sum x = 1, sum K x = 1 (vapor in equilibrium, y = K x), and the energy balance.
The condenser replaces its energy balance with L = R D and V = 0; the reboiler has
no energy balance (its duty is the free variable). Condenser and reboiler duties
follow from their energy balances after the solve.

Units: flows in kmol/h, enthalpies in kJ/mol inside the residual, duties in kW.

The solve is: constant-molar-overflow initialization, bubble-point (Wang-Henke)
iterations, then Newton on the full MESH system. Uncertainty comes from one
implicit Newton step in JAX, as in the property engine, so every output (purity,
duties, temperature profile) carries sigma, a budget and a source.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from procsigma.props.equilibrium import ConvergenceError, _newton
from procsigma.uncertainty import propagate

KW_PER_MJ_H = 1.0 / 3.6


@dataclass(frozen=True)
class ColumnSpec:
    stages: int  # including total condenser (1) and reboiler (N)
    feed_stage: int  # 1-based, on-stage
    pressure: float  # Pa
    reflux_ratio: float  # molar, L/D
    distillate: float  # kmol/h
    feed_flow: float  # kmol/h
    feed_z: tuple[float, ...]  # saturated liquid feed

    def __post_init__(self):
        if not 3 <= self.stages:
            raise ValueError("need at least condenser, one stage and reboiler")
        if not 2 <= self.feed_stage <= self.stages - 1:
            raise ValueError("feed must enter between condenser and reboiler")
        if not 0 < self.distillate < self.feed_flow:
            raise ValueError("distillate must be between 0 and the feed flow")
        if self.reflux_ratio <= 0 or self.pressure <= 0:
            raise ValueError("reflux ratio and pressure must be positive")


def _unpack(u, N, n):
    st = u[:-1].reshape(N, n + 3)
    return st[:, :n], st[:, n], st[:, n + 1], st[:, n + 2], u[-1]


def _make_residual(pkg, spec: ColumnSpec):
    N, n, f = spec.stages, pkg.n, spec.feed_stage - 1
    P, R, D, F = spec.pressure, spec.reflux_ratio, spec.distillate, spec.feed_flow
    z = jnp.asarray(spec.feed_z)

    def K_of(theta, T, x):
        return jnp.exp(pkg._ln_K(theta, T, P, x, x))  # gamma-phi: K does not depend on y

    def res(u, theta):
        x, T, L, V, TF = _unpack(u, N, n)
        K = jax.vmap(lambda t, xi: K_of(theta, t, xi))(T, x)
        y = K * x
        sy = y.sum(axis=1)
        yn = y / sy[:, None]
        h = jax.vmap(lambda t, xi: pkg.h_liquid(theta, t, xi))(T, x) / 1e3  # kJ/mol
        H = jax.vmap(lambda t, yi: pkg.h_vapor(theta, t, yi))(T, yn) / 1e3
        hF = pkg.h_liquid(theta, TF, z) / 1e3

        L_out = L.at[0].add(D)  # condenser liquid leaves as reflux + distillate
        L_in = jnp.concatenate([jnp.zeros(1), L[:-1]])
        x_in = jnp.concatenate([jnp.zeros((1, n)), x[:-1]])
        V_in = jnp.concatenate([V[1:], jnp.zeros(1)])
        y_in = jnp.concatenate([yn[1:], jnp.zeros((1, n))])
        h_in = jnp.concatenate([jnp.zeros(1), h[:-1]])
        H_in = jnp.concatenate([H[1:], jnp.zeros(1)])
        feed = jnp.zeros(N).at[f].set(F)

        comp = (L_in[:, None] * x_in + V_in[:, None] * y_in + feed[:, None] * z[None, :]
                - L_out[:, None] * x - V[:, None] * yn)
        sumx = x.sum(axis=1) - 1.0
        bub = jnp.log(sy)
        energy = (L_in * h_in + V_in * H_in + feed * hF - L_out * h - V * H) / 10.0
        # Condenser: L0 = R D and V0 = 0 instead of an energy balance; reboiler: none.
        extra = jnp.array([L[0] - R * D, V[0]])
        feed_bub = jnp.log(jnp.sum(K_of(theta, TF, z) * z))
        return jnp.concatenate([comp.reshape(-1), sumx, bub, energy[1:-1], extra,
                                jnp.atleast_1d(feed_bub)])

    return res, K_of


def _initial_guess(pkg, spec, K_of, theta):
    """Constant molar overflow flows, then bubble-point (Wang-Henke) iterations."""
    N, n, f = spec.stages, pkg.n, spec.feed_stage - 1
    P, R, D, F = spec.pressure, spec.reflux_ratio, spec.distillate, spec.feed_flow
    z = np.asarray(spec.feed_z)
    B = F - D
    TF = pkg.bubble_T(P, z, uncertainty=False)["T"]
    L = np.where(np.arange(N) < f, R * D, R * D + F)
    L[-1] = B
    V = np.full(N, (R + 1) * D)
    V[0] = 0.0
    T = np.full(N, TF)
    x = np.tile(z, (N, 1))

    Kv = jax.jit(jax.vmap(lambda t, xi: K_of(theta, t, xi)))

    def g(t, xi):
        return jnp.log(jnp.sum(K_of(theta, t, xi) * xi))

    gT = jax.jit(jax.vmap(jax.value_and_grad(g)))
    for _ in range(200):
        K = np.asarray(Kv(jnp.asarray(T), jnp.asarray(x)))
        x_new = np.empty_like(x)
        for c in range(n):
            A = np.zeros((N, N))
            b = np.zeros(N)
            for i in range(N):
                A[i, i] = -((L[i] + (D if i == 0 else 0.0)) + V[i] * K[i, c])
                if i > 0:
                    A[i, i - 1] = L[i - 1]
                if i < N - 1:
                    A[i, i + 1] = V[i + 1] * K[i + 1, c]
            b[f] = -F * z[c]
            x_new[:, c] = np.linalg.solve(A, b)
        x_new = np.clip(x_new, 1e-12, None)
        x_new /= x_new.sum(axis=1, keepdims=True)
        for _ in range(5):  # Newton on each stage's bubble temperature
            v, d = gT(jnp.asarray(T), jnp.asarray(x_new))
            T = T - np.clip(np.asarray(v) / np.asarray(d), -20, 20)
        change = np.max(np.abs(x_new - x))
        x = x_new
        if change < 1e-8:
            break
    st = np.column_stack([x, T, L, V])
    return np.r_[st.reshape(-1), TF]


_CACHE: dict = {}


def _compiled(pkg, spec):
    """Jitted residual, Jacobian and outputs, shared by packages with the same compiled
    property model (``with_params`` copies) and the same column spec."""
    key = (id(pkg._model), spec)
    if key in _CACHE:
        return _CACHE[key]
    N, n = spec.stages, pkg.n
    res, K_of = _make_residual(pkg, spec)
    D, B = spec.distillate, spec.feed_flow - spec.distillate

    @jax.jit
    def out_fn(theta, us):
        us = us - jnp.linalg.solve(jax.jacfwd(res)(us, theta), res(us, theta))
        x, T, L, V, _ = _unpack(us, N, n)
        K = jax.vmap(lambda t, xi: K_of(theta, t, xi))(T, x)
        yn = K * x / jnp.sum(K * x, axis=1, keepdims=True)
        h = jax.vmap(lambda t, xi: pkg.h_liquid(theta, t, xi))(T, x) / 1e3
        H = jax.vmap(lambda t, yi: pkg.h_vapor(theta, t, yi))(T, yn) / 1e3
        Qc = (V[1] * H[1] - (L[0] + D) * h[0]) * KW_PER_MJ_H
        Qr = (B * h[-1] + V[-1] * H[-1] - L[-2] * h[-2]) * KW_PER_MJ_H
        return {"x_distillate": x[0], "x_bottoms": x[-1], "Q_condenser_kW": Qc,
                "Q_reboiler_kW": Qr, "T_stages": T}

    _CACHE[key] = (res, K_of, jax.jit(res), jax.jit(jax.jacfwd(res)), out_fn)
    return _CACHE[key]


def distillation_column(pkg, spec: ColumnSpec, uncertainty=True, strict=False):
    """Solve the column. Returns distillate and bottoms compositions, duties [kW],
    stage temperatures [K], flows, physics checks and domain warnings.

    Uncertainty is propagated with parameters adjusted to the column's temperature
    range (feed and all stages): where a vapor pressure or heat of vaporization
    correlation is used outside its fitted range, its sigma is widened and its source
    set to PREDICTED, as in the property package. With ``strict=True`` any such
    extrapolation raises ``ValueError`` instead.
    """
    if pkg.method == "pr":
        raise NotImplementedError("columns need enthalpy, which PR does not have yet")
    pkg._composition(spec.feed_z, "feed_z")
    N, n = spec.stages, pkg.n
    th0 = pkg.params.means()
    res, K_of, f, j, out_fn = _compiled(pkg, spec)
    u0 = _initial_guess(pkg, spec, K_of, th0)
    max_step = np.r_[np.tile(np.r_[np.full(n, 0.2), 10.0, 0.2 * spec.feed_flow,
                                   0.2 * spec.feed_flow], N), 10.0]
    u = _newton(lambda u_, th, *a: f(u_, th), lambda u_, th, *a: j(u_, th), u0, th0, (),
                max_step, tol=1e-9, maxiter=100)
    uj = jnp.asarray(u)
    _, T_st, L, V, TF = (np.asarray(a) for a in _unpack(uj, N, n))
    T_lo, T_hi = float(min(T_st.min(), TF)), float(max(T_st.max(), TF))
    params, warnings = pkg._params_over(T_lo, T_hi)
    if strict and warnings:
        raise ValueError("column runs outside the validated property range: "
                         + " ".join(warnings))

    def outputs(theta):
        return out_fn(theta, uj)

    result = propagate(outputs, params) if uncertainty else {
        k: np.asarray(v) for k, v in outputs(th0).items()}
    result.update(L=L, V=V, T_feed=float(TF), warnings=warnings,
                  checks=_checks(pkg, spec, u, th0, res, result, uncertainty))
    return result


def _checks(pkg, spec, u, theta, res, result, uncertainty):
    N, n = spec.stages, pkg.n
    x, T, L, V, TF = (np.asarray(a) for a in _unpack(jnp.asarray(u), N, n))
    D, B, F = spec.distillate, spec.feed_flow - spec.distillate, spec.feed_flow
    z = np.asarray(spec.feed_z)
    comp_balance = float(np.max(np.abs(F * z - D * x[0] - B * x[-1])))
    val = (lambda e: e.value.value) if uncertainty else float
    th = theta
    hF = float(pkg.h_liquid(th, TF, jnp.asarray(z))) / 1e3
    hD = float(pkg.h_liquid(th, T[0], jnp.asarray(x[0]))) / 1e3
    hB = float(pkg.h_liquid(th, T[-1], jnp.asarray(x[-1]))) / 1e3
    Qc, Qr = val(result["Q_condenser_kW"]), val(result["Q_reboiler_kW"])
    energy = abs((F * hF - D * hD - B * hB) * KW_PER_MJ_H + Qr - Qc)
    checks = {
        "max_residual": float(np.max(np.abs(np.asarray(res(jnp.asarray(u), theta))))),
        "component_balance_kmol_h": comp_balance,
        "energy_balance_kW": energy,
        "flows_positive": bool(np.all(L > 0) and np.all(V[1:] > 0)),
    }
    if (checks["max_residual"] > 1e-7 or comp_balance > 1e-7 * F
            or energy > 1e-6 * max(abs(Qr), 1.0) or not checks["flows_positive"]):
        raise ConvergenceError(f"column physics check failed: {checks}")
    return checks
