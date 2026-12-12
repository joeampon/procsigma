"""Peng-Robinson (1976) equation of state, written as pure JAX functions.

Units: T in K, P in Pa, R in J/(mol K). Root finding uses monotone Newton
iterations from bounds on either side of the outer roots, then one Newton step
from the converged root so that derivatives with respect to every parameter are
exact (implicit function theorem) without differentiating through the loop.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

R = 8.314462618  # J/(mol K), CODATA 2018 exact
SQRT2 = 2.0**0.5
OMEGA_A = 0.45723552892138218938
OMEGA_B = 0.077796073903888455972


def pure_ab(T, Tc, Pc, omega):
    """Pure-component PR attraction a_i [Pa m^6/mol^2] and covolume b_i [m^3/mol]."""
    kappa = 0.37464 + 1.54226 * omega - 0.26992 * omega**2
    alpha = (1.0 + kappa * (1.0 - jnp.sqrt(T / Tc))) ** 2
    a = OMEGA_A * R**2 * Tc**2 / Pc * alpha
    b = OMEGA_B * R * Tc / Pc
    return a, b


def mix_ab(T, x, Tc, Pc, omega, kij):
    """van der Waals one-fluid mixing. Returns a_mix, b_mix, a_i, b_i, a_ij."""
    a_i, b_i = pure_ab(T, Tc, Pc, omega)
    a_ij = jnp.sqrt(jnp.outer(a_i, a_i)) * (1.0 - kij)
    return x @ a_ij @ x, x @ b_i, a_i, b_i, a_ij


def _cubic(Z, A, B):
    return Z**3 - (1.0 - B) * Z**2 + (A - 3.0 * B**2 - 2.0 * B) * Z - (A * B - B**2 - B**3)


def _newton_root(Z0, A, B, iters=100):
    dcub = jax.grad(_cubic)

    def body(_, Z):
        return Z - _cubic(Z, A, B) / dcub(Z, A, B)

    return jax.lax.fori_loop(0, iters, body, Z0)


def z_roots(A, B):
    """Smallest (liquid-like) and largest (vapor-like) compressibility roots."""
    As, Bs = jax.lax.stop_gradient(A), jax.lax.stop_gradient(B)
    c1, c0 = As - 3 * Bs**2 - 2 * Bs, -(As * Bs - Bs**2 - Bs**3)
    upper = 1.0 + jnp.maximum(jnp.maximum(jnp.abs(1.0 - Bs), jnp.abs(c1)), jnp.abs(c0))
    Zv = _newton_root(upper, As, Bs)
    # From Z = B the cubic is negative; Newton climbs monotonically to the smallest root
    # when the cubic is increasing there. Otherwise there is a single real root.
    slope_ok = jax.grad(_cubic)(Bs, As, Bs) > 0.0
    Zl = jnp.where(slope_ok, _newton_root(Bs * (1 + 1e-12), As, Bs), Zv)
    Zl = jnp.where(jnp.abs(_cubic(Zl, As, Bs)) < 1e-9, Zl, Zv)
    dcub = jax.grad(_cubic)

    def polish(Z):  # one Newton step with live A, B gives exact dZ/dA, dZ/dB
        return Z - _cubic(Z, A, B) / dcub(Z, A, B)

    return polish(Zl), polish(Zv)


def ln_phi(T, P, x, Tc, Pc, omega, kij, phase):
    """Log fugacity coefficients of every component in a phase ('l' or 'v')."""
    a, b, _, b_i, a_ij = mix_ab(T, x, Tc, Pc, omega, kij)
    A = a * P / (R * T) ** 2
    B = b * P / (R * T)
    Zl, Zv = z_roots(A, B)
    Z = Zl if phase == "l" else Zv
    term = 2.0 * (a_ij @ x) / a - b_i / b
    log_ratio = jnp.log((Z + (1 + SQRT2) * B) / (Z + (1 - SQRT2) * B))
    return b_i / b * (Z - 1.0) - jnp.log(Z - B) - A / (2 * SQRT2 * B) * term * log_ratio


def molar_volume(T, P, x, Tc, Pc, omega, kij, phase):
    """Molar volume in m^3/mol."""
    a, b, *_ = mix_ab(T, x, Tc, Pc, omega, kij)
    Zl, Zv = z_roots(a * P / (R * T) ** 2, b * P / (R * T))
    return (Zl if phase == "l" else Zv) * R * T / P
