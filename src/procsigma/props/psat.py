"""Pure-component vapor pressure (pure JAX functions, SI units)."""

from __future__ import annotations

import jax.numpy as jnp


def dippr101(T, C1, C2, C3, C4, C5):
    """DIPPR equation 101: ln P[Pa] = C1 + C2/T + C3 ln T + C4 T^C5."""
    return jnp.exp(C1 + C2 / T + C3 * jnp.log(T) + C4 * T**C5)


def lee_kesler(T, Tc, Pc, omega):
    """Lee-Kesler corresponding-states estimate of vapor pressure, Pa."""
    Tr = T / Tc
    f0 = 5.92714 - 6.09648 / Tr - 1.28862 * jnp.log(Tr) + 0.169347 * Tr**6
    f1 = 15.2518 - 15.6875 / Tr - 13.4721 * jnp.log(Tr) + 0.43577 * Tr**6
    return Pc * jnp.exp(f0 + omega * f1)


def wilson_K(T, P, Tc, Pc, omega):
    """Wilson's K-value correlation, used for initial guesses."""
    return Pc / P * jnp.exp(5.373 * (1.0 + omega) * (1.0 - Tc / T))


T_REF = 298.15  # K, enthalpy reference: ideal gas at T_REF has H = 0


def cp_ig_integral(T, a0, a1, a2, a3, a4, R=8.314462618):
    """Ideal-gas enthalpy change from T_REF to T [J/mol], Poling polynomial Cp/R."""

    def F(t):
        return a0 * t + a1 * t**2 / 2 + a2 * t**3 / 3 + a3 * t**4 / 4 + a4 * t**5 / 5

    return R * (F(T) - F(T_REF))


def dippr106(T, Tc, C1, C2, C3, C4):
    """DIPPR equation 106 for enthalpy of vaporization [J/mol]; zero at and above Tc."""
    Tr = jnp.minimum(T / Tc, 1.0 - 1e-12)
    return C1 * (1.0 - Tr) ** (C2 + C3 * Tr + C4 * Tr**2)
