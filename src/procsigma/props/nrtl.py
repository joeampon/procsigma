"""NRTL activity coefficient model (Renon and Prausnitz, 1968), pure JAX.

tau_ij = a_ij + b_ij / T, G_ij = exp(-alpha_ij tau_ij), with zero diagonals.
"""

from __future__ import annotations

import jax.numpy as jnp


def ln_gamma(T, x, a, b, alpha):
    tau = a + b / T
    G = jnp.exp(-alpha * tau)
    xG = x @ G  # sum_k x_k G_kj, indexed by j
    xtG = x @ (tau * G)  # sum_k x_k tau_kj G_kj
    first = xtG / xG
    second = G * (tau - (xtG / xG)[None, :]) / xG[None, :]
    return first + second @ x


def gE_RT(T, x, a, b, alpha):
    """Dimensionless excess Gibbs energy g^E / (R T)."""
    return x @ ln_gamma(T, x, a, b, alpha)
