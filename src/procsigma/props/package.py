"""User-facing property packages: components + model + parameters with uncertainty.

>>> pkg = PropertyPackage.nrtl(["ethanol", "water"])
>>> res = pkg.bubble_T(P=101325.0, x=[0.5, 0.5])
>>> res["T"].value          # Value with sigma, provenance and reference
>>> res["T"].top()          # which parameters dominate the uncertainty

Methods: ``"ideal"`` (Raoult), ``"nrtl"`` (NRTL liquid, ideal gas), ``"pr"``
(Peng-Robinson for both phases). SI units: K, Pa, mole fractions.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from procsigma.props import cubic, nrtl, psat
from procsigma.props.component import Component
from procsigma.props.equilibrium import (
    ConvergenceError,
    _Compiled,
    _flash_xy,
    _scalar_newton,
    solve_flash,
    solve_saturation,
)
from procsigma.uncertainty import ParamSet, propagate
from procsigma.value import Source, Value

# Defaults for binary parameters that come without a reported uncertainty.
BIP_REL_SIGMA = 0.05  # on NRTL b_ij
ALPHA_SIGMA = 0.02  # absolute, on NRTL alpha_ij
KIJ_SIGMA = 0.01  # absolute, on PR k_ij


def _sym(m):
    """Symmetric matrix built from the upper triangle only.

    alpha_ij and k_ij are single physical parameters stored in two places; using one
    triangle keeps them from being counted twice in the uncertainty budget."""
    u = jnp.triu(m, 1)
    return u + u.T


def _sat_out(kind, spec):
    def out(us, theta, fixed, comp):
        K = jnp.exp(us[:-1])
        other = comp * K if kind == "bubble" else comp / K
        s = us[-1] if spec == "T" else jnp.exp(us[-1])
        return {spec: s, "y" if kind == "bubble" else "x": other / other.sum()}

    return out


def _wilson_g(kind):
    def g(T, P, c, Tc, Pc, w):
        K = psat.wilson_K(T, P, Tc, Pc, w)
        return jnp.log(jnp.sum(c * K)) if kind == "bubble" else jnp.log(jnp.sum(c / K))

    return jax.jit(jax.value_and_grad(g))


_WILSON_VG = {k: _wilson_g(k) for k in ("bubble", "dew")}

_SAT_OUT = {(k, s): _sat_out(k, s) for k in ("bubble", "dew") for s in ("T", "P")}


def _flash_out(us, theta, T, P, z):
    x, y = _flash_xy(us[:-1], us[-1], z)
    return {"beta": us[-1], "x": x, "y": y}


class PropertyPackage:
    """A set of components, a phase-equilibrium method and its parameters."""

    def __init__(self, components: Sequence[Component], method: str, params: ParamSet):
        self.components = list(components)
        self.method = method
        self.params = params
        n = len(self.components)
        self._has_dippr = np.array([c.psat_coeffs is not None for c in self.components])
        self._dippr = jnp.asarray(
            [c.psat_coeffs if c.psat_coeffs is not None else (0.0,) * 5 for c in self.components]
        ).T
        self.n = n
        self._model = _Compiled(self._ln_K)

    def with_params(self, params: ParamSet) -> PropertyPackage:
        """Same components and method with different parameters, reusing compiled code.

        Useful for Monte Carlo, sensitivity studies and parameter regression."""
        new = copy.copy(self)
        new.params = params
        return new

    # ------------------------------------------------------------ constructors

    @staticmethod
    def _base_params(components: Sequence[Component]) -> ParamSet:
        p = ParamSet()
        p.set("Tc", [c.Tc for c in components])
        p.set("Pc", [c.Pc for c in components])
        p.set("omega", [c.omega for c in components])
        psat_f = []
        for c in components:
            src, rel = c.psat_value_source
            psat_f.append(Value(1.0, rel, src, f"Psat multiplier: {c.psat_ref} (default sigma)"))
        p.set("psat_f", psat_f)
        return p

    @classmethod
    def ideal(cls, names: Sequence[str | Component]) -> PropertyPackage:
        comps = [n if isinstance(n, Component) else Component.from_name(n) for n in names]
        return cls(comps, "ideal", cls._base_params(comps))

    @classmethod
    def nrtl(cls, names, b=None, alpha=None, a=None, source=Source.FITTED, ref=None):
        """NRTL + ideal gas. Without ``b``/``alpha``, binary parameters come from the
        ChemSep NRTL table shipped with ``thermo`` (Artistic License 2.0)."""
        comps = [n if isinstance(n, Component) else Component.from_name(n) for n in names]
        n = len(comps)
        if b is None:
            from thermo.interaction_parameters import IPDB

            cas = [c.cas for c in comps]
            b = IPDB.get_ip_asymmetric_matrix("ChemSep NRTL", cas, "bij")
            alpha = IPDB.get_ip_symmetric_matrix("ChemSep NRTL", cas, "alphaij")
            ref = ref or "ChemSep NRTL via thermo"
            for i in range(n):
                for j in range(i + 1, n):
                    if b[i][j] == 0.0 and b[j][i] == 0.0:
                        raise LookupError(f"no ChemSep NRTL data for {comps[i].name}/{comps[j].name}")
        ref = ref or "user supplied"
        a = np.zeros((n, n)) if a is None else np.asarray(a, float)
        b, alpha = np.asarray(b, float), np.asarray(alpha, float)
        p = cls._base_params(comps)
        off = ~np.eye(n, dtype=bool)
        mk = lambda m, sig: [
            [Value(m[i, j], sig(m[i, j]) if off[i, j] else 0.0, source if off[i, j] else
                   Source.MEASURED, ref if off[i, j] else "diagonal") for j in range(n)]
            for i in range(n)
        ]
        p.set("nrtl_a", mk(a, lambda v: 0.0))
        p.set("nrtl_b", mk(b, lambda v: BIP_REL_SIGMA * abs(v)))
        p.set("nrtl_alpha", mk(alpha, lambda v: ALPHA_SIGMA))
        p.sigma["nrtl_alpha"] = np.triu(p.sigma["nrtl_alpha"], 1)  # lower triangle unused
        return cls(comps, "nrtl", p)

    @classmethod
    def peng_robinson(cls, names, kij=None, source=Source.FITTED, ref=None):
        """Peng-Robinson for both phases. Without ``kij``, uses ChemSep PR via ``thermo``;
        pairs missing from the table get k_ij = 0, marked ASSUMED."""
        comps = [n if isinstance(n, Component) else Component.from_name(n) for n in names]
        n = len(comps)
        srcs = np.full((n, n), int(source))
        if kij is None:
            from thermo.interaction_parameters import IPDB

            kij = np.asarray(IPDB.get_ip_symmetric_matrix("ChemSep PR", [c.cas for c in comps], "kij"))
            srcs = np.where(kij == 0.0, int(Source.ASSUMED), int(Source.FITTED))
            ref = "ChemSep PR via thermo"
        kij = np.asarray(kij, float)
        p = cls._base_params(comps)
        p.set("kij", [[Value(kij[i, j], KIJ_SIGMA if i != j else 0.0,
                             Source(srcs[i, j]) if i != j else Source.MEASURED,
                             (ref or "user supplied") if i != j else "diagonal")
                       for j in range(n)] for i in range(n)])
        p.sigma["kij"] = np.triu(p.sigma["kij"], 1)  # lower triangle unused
        return cls(comps, "pr", p)

    # ------------------------------------------------------------ property functions

    def psat(self, theta, T):
        """Vapor pressures [Pa] of all components at T."""
        Tc, Pc, w = theta["Tc"], theta["Pc"], theta["omega"]
        lk = psat.lee_kesler(T, Tc, Pc, w)
        dp = psat.dippr101(T, *self._dippr)
        return theta["psat_f"] * jnp.where(self._has_dippr, dp, lk)

    def ln_gamma(self, theta, T, x):
        if self.method == "nrtl":
            alpha = _sym(theta["nrtl_alpha"])
            return nrtl.ln_gamma(T, x, theta["nrtl_a"], theta["nrtl_b"], alpha)
        return jnp.zeros_like(x)

    def _ln_K(self, theta, T, P, x, y):
        if self.method == "pr":
            args = (theta["Tc"], theta["Pc"], theta["omega"], _sym(theta["kij"]))
            return cubic.ln_phi(T, P, x, *args, "l") - cubic.ln_phi(T, P, y, *args, "v")
        return self.ln_gamma(theta, T, x) + jnp.log(self.psat(theta, T)) - jnp.log(P)

    # ------------------------------------------------------------ equilibrium

    def _wilson(self, T, P):
        th = self.params.means()
        return np.asarray(psat.wilson_K(T, P, th["Tc"], th["Pc"], th["omega"]))

    def _T_guess(self, P, comp, kind):
        """Bubble or dew temperature from Wilson K-values (solved exactly)."""
        th = self.params.means()
        c = jnp.asarray(comp)
        vg = _WILSON_VG[kind]
        Tsat = th["Tc"] / (1.0 - jnp.log(P / th["Pc"]) / (5.373 * (1 + th["omega"])))
        T0 = float(jnp.sum(c * Tsat))
        try:
            return _scalar_newton(
                partial(vg, P=P, c=c, Tc=th["Tc"], Pc=th["Pc"], w=th["omega"]), T0, lo=1.0
            )
        except ConvergenceError:
            return T0

    def _P_guess(self, T, comp, kind):
        K1 = self._wilson(T, 1.0)  # K at P = 1 Pa equals Psat in Pa
        c = np.asarray(comp)
        return float(np.sum(c * K1)) if kind == "bubble" else 1.0 / float(np.sum(c / K1))

    def _saturation(self, kind, spec, fixed, comp, uncertainty):
        comp = np.asarray(comp, float)
        if abs(comp.sum() - 1.0) > 1e-9:
            raise ValueError("composition must sum to 1")
        th0 = self.params.means()
        if spec == "T":
            s0 = self._T_guess(fixed, comp, kind)
            K0 = self._wilson(s0, fixed)
        else:
            P0 = self._P_guess(fixed, comp, kind)
            s0, K0 = np.log(P0), self._wilson(fixed, P0)
        u = solve_saturation(self._model, th0, kind, spec, fixed, comp, s0, K0)
        cj = jnp.asarray(comp)
        imp = self._model.implicit((kind, spec), _SAT_OUT[(kind, spec)])

        def out(theta):
            return imp(theta, jnp.asarray(u), fixed, cj)

        result = propagate(out, self.params) if uncertainty else out(th0)
        result["x" if kind == "bubble" else "y"] = list(comp)
        result["T" if spec == "P" else "P"] = fixed
        result["checks"] = self._check_saturation(th0, u, kind, spec, fixed, comp)
        return result

    def bubble_T(self, P, x, uncertainty=True):
        """Bubble temperature [K] and vapor composition at pressure P [Pa]."""
        return self._saturation("bubble", "T", float(P), x, uncertainty)

    def bubble_P(self, T, x, uncertainty=True):
        """Bubble pressure [Pa] and vapor composition at temperature T [K]."""
        return self._saturation("bubble", "P", float(T), x, uncertainty)

    def dew_T(self, P, y, uncertainty=True):
        """Dew temperature [K] and liquid composition at pressure P [Pa]."""
        return self._saturation("dew", "T", float(P), y, uncertainty)

    def dew_P(self, T, y, uncertainty=True):
        """Dew pressure [Pa] and liquid composition at temperature T [K]."""
        return self._saturation("dew", "P", float(T), y, uncertainty)

    def flash_TP(self, T, P, z, uncertainty=True):
        """Isothermal flash: vapor fraction and phase compositions."""
        z = np.asarray(z, float)
        T, P = float(T), float(P)
        th0 = self.params.means()
        u, single = solve_flash(self._model, th0, T, P, z, self._wilson(T, P))
        zj = jnp.asarray(z)

        if single is not None:
            phase = "vapor" if single == 1.0 else "liquid"
            result = {"beta": single, "x": list(z), "y": list(z)}
            result.update(phase=phase, T=T, P=P, checks={"mass_balance": 0.0})
            return result

        imp = self._model.implicit(("flash", "TP"), _flash_out)

        def out(theta):
            return imp(theta, jnp.asarray(u), T, P, zj)

        result = propagate(out, self.params) if uncertainty else out(th0)
        x, y = _flash_xy(jnp.asarray(u[:-1]), u[-1], zj)
        mb = float(jnp.max(jnp.abs((1 - u[-1]) * x + u[-1] * y - zj)))
        result.update(phase="two-phase", T=T, P=P, checks=self._check_flash(th0, u, T, P, zj, mb))
        return result

    # ------------------------------------------------------------ physics checks

    def _check_saturation(self, theta, u, kind, spec, fixed, comp):
        f, _ = self._model.fj((kind, spec))
        r = f(jnp.asarray(u), theta, fixed, jnp.asarray(comp))
        checks = {"max_residual": float(jnp.max(jnp.abs(r)))}
        if np.max(np.abs(u[:-1])) < 1e-4:
            raise RuntimeError("bubble/dew solver converged to the trivial solution K = 1")
        if checks["max_residual"] > 1e-8:
            raise RuntimeError(f"physics check failed: equilibrium residual {checks}")
        return checks

    def _check_flash(self, theta, u, T, P, z, mb):
        f, _ = self._model.fj(("flash", "TP"))
        r = f(jnp.asarray(u), theta, T, P, z)
        checks = {"max_residual": float(jnp.max(jnp.abs(r))), "mass_balance": mb}
        if checks["max_residual"] > 1e-8 or mb > 1e-10 or not 0.0 <= u[-1] <= 1.0:
            raise RuntimeError(f"physics check failed: {checks}")
        return checks
