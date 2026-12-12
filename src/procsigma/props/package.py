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
import math
from collections.abc import Sequence
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from procsigma.props import cubic, nrtl, psat
from procsigma.props.component import PSAT_REL_SIGMA, Component
from procsigma.props.equilibrium import (
    ConvergenceError,
    _Compiled,
    _flash_xy,
    _scalar_newton,
    lle_stability,
    solve_flash,
    solve_saturation,
    stability_test,
)
from procsigma.uncertainty import Estimate, ParamSet, propagate
from procsigma.value import Source, Value

# Defaults for binary parameters that come without a reported uncertainty.
BIP_REL_SIGMA = 0.05  # on NRTL b_ij
ALPHA_SIGMA = 0.02  # absolute, on NRTL alpha_ij
KIJ_SIGMA = 0.01  # absolute, on PR k_ij
CP_REL_SIGMA = 0.01  # ideal-gas heat capacity
# A DIPPR-101 fit used outside its temperature range is no longer a validated correlation.
EXTRAP_REL_SIGMA = 0.05


def _discrepancy_ln_gamma(delta, x):
    """Activity coefficients of the model-error term g^E/RT = delta * sum_{i<j} x_i x_j.

    It vanishes for pure components and obeys Gibbs-Duhem, so adding it keeps the model
    thermodynamically consistent. delta has mean 0; its sigma, calibrated on studies held
    out from the fit, stands for what the activity model and its data cannot explain."""
    s = jnp.sum(x)
    pair = 0.5 * (s**2 - jnp.sum(x**2))
    return delta * ((s - x) - pair)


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
        self._cp = jnp.asarray([c.cp_ig if c.cp_ig is not None else (np.nan,) * 5
                                for c in self.components]).T
        self._hv = jnp.asarray([c.hvap106 if c.hvap106 is not None else (np.nan,) * 5
                                for c in self.components]).T
        self.n = n
        self._model = _Compiled(self._ln_K, self._ln_phi)
        self._lle_model = _Compiled(self._ln_K_lle) if method != "pr" else None
        self._lngamma_jit = jax.jit(self.ln_gamma)
        self._shared: dict = {}  # compiled code shared with copies made by with_params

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
            src, rel, why, _ = c.psat_value_source
            psat_f.append(Value(1.0, rel, src, f"Psat multiplier: {c.psat_ref} ({why})"))
        p.set("psat_f", psat_f)
        p.set("cp_f", [Value(1.0, CP_REL_SIGMA, Source.CORRELATED,
                             "ideal-gas Cp multiplier: Poling polynomial via chemicals (default sigma)")
                       for _ in components])
        p.set("dhvap_f", [Value(1.0, c.hvap_value_source[0], Source.CORRELATED,
                                f"Hvap multiplier: Perry's DIPPR-106 via chemicals "
                                f"({c.hvap_value_source[1]})")
                          for c in components])
        p.set("gE_delta", [Value(0.0, 0.0, Source.MEASURED,
                                 "activity model error term (not calibrated: sigma 0)")])
        return p

    @classmethod
    def ideal(cls, names: Sequence[str | Component]) -> PropertyPackage:
        comps = [n if isinstance(n, Component) else Component.from_name(n) for n in names]
        return cls(comps, "ideal", cls._base_params(comps))

    @classmethod
    def nrtl(cls, names, b=None, alpha=None, a=None, source=Source.FITTED, ref=None):
        """NRTL + ideal gas. Without ``b``/``alpha``, binary parameters come from the
        ChemSep NRTL table shipped with ``thermo`` (license of the ChemSep tables not verified;
        they are loaded at run time, not copied into this repository)."""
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
            lng = nrtl.ln_gamma(T, x, theta["nrtl_a"], theta["nrtl_b"], alpha)
        else:
            lng = jnp.zeros_like(x)
        return lng + _discrepancy_ln_gamma(theta["gE_delta"][0], x)

    def _ln_K(self, theta, T, P, x, y):
        if self.method == "pr":
            args = (theta["Tc"], theta["Pc"], theta["omega"], _sym(theta["kij"]))
            return cubic.ln_phi(T, P, x, *args, "l") - cubic.ln_phi(T, P, y, *args, "v")
        return self.ln_gamma(theta, T, x) + jnp.log(self.psat(theta, T)) - jnp.log(P)

    def _ln_K_lle(self, theta, T, P, x, y):
        """Liquid-liquid distribution ratios K_i = x''_i / x'_i = gamma'_i / gamma''_i.

        Equal activities in both liquids; pressure drops out (incompressible liquids)."""
        return self.ln_gamma(theta, T, x) - self.ln_gamma(theta, T, y)

    # ------------------------------------------------------------ enthalpy (gamma-phi)

    def h_ig(self, theta, T):
        """Pure-component ideal-gas enthalpies [J/mol], relative to ideal gas at 298.15 K."""
        return theta["cp_f"] * psat.cp_ig_integral(T, *self._cp)

    def h_vapor(self, theta, T, y):
        """Molar enthalpy of the vapor [J/mol] (ideal gas)."""
        self._need_enthalpy()
        return y @ self.h_ig(theta, T)

    def h_liquid(self, theta, T, x):
        """Molar enthalpy of the liquid [J/mol]: ideal gas minus Hvap plus excess enthalpy,
        h^E = -R T^2 sum x_i d ln(gamma_i)/dT."""
        self._need_enthalpy()
        hvap = theta["dhvap_f"] * psat.dippr106(T, *self._hv)
        dlng_dT = jax.jacfwd(lambda t: self.ln_gamma(theta, t, x))(T)
        hE = -cubic.R * T**2 * (x @ dlng_dT)
        return x @ (self.h_ig(theta, T) - hvap) + hE

    def _need_enthalpy(self):
        if self.method == "pr":
            raise NotImplementedError("enthalpy departure functions for Peng-Robinson come later")
        missing = [c.name for c in self.components if c.cp_ig is None or c.hvap106 is None]
        if missing:
            raise LookupError(f"no ideal-gas Cp or Hvap correlation for {missing}")

    def _ln_phi(self, theta, T, P, comp, phase):
        """Log fugacity coefficients, with f_i = comp_i phi_i P in both phases."""
        if self.method == "pr":
            args = (theta["Tc"], theta["Pc"], theta["omega"], _sym(theta["kij"]))
            return cubic.ln_phi(T, P, comp, *args, phase)
        if phase == "v":
            return jnp.zeros_like(comp)
        return self.ln_gamma(theta, T, comp) + jnp.log(self.psat(theta, T)) - jnp.log(P)

    # ------------------------------------------------------------ validation and domain

    def _composition(self, comp, name="composition"):
        c = np.asarray(comp, float)
        if c.shape != (self.n,):
            raise ValueError(f"{name} must have {self.n} entries, got shape {c.shape}")
        if not np.all(np.isfinite(c)):
            raise ValueError(f"{name} must be finite, got {c}")
        if np.any(c < 0.0):
            raise ValueError(f"{name} must be non-negative, got {c}")
        if abs(c.sum() - 1.0) > 1e-8:
            raise ValueError(f"{name} must sum to 1, got sum {c.sum():.12g}")
        return c

    @staticmethod
    def _positive(v, name):
        v = float(v)
        if not (math.isfinite(v) and v > 0.0):
            raise ValueError(f"{name} must be finite and positive, got {v}")
        return v

    def _params_at(self, T):
        """Parameters valid at temperature T, plus warnings about the domain.

        Outside a DIPPR-101 fit's temperature range the vapor pressure is an
        extrapolation: its multiplier gets EXTRAP_REL_SIGMA and PREDICTED. Above a
        component's critical temperature, vapor pressure has no physical meaning.
        """
        warnings: list[str] = []
        if self.method == "pr":
            return self.params, warnings
        params = self.params
        for i, c in enumerate(self.components):
            if T > c.Tc.value:
                warnings.append(f"T = {T:.2f} K is above the critical temperature of {c.name} "
                                f"({c.Tc.value:.2f} K); its vapor pressure is extrapolated past Tc. "
                                "A Henry's law or EOS model is needed here.")
            if c.psat_range is not None and not c.psat_range[0] <= T <= c.psat_range[1]:
                lo, hi = c.psat_range
                warnings.append(f"T = {T:.2f} K is outside the vapor pressure fit for {c.name} "
                                f"({lo:.2f} to {hi:.2f} K); sigma widened to "
                                f"{EXTRAP_REL_SIGMA:.0%} and source set to PREDICTED.")
                if params is self.params:
                    params = copy.deepcopy(self.params)
                params.sigma["psat_f"][i] = max(params.sigma["psat_f"][i], EXTRAP_REL_SIGMA)
                params.source["psat_f"][i] = max(params.source["psat_f"][i], int(Source.PREDICTED))
                params.ref["psat_f"][i] = f"{params.ref['psat_f'][i]}; extrapolated"
                continue
            checked = c.psat_value_source[3]
            if checked is not None and not checked[0] <= T <= checked[1]:
                # Inside the fit's range but outside where its sigma was checked.
                if params is self.params:
                    params = copy.deepcopy(self.params)
                params.sigma["psat_f"][i] = max(params.sigma["psat_f"][i], PSAT_REL_SIGMA)
                params.ref["psat_f"][i] = f"{params.ref['psat_f'][i]}; outside checked range"
        return params, warnings

    def _params_over(self, T_lo, T_hi):
        """Parameters valid over a temperature range [T_lo, T_hi], plus warnings.

        Applies ``_params_at`` at both ends (the domains are intervals, so the ends are
        enough) and keeps the wider sigma and weaker source of the two. Also checks the
        DIPPR-106 heat of vaporization range, which only matters where enthalpy is used.
        """
        lo, w_lo = self._params_at(float(T_lo))
        hi, w_hi = self._params_at(float(T_hi))
        params = copy.deepcopy(lo)
        for k in params.sigma:
            params.sigma[k] = np.maximum(lo.sigma[k], hi.sigma[k])
            params.source[k] = np.maximum(lo.source[k], hi.source[k])
            params.ref[k] = np.where(hi.sigma[k] > lo.sigma[k], hi.ref[k], lo.ref[k])
        warnings = list(dict.fromkeys(w_lo + w_hi))
        for i, c in enumerate(self.components):
            r = c.hvap_range
            if r is not None and (T_lo < r[0] or T_hi > r[1]):
                warnings.append(f"{T_lo:.2f} to {T_hi:.2f} K reaches outside the heat of "
                                f"vaporization fit for {c.name} ({r[0]:.2f} to {r[1]:.2f} K); "
                                f"sigma widened to {EXTRAP_REL_SIGMA:.0%} and source set to "
                                "PREDICTED.")
                params.sigma["dhvap_f"][i] = max(params.sigma["dhvap_f"][i], EXTRAP_REL_SIGMA)
                params.source["dhvap_f"][i] = max(params.source["dhvap_f"][i],
                                                  int(Source.PREDICTED))
                params.ref["dhvap_f"][i] = f"{params.ref['dhvap_f'][i]}; extrapolated"
        return params, warnings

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
        comp = self._composition(comp, "x" if kind == "bubble" else "y")
        fixed = self._positive(fixed, "P" if spec == "T" else "T")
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

        checks = self._check_saturation(th0, u, kind, spec, fixed, comp)
        params, warnings = self._params_at(float(u[-1]) if spec == "T" else fixed)
        result = propagate(out, params) if uncertainty else out(th0)
        result["x" if kind == "bubble" else "y"] = list(comp)
        result["T" if spec == "P" else "P"] = fixed
        result["checks"] = checks
        result["warnings"] = warnings
        return result

    def _saturation_fn(self, kind, spec, fixed, comp):
        """Solve once at the current parameters; return ``theta -> outputs`` that is
        exact in value at those parameters and carries exact first derivatives."""
        comp = self._composition(comp, "x" if kind == "bubble" else "y")
        fixed = self._positive(fixed, "P" if spec == "T" else "T")
        th0 = self.params.means()
        if spec == "T":
            s0 = self._T_guess(fixed, comp, kind)
            K0 = self._wilson(s0, fixed)
        else:
            P0 = self._P_guess(fixed, comp, kind)
            s0, K0 = np.log(P0), self._wilson(fixed, P0)
        u = solve_saturation(self._model, th0, kind, spec, fixed, comp, s0, K0)
        imp = self._model.implicit((kind, spec), _SAT_OUT[(kind, spec)])
        cj, uj = jnp.asarray(comp), jnp.asarray(u)
        return lambda theta: imp(theta, uj, fixed, cj)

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
        """Isothermal flash: vapor fraction, phase compositions and physics checks.

        A single-phase answer from successive substitution is confirmed with a
        tangent-plane stability test against the other phase. If the test finds the
        feed unstable, the flash restarts from the test's K-values. Single-phase
        results also report the margin to the phase boundary (bubble or dew
        temperature minus T) with its uncertainty, and the probability that the
        phase label is right. Liquid-liquid splits are not checked here; use lle_TP.
        """
        z = self._composition(z, "z")
        T, P = self._positive(T, "T"), self._positive(P, "P")
        th0 = self.params.means()
        Kw = self._wilson(T, P)
        u, single = solve_flash(self._model, th0, T, P, z, Kw)
        stability = None
        if single is not None:
            feed = "v" if single == 1.0 else "l"
            stable, tm, K_trial = stability_test(self._model, th0, T, P, z, feed, Kw)
            stability = {"feed_phase": feed, "tm": tm, "stable": stable}
            if not stable:
                u, single = solve_flash(self._model, th0, T, P, z, K_trial)
                if single is not None:
                    raise ConvergenceError(
                        "stability test says two phases but the flash found one; "
                        f"T = {T} K, P = {P} Pa, z = {z}")
        params, warnings = self._params_at(T)
        zj = jnp.asarray(z)

        if single is not None:
            return self._single_phase(T, P, z, single, stability, warnings, uncertainty)

        imp = self._model.implicit(("flash", "TP"), _flash_out)

        def out(theta):
            return imp(theta, jnp.asarray(u), T, P, zj)

        result = propagate(out, params) if uncertainty else out(th0)
        x, y = _flash_xy(jnp.asarray(u[:-1]), u[-1], zj)
        mb = float(jnp.max(jnp.abs((1 - u[-1]) * x + u[-1] * y - zj)))
        checks = self._check_flash(th0, u, T, P, zj, mb)
        if stability is not None:
            checks["stability"] = stability
        result.update(phase="two-phase", T=T, P=P, checks=checks, warnings=warnings)
        return result

    def lle_TP(self, T, z, uncertainty=True):
        """Liquid-liquid split of a liquid feed at temperature T [K].

        Activity-coefficient methods only; pressure does not enter (incompressible
        liquids). The tangent-plane test decides whether the feed splits. For two
        liquids, ``x_I`` is the phase richer in the first component, ``x_II`` the
        other, and ``beta`` the mole fraction of the feed in phase II. Every output
        carries uncertainty from the same implicit step as the VLE flash. The vapor
        phase is not considered: check separately that T is below the bubble point.
        """
        z = self._composition(z, "z")
        T = self._positive(T, "T")
        th0 = self.params.means()
        solved = self._lle_solve(T, z, th0)
        if solved is None:
            def exact(v):
                val = Value(float(v), 0.0, Source.MEASURED,
                            "single liquid phase (liquid-liquid stability test passed)")
                return Estimate(val, ()) if uncertainty else float(v)

            stability = lle_stability(self._lngamma_jit, th0, T, z)
            return {"phase": "one liquid", "T": T, "beta": exact(0.0),
                    "x_I": [exact(v) for v in z], "x_II": [exact(v) for v in z],
                    "checks": {"stability": {"tm": stability[1], "stable": True}},
                    "warnings": []}
        out, checks = solved
        params, warnings = self._params_at(T)
        result = propagate(out, params) if uncertainty else out(th0)
        result.update(phase="two liquids", T=T, checks=checks, warnings=warnings)
        return result

    def _lle_solve(self, T, z, th0):
        """Solve the two-liquid split once. Returns None for one liquid, else
        ``(theta -> {beta, x_I, x_II}, checks)`` exact at th0 with exact derivatives."""
        if self._lle_model is None:
            raise NotImplementedError("liquid-liquid equilibrium needs an activity "
                                      "coefficient method (nrtl or ideal)")
        stable, tm, K = lle_stability(self._lngamma_jit, th0, T, z)
        if stable:
            return None
        u, single = solve_flash(self._lle_model, th0, T, 1.0, z, K)
        if single is not None:
            raise ConvergenceError("liquid-liquid stability test says two liquids but the "
                                   f"flash found one; T = {T} K, z = {z}")
        zj = jnp.asarray(z)
        x, y = _flash_xy(jnp.asarray(u[:-1]), u[-1], zj)
        swap = float(y[0]) > float(x[0])  # phase I = richer in the first component
        imp = self._lle_model.implicit(("flash", "TP"), _flash_out)
        uj = jnp.asarray(u)

        def out(theta):
            r = imp(theta, uj, T, 1.0, zj)
            if swap:
                return {"beta": 1.0 - r["beta"], "x_I": r["y"], "x_II": r["x"]}
            return {"beta": r["beta"], "x_I": r["x"], "x_II": r["y"]}

        f, _ = self._lle_model.fj(("flash", "TP"))
        res = float(jnp.max(jnp.abs(f(uj, th0, T, 1.0, zj))))
        mb = float(jnp.max(jnp.abs((1 - u[-1]) * x + u[-1] * y - zj)))
        checks = {"max_residual": res, "mass_balance": mb,
                  "stability": {"tm": tm, "stable": False},
                  "phases_distinct": float(jnp.max(jnp.abs(x - y)))}
        if res > 1e-8 or mb > 1e-10 or checks["phases_distinct"] < 1e-6:
            raise RuntimeError(f"physics check failed: {checks}")
        return out, checks

    def _unstable_ranges(self, T, th0=None):
        """Ranges ``(lo, hi)`` of first-component mole fraction on a 100-point grid where
        the stability test says a binary feed splits into two liquids at T. More than one
        range means the model predicts more than one miscibility gap at T."""
        if self.n != 2:
            raise ValueError("mutual_solubility is for binaries; use lle_TP for mixtures")
        th0 = self.params.means() if th0 is None else th0
        grid = np.linspace(0.005, 0.995, 100)
        flags = [not lle_stability(self._lngamma_jit, th0, float(T), np.array([z1, 1 - z1]))[0]
                 for z1 in grid]
        ranges, start = [], None
        for i, unstable in enumerate(flags + [False]):
            if unstable and start is None:
                start = i
            elif not unstable and start is not None:
                ranges.append((float(grid[start]), float(grid[i - 1])))
                start = None
        return ranges

    def _gap_feed(self, T, th0=None):
        """A binary feed inside the miscibility gap at T, found with the stability test.

        The feed is the midpoint of an unstable range, so it always splits. If the model
        predicts more than one gap at T, the widest range is used (see
        ``mutual_solubility``)."""
        return self._widest_gap_feed(T, self._unstable_ranges(T, th0))

    @staticmethod
    def _widest_gap_feed(T, ranges):
        if not ranges:
            raise LookupError(f"no liquid-liquid split at T = {T} K for this model")
        lo, hi = max(ranges, key=lambda r: r[1] - r[0])
        z1 = 0.5 * (lo + hi)
        return np.array([z1, 1.0 - z1])

    def mutual_solubility(self, T, uncertainty=True):
        """Binary liquid-liquid compositions at T [K]: finds a feed inside the miscibility
        gap with the stability test, then splits it. Raises LookupError if the pair is
        fully miscible at T according to the model.

        Some parameter sets give two separate gaps at one temperature. Then the widest
        unstable range is split and the result carries a warning naming every range, so
        the second gap is never hidden."""
        ranges = self._unstable_ranges(T)
        r = self.lle_TP(T, self._widest_gap_feed(T, ranges), uncertainty=uncertainty)
        if len(ranges) > 1:
            shown = ", ".join(f"{lo:.3f} to {hi:.3f}" for lo, hi in ranges)
            r["warnings"] = list(r.get("warnings", [])) + [
                (f"the model predicts {len(ranges)} liquid-liquid gaps at T = {T} K "
                 f"(unstable first-component fractions {shown}); the widest is reported")]
        return r

    def _mutual_solubility_fn(self, T, feed=None):
        """``theta -> {beta, x_I, x_II}`` at T, solved once at the current parameters.

        ``feed``, if given, is tried first (e.g. the gap midpoint from a nearby
        parameter set); the gap is searched again only if it no longer splits."""
        th0 = self.params.means()
        solved = None
        if feed is not None:
            solved = self._lle_solve(float(T), np.asarray(feed, float), th0)
        if solved is None:
            solved = self._lle_solve(float(T), self._gap_feed(T, th0), th0)
        if solved is None:
            raise LookupError(f"no liquid-liquid split at T = {T} K for this model")
        return solved[0]

    # ------------------------------------------------------------ vapor + two liquids

    def hetero_bubble_T(self, P, z, uncertainty=True):
        """Temperature [K] at which a feed that splits into two liquids starts to boil at
        P [Pa], with both liquids (``x_I``, ``x_II``) and the vapor ``y``. See
        ``procsigma.props.vlle``."""
        from procsigma.props import vlle

        return vlle.hetero_bubble(self, P, z, uncertainty=uncertainty)

    def three_phase_point(self, P, uncertainty=True):
        """Binary vapor + two-liquid point at P [Pa] (heterogeneous azeotrope)."""
        from procsigma.props import vlle

        return vlle.three_phase_point(self, P, uncertainty=uncertainty)

    def phase_split(self, T, P, z, uncertainty=True):
        """Which phases are present at T [K], P [Pa]: vapor, liquid, two liquids,
        vapor + liquid or vapor + two liquids, each tested against the phase it lacks."""
        from procsigma.props import vlle

        return vlle.phase_split(self, T, P, z, uncertainty=uncertainty)

    def _single_phase(self, T, P, z, beta, stability, warnings, uncertainty):
        phase = "vapor" if beta == 1.0 else "liquid"
        ref = f"single {phase} phase (stability test passed): equals feed"

        def exact(v):
            val = Value(float(v), 0.0, Source.MEASURED, ref)
            return Estimate(val, ()) if uncertainty else float(v)

        result = {"beta": exact(beta), "x": [exact(v) for v in z], "y": [exact(v) for v in z]}
        result.update(phase=phase, T=T, P=P, warnings=list(warnings))
        checks = {"mass_balance": 0.0, "stability": stability}
        # How far, and how surely, the state is from the phase boundary.
        margin = prob = None
        try:
            if phase == "liquid":
                Tb = self.bubble_T(P, z, uncertainty=uncertainty)
                margin = Tb["T"].value - T if uncertainty else Tb["T"] - T
            else:
                Td = self.dew_T(P, z, uncertainty=uncertainty)
                margin = T - Td["T"].value if uncertainty else T - Td["T"]
        except (ConvergenceError, RuntimeError) as err:
            result["warnings"].append(f"phase boundary not found ({err}); no phase margin")
        if margin is not None and uncertainty:
            prob = 1.0 if margin.sigma == 0 else 0.5 * (1 + math.erf(margin.value / margin.sigma
                                                                       / math.sqrt(2)))
        result["boundary_margin_K"] = margin
        result["phase_probability"] = prob
        result["checks"] = checks
        return result

    # ------------------------------------------------------------ physics checks

    def _check_saturation(self, theta, u, kind, spec, fixed, comp):
        f, _ = self._model.fj((kind, spec))
        r = f(jnp.asarray(u), theta, fixed, jnp.asarray(comp))
        checks = {"max_residual": float(jnp.max(jnp.abs(r)))}
        # K = 1 is a real answer for a pure component or at an azeotrope. It is only a
        # false (trivial) root when an EOS gives both phases the same density.
        if self.method == "pr" and np.max(np.abs(u[:-1])) < 1e-4:
            T, P = (u[-1], fixed) if spec == "T" else (fixed, float(np.exp(u[-1])))
            m = theta
            args = (m["Tc"], m["Pc"], m["omega"], _sym(m["kij"]))
            c = jnp.asarray(comp)
            Vl = float(cubic.molar_volume(T, P, c, *args, "l"))
            Vv = float(cubic.molar_volume(T, P, c, *args, "v"))
            if abs(Vv - Vl) < 1e-6 * Vv:
                raise RuntimeError("bubble/dew solver converged to the trivial solution: "
                                   "both phases have the same density")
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
