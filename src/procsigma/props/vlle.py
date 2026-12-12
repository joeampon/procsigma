"""Vapor-liquid-liquid equilibrium for activity-coefficient methods (NRTL or ideal, ideal gas).

Three calculations, each solved in plain Python at fixed parameters and then differentiated
exactly with one implicit Newton step (see ``procsigma.props.equilibrium``):

- ``hetero_bubble``: the temperature at which a feed that splits into two liquids starts to
  boil at pressure P, with both liquids and the first bubble of vapor. For a binary inside
  the miscibility gap this is the three-phase (heterogeneous azeotrope) point, and it does
  not depend on the feed.
- ``flash3``: an isothermal three-phase flash (vapor + two liquids), with the vapor and
  second-liquid fractions. For a binary at fixed T and P three phases coexist only at one
  temperature (phase rule), so ``flash3`` is for three or more components.
- ``phase_split``: decides which phases are present at T, P (vapor, liquid, two liquids,
  vapor + liquid, or vapor + two liquids) by testing each candidate against the phase it
  lacks, and returns the result with uncertainty.

Liquid fugacity: f_i = x_i gamma_i Psat_i; vapor: f_i = y_i P (ideal gas, no Poynting).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from procsigma.props.equilibrium import (
    ConvergenceError,
    _newton,
    implicit_step,
    lle_stability,
    stability_test,
)
from procsigma.uncertainty import propagate

# ---------------------------------------------------------------- residuals


def _split(lnK2, beta, z):
    """Liquid I and liquid II from the liquid-liquid ratio K2 = x_II / x_I and beta = II share."""
    K2 = jnp.exp(lnK2)
    x1 = z / (1.0 + beta * (K2 - 1.0))
    return x1, K2 * x1


def _hetero_bubble_res(pkg):
    """u = [ln K2 (n), beta, T]; args (P, z)."""

    def res(u, theta, P, z):
        n = z.shape[0]
        lnK2, beta, T = u[:n], u[n], u[n + 1]
        x1, x2 = _split(lnK2, beta, z)
        lg1 = pkg.ln_gamma(theta, T, x1)
        lg2 = pkg.ln_gamma(theta, T, x2)
        s = jnp.sum(x1 * jnp.exp(lg1) * pkg.psat(theta, T)) / P
        return jnp.concatenate([lnK2 - (lg1 - lg2), jnp.array([jnp.sum(x2 - x1), jnp.log(s)])])

    return res


def _hetero_bubble_out(pkg):
    def out(u, theta, P, z):
        n = z.shape[0]
        lnK2, beta, T = u[:n], u[n], u[n + 1]
        x1, x2 = _split(lnK2, beta, z)
        y = x1 * jnp.exp(pkg.ln_gamma(theta, T, x1)) * pkg.psat(theta, T) / P
        return {"T": T, "beta": beta, "x_I": x1, "x_II": x2, "y": y / jnp.sum(y)}

    return out


def _three(lnKV, lnK2, bV, b2, z):
    """Reference liquid I, vapor y = KV x_I, liquid II x_II = K2 x_I."""
    KV, K2 = jnp.exp(lnKV), jnp.exp(lnK2)
    x1 = z / (1.0 + bV * (KV - 1.0) + b2 * (K2 - 1.0))
    return x1, KV * x1, K2 * x1


def _flash3_res(pkg):
    """u = [ln KV (n), ln K2 (n), beta_V, beta_II]; args (T, P, z)."""

    def res(u, theta, T, P, z):
        n = z.shape[0]
        lnKV, lnK2, bV, b2 = u[:n], u[n:2 * n], u[2 * n], u[2 * n + 1]
        x1, y, x2 = _three(lnKV, lnK2, bV, b2, z)
        lg1 = pkg.ln_gamma(theta, T, x1)
        lg2 = pkg.ln_gamma(theta, T, x2)
        lnps = jnp.log(pkg.psat(theta, T))
        return jnp.concatenate([lnKV - (lg1 + lnps - jnp.log(P)), lnK2 - (lg1 - lg2),
                                jnp.array([jnp.sum(y - x1), jnp.sum(x2 - x1)])])

    return res


def _flash3_out(u, theta, T, P, z):
    n = z.shape[0]
    x1, y, x2 = _three(u[:n], u[n:2 * n], u[2 * n], u[2 * n + 1], z)
    return {"beta_V": u[2 * n], "beta_II": u[2 * n + 1], "x_I": x1, "x_II": x2, "y": y}


class _VLLE:
    """Jitted residuals, Jacobians and implicit steps for one package (shared by copies)."""

    def __init__(self, pkg):
        hb = _hetero_bubble_res(pkg)
        f3 = _flash3_res(pkg)
        hb_out = _hetero_bubble_out(pkg)
        self.hb_f, self.hb_j = jax.jit(hb), jax.jit(jax.jacfwd(hb))
        self.f3_f, self.f3_j = jax.jit(f3), jax.jit(jax.jacfwd(f3))
        self.hb_imp = jax.jit(lambda th, u, P, z: hb_out(implicit_step(hb, u, th, P, z), th, P, z))
        self.f3_imp = jax.jit(lambda th, u, T, P, z: _flash3_out(implicit_step(f3, u, th, T, P, z),
                                                                 th, T, P, z))


def _compiled(pkg) -> _VLLE:
    if pkg.method == "pr":
        raise NotImplementedError("vapor-liquid-liquid equilibrium needs an activity "
                                  "coefficient method (nrtl or ideal)")
    if "vlle" not in pkg._shared:  # shared with copies made by with_params
        pkg._shared["vlle"] = _VLLE(pkg)
    return pkg._shared["vlle"]


# ---------------------------------------------------------------- helpers


def _lle_at(pkg, T, z, th0, K=None):
    """Two-liquid split at T as (lnK2, beta), or None if the feed is one liquid."""
    if K is None:
        stable, _, K = lle_stability(pkg._lngamma_jit, th0, T, z)
        if stable:
            return None
    from procsigma.props.equilibrium import solve_flash

    u, single = solve_flash(pkg._lle_model, th0, T, 1.0, z, K)
    if single is not None:
        return None
    return u[:-1], u[-1]


def _bubble_sum(pkg, th0, T, P, x1):
    return float(jnp.sum(x1 * jnp.exp(pkg._lngamma_jit(th0, T, jnp.asarray(x1)))
                         * pkg.psat(th0, T)) / P)


def _label(x1, x2, beta):
    """Phase I is the liquid richer in the first component."""
    if float(x2[0]) > float(x1[0]):
        return x2, x1, 1.0 - beta, True
    return x1, x2, beta, False


# ---------------------------------------------------------------- heterogeneous bubble point


def solve_hetero_bubble(pkg, P, z, T0=None):
    """Solve the heterogeneous bubble point at fixed parameters. Returns u."""
    c = _compiled(pkg)
    th0 = pkg.params.means()
    z = np.asarray(z, float)
    zj = jnp.asarray(z)
    T = float(T0) if T0 is not None else float(pkg._T_guess(P, z, "bubble"))
    # Outer secant on T: at each T split the feed into two liquids, then check sum(y).
    s = None
    for _ in range(12):  # the start may lie above the liquid-liquid gap: step down
        s = _lle_at(pkg, T, z, th0)
        if s is not None:
            break
        T -= 5.0
    if s is None:
        raise ConvergenceError("feed does not split into two liquids near its boiling range; "
                               "no heterogeneous bubble point")
    prev = None
    good = T
    for _ in range(80):
        s = _lle_at(pkg, T, z, th0)
        if s is None:  # stepped out of the gap: go halfway back to the last split
            T = 0.5 * (T + good)
            continue
        split, good = s, T
        x1, _ = _split(jnp.asarray(s[0]), s[1], zj)
        g = np.log(_bubble_sum(pkg, th0, T, P, np.asarray(x1)))
        if abs(g) < 1e-9:
            break
        if prev is None:
            T_new = T - np.sign(g) * 2.0
        else:
            Tp, gp = prev
            T_new = T - g * (T - Tp) / (g - gp) if g != gp else T - np.sign(g)
            T_new = float(np.clip(T_new, T - 15.0, T + 15.0))
        prev = (T, g)
        T = T_new
    else:
        raise ConvergenceError("heterogeneous bubble point: temperature search did not converge")
    T = good
    u0 = np.r_[split[0], split[1], T]
    max_step = np.r_[np.full(len(z), 0.5), 0.1, 5.0]
    u = _newton(c.hb_f, c.hb_j, u0, th0, (P, zj), max_step)
    if not 0.0 < u[len(z)] < 1.0:
        raise ConvergenceError("heterogeneous bubble point left the two-liquid region")
    return u


def hetero_bubble(pkg, P, z, uncertainty=True, T0=None):
    """Heterogeneous bubble point of a two-liquid feed at P [Pa]: T, both liquids, vapor."""
    z = pkg._composition(z, "z")
    P = pkg._positive(P, "P")
    c = _compiled(pkg)
    th0 = pkg.params.means()
    u = solve_hetero_bubble(pkg, P, z, T0)
    zj, uj = jnp.asarray(z), jnp.asarray(u)
    n = len(z)
    swap = _label(*_split(uj[:n], u[n], zj), u[n])[3]

    def out(theta):
        r = c.hb_imp(theta, uj, P, zj)
        if swap:
            r = {**r, "x_I": r["x_II"], "x_II": r["x_I"], "beta": 1.0 - r["beta"]}
        return r

    res = float(np.max(np.abs(np.asarray(c.hb_f(uj, th0, P, zj)))))
    x1, x2 = _split(uj[:n], u[n], zj)
    checks = {"max_residual": res,
              "mass_balance": float(jnp.max(jnp.abs((1 - u[n]) * x1 + u[n] * x2 - zj))),
              "phases_distinct": float(jnp.max(jnp.abs(x1 - x2)))}
    if res > 1e-8 or checks["mass_balance"] > 1e-10 or checks["phases_distinct"] < 1e-6:
        raise RuntimeError(f"physics check failed: {checks}")
    params, warnings = pkg._params_at(float(u[n + 1]))
    result = propagate(out, params) if uncertainty else out(th0)
    result.update(phase="vapor + two liquids (bubble)", P=P, checks=checks, warnings=warnings)
    return result


def three_phase_point(pkg, P, uncertainty=True):
    """Binary three-phase point at P [Pa]: temperature, both liquids and the vapor.

    This is the heterogeneous azeotrope when the vapor lies between the two liquids
    (``result["heteroazeotrope"]``)."""
    if pkg.n != 2:
        raise ValueError("three_phase_point is for binaries; use hetero_bubble for mixtures")
    _compiled(pkg)  # activity-coefficient methods only
    P = pkg._positive(P, "P")
    th0 = pkg.params.means()
    # A feed inside the gap at a temperature near the expected point.
    T0 = float(pkg._T_guess(P, np.array([0.5, 0.5]), "bubble"))
    feed = None
    for T in (T0, T0 - 10.0, T0 - 20.0, T0 + 5.0, 298.15):
        try:
            feed = pkg._gap_feed(T, th0)
            break
        except LookupError:
            continue
    if feed is None:
        raise LookupError("no liquid-liquid gap near the boiling range for this model")
    r = hetero_bubble(pkg, P, feed, uncertainty=uncertainty, T0=T)
    val = (lambda e: e.value.value) if uncertainty else float
    xI, xII, y = val(r["x_I"][0]), val(r["x_II"][0]), val(r["y"][0])
    r["heteroazeotrope"] = bool(min(xI, xII) < y < max(xI, xII))
    r["phase"] = "vapor + two liquids"
    return r


def three_phase_fn(pkg, P, feed=None, T0=None):
    """``(theta -> {T, beta, x_I, x_II, y}, feed, T)`` for a binary's three-phase point at P,
    solved once at the current parameters; exact there, with exact first derivatives.
    ``feed`` and ``T0`` (from a nearby parameter set) are tried first. Used by fits."""
    c = _compiled(pkg)
    th0 = pkg.params.means()
    u = None
    if feed is not None:
        try:
            u = solve_hetero_bubble(pkg, P, feed, T0)
        except (ConvergenceError, RuntimeError, np.linalg.LinAlgError):
            u = None
    if u is None:
        T0 = float(pkg._T_guess(P, np.array([0.5, 0.5]), "bubble"))
        for T in (T0, T0 - 10.0, T0 - 20.0, T0 + 5.0, 298.15):
            try:
                feed = pkg._gap_feed(T, th0)
                break
            except LookupError:
                continue
        else:
            raise LookupError("no liquid-liquid gap near the boiling range for this model")
        u = solve_hetero_bubble(pkg, P, feed, T)
    zj, uj = jnp.asarray(feed), jnp.asarray(u)
    swap = _label(*_split(uj[:2], u[2], zj), u[2])[3]

    def out(theta):
        r = c.hb_imp(theta, uj, P, zj)
        if swap:
            r = {**r, "x_I": r["x_II"], "x_II": r["x_I"], "beta": 1.0 - r["beta"]}
        return r

    x1, x2 = _split(uj[:2], u[2], zj)
    return out, np.asarray(0.5 * (x1 + x2)), float(u[3])


# ---------------------------------------------------------------- three-phase flash


def _rr3(KV, K2, z, b0=(0.3, 0.3)):
    """Three-phase Rachford-Rice: (beta_V, beta_II) with all compositions positive."""
    b = np.array(b0, float)
    A = np.vstack([KV - 1.0, K2 - 1.0])
    for _ in range(200):
        D = 1.0 + A.T @ b
        if np.any(D <= 0):
            raise ConvergenceError("three-phase Rachford-Rice left the feasible region")
        F = A @ (z / D)
        if np.max(np.abs(F)) < 1e-13:
            return b
        Jm = -(A * (z / D**2)) @ A.T
        db = np.linalg.solve(Jm, -F)
        t = 1.0
        while np.any(1.0 + A.T @ (b + t * db) <= 0):
            t *= 0.5
            if t < 1e-12:
                raise ConvergenceError("three-phase Rachford-Rice step failed")
        b = b + t * db
    raise ConvergenceError("three-phase Rachford-Rice did not converge")


def solve_flash3(pkg, T, P, z, KV0, K20):
    """Three-phase flash at fixed parameters. Returns u, or None if a phase vanishes."""
    c = _compiled(pkg)
    th0 = pkg.params.means()
    z = np.asarray(z, float)
    KV, K2 = np.asarray(KV0, float), np.asarray(K20, float)
    b = (0.3, 0.3)
    lnps = np.log(np.asarray(pkg.psat(th0, T)))
    for _ in range(500):
        try:
            b = _rr3(KV, K2, z, b)
        except (ConvergenceError, np.linalg.LinAlgError):
            return None
        D = 1.0 + b[0] * (KV - 1.0) + b[1] * (K2 - 1.0)
        x1 = z / D
        x2 = K2 * x1
        x1n, x2n = x1 / x1.sum(), x2 / x2.sum()
        lg1 = np.asarray(pkg._lngamma_jit(th0, T, jnp.asarray(x1n)))
        lg2 = np.asarray(pkg._lngamma_jit(th0, T, jnp.asarray(x2n)))
        KV_new = np.exp(lg1 + lnps - np.log(P))
        K2_new = np.exp(lg1 - lg2)
        done = max(np.max(np.abs(np.log(KV_new / KV))), np.max(np.abs(np.log(K2_new / K2)))) < 1e-10
        KV, K2 = KV_new, K2_new
        if done:
            break
    if not (0.0 < b[0] < 1.0 and 0.0 < b[1] < 1.0 and b[0] + b[1] < 1.0):
        return None
    u0 = np.r_[np.log(KV), np.log(K2), b]
    n = len(z)
    try:
        u = _newton(c.f3_f, c.f3_j, u0, th0, (T, P, jnp.asarray(z)),
                    np.r_[np.full(2 * n, 0.5), 0.05, 0.05])
    except (ConvergenceError, np.linalg.LinAlgError):
        return None
    bV, b2 = u[2 * n], u[2 * n + 1]
    if not (0.0 < bV < 1.0 and 0.0 < b2 < 1.0 and bV + b2 < 1.0):
        return None
    if np.max(np.abs(u[n:2 * n])) < 1e-6:  # the two liquids are the same phase
        return None
    return u


def flash3(pkg, T, P, z, KV0, K20, uncertainty=True):
    """Three-phase result with uncertainty from a converged ``solve_flash3`` start."""
    c = _compiled(pkg)
    th0 = pkg.params.means()
    u = solve_flash3(pkg, T, P, z, KV0, K20)
    if u is None:
        return None
    zj, uj = jnp.asarray(z), jnp.asarray(u)
    n = len(z)
    x1, y, x2 = _three(uj[:n], uj[n:2 * n], u[2 * n], u[2 * n + 1], zj)
    swap = float(x2[0]) > float(x1[0])

    def out(theta):
        r = c.f3_imp(theta, uj, T, P, zj)
        bL = 1.0 - r["beta_V"] - r["beta_II"]
        if swap:
            return {"beta_V": r["beta_V"], "beta_II": bL, "x_I": r["x_II"], "x_II": r["x_I"],
                    "y": r["y"]}
        return r

    res = float(np.max(np.abs(np.asarray(c.f3_f(uj, th0, T, P, zj)))))
    bV, b2 = u[2 * n], u[2 * n + 1]
    mb = float(jnp.max(jnp.abs((1 - bV - b2) * x1 + bV * y + b2 * x2 - zj)))
    checks = {"max_residual": res, "mass_balance": mb,
              "phases_distinct": float(jnp.max(jnp.abs(x1 - x2)))}
    if res > 1e-8 or mb > 1e-10:
        raise RuntimeError(f"physics check failed: {checks}")
    params, warnings = pkg._params_at(T)
    result = propagate(out, params) if uncertainty else out(th0)
    result.update(phase="vapor + two liquids", T=T, P=P, checks=checks, warnings=warnings)
    return result


# ---------------------------------------------------------------- phase split


def _gibbs(pkg, th0, T, P, phases):
    """G / (n R T) up to a constant shared by all candidates: sum beta sum c ln f."""
    lnps = np.log(np.asarray(pkg.psat(th0, T)))
    g = 0.0
    for kind, beta, comp in phases:
        comp = np.asarray(comp, float)
        pos = comp > 0
        if kind == "v":
            lnf = np.log(np.where(pos, comp, 1.0)) + np.log(P)
        else:
            lnf = (np.log(np.where(pos, comp, 1.0))
                   + np.asarray(pkg._lngamma_jit(th0, T, jnp.asarray(comp))) + lnps)
        g += beta * float(np.sum(np.where(pos, comp * lnf, 0.0)))
    return g


def _as_float(v):
    return float(v.value.value) if hasattr(v, "value") else float(v)


def phase_split(pkg, T, P, z, uncertainty=True):
    """Phases present at T [K], P [Pa] for feed z, with compositions and uncertainty.

    Candidates are the vapor-liquid flash and the liquid-liquid split. Each is tested
    against the phase it lacks: the liquid of a vapor-liquid answer for a second liquid,
    and a liquid of a two-liquid answer for a vapor. If neither passes, a three-phase
    flash is tried (three or more components). The result has ``phase`` in
    {"vapor", "liquid", "vapor + liquid", "two liquids", "vapor + two liquids"} and
    ``checks["phase_tests"]`` listing what was tested.

    Binary mixtures can have three phases at fixed T and P only exactly at the
    three-phase temperature; there the lower-Gibbs-energy two-phase answer is returned
    with a warning.
    """
    z = pkg._composition(z, "z")
    T, P = pkg._positive(T, "T"), pkg._positive(P, "P")
    _compiled(pkg)
    th0 = pkg.params.means()
    tests = []
    candidates = []

    vl = pkg.flash_TP(T, P, z, uncertainty=False)
    if vl["phase"] == "vapor":
        tests.append({"candidate": "vapor", "against": "liquid", "stable": True})
        candidates.append(("vapor", vl, [("v", 1.0, z)], True, None))
    else:
        x = np.asarray([_as_float(v) for v in vl["x"]])
        stable_ll, tm_ll, K_ll = lle_stability(pkg._lngamma_jit, th0, T, x)
        vl_name = "vapor + liquid" if vl["phase"] == "two-phase" else vl["phase"]
        tests.append({"candidate": vl_name, "against": "second liquid", "tm": tm_ll,
                      "stable": stable_ll})
        if vl_name == "liquid":
            ph = [("l", 1.0, z)]
        else:
            b = _as_float(vl["beta"])
            ph = [("l", 1.0 - b, x), ("v", b, [_as_float(v) for v in vl["y"]])]
        candidates.append((vl_name, vl, ph, stable_ll, K_ll))

    ll = pkg.lle_TP(T, z, uncertainty=False)
    if ll["phase"] == "two liquids":
        xI = np.asarray([_as_float(v) for v in ll["x_I"]])
        xII = np.asarray([_as_float(v) for v in ll["x_II"]])
        b = _as_float(ll["beta"])
        Kw = pkg._wilson(T, P)
        stable_v, tm_v, K_v = stability_test(pkg._model, th0, T, P, xI, "l", Kw)
        tests.append({"candidate": "two liquids", "against": "vapor", "tm": tm_v,
                      "stable": stable_v})
        candidates.append(("two liquids", ll, [("l", 1.0 - b, xI), ("l", b, xII)], stable_v,
                           (K_v, xI, xII, b)))

    ok = [c for c in candidates if c[3]]
    warnings = []
    choice = None
    if ok:
        choice = min(ok, key=lambda c: _gibbs(pkg, th0, T, P, c[2]))
    elif pkg.n >= 3:
        # Start the three-phase flash from the two-liquid answer and its vapor trial.
        ll_c = next((c for c in candidates if c[0] == "two liquids"), None)
        vl_c = next((c for c in candidates if c[0] == "vapor + liquid"), None)
        starts = []
        if ll_c is not None:
            K_v, xI, xII, _ = ll_c[4]
            starts.append((K_v, xII / xI))
        if vl_c is not None:
            x = np.asarray([_as_float(v) for v in vl_c[1]["x"]])
            y = np.asarray([_as_float(v) for v in vl_c[1]["y"]])
            starts.append((y / x, vl_c[4]))
        for KV0, K20 in starts:
            r = flash3(pkg, T, P, z, KV0, K20, uncertainty=uncertainty)
            if r is not None:
                r["checks"]["phase_tests"] = tests
                return r
        warnings.append("no candidate passed its stability test and the three-phase flash "
                        "did not converge; returning the lowest-Gibbs-energy candidate")
    else:
        warnings.append("binary at its three-phase temperature (within solver tolerance): "
                        "returning the lower-Gibbs-energy two-phase answer")
    if choice is None:
        choice = min(candidates, key=lambda c: _gibbs(pkg, th0, T, P, c[2]))
    name = choice[0]
    if name == "two liquids":
        result = pkg.lle_TP(T, z, uncertainty=uncertainty)
    else:
        result = pkg.flash_TP(T, P, z, uncertainty=uncertainty)
    result["P"] = P
    if result["phase"] == "two-phase":
        result["phase"] = "vapor + liquid"
    result["checks"]["phase_tests"] = tests
    result["warnings"] = list(result.get("warnings", [])) + warnings
    return result
