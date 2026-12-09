"""Propagate uncertainty through any JAX function of property parameters.

Parameters live in a ``ParamSet``: a dict of arrays (the means) with matching
arrays of standard uncertainties, provenance codes and references. ``propagate``
evaluates a function at the means, takes its exact Jacobian with ``jax.jacfwd``
and combines it with the sigmas to first order, assuming independent inputs.

Each output also gets an uncertainty budget (which parameter contributes how much
variance) and a source: the least trustworthy source among the parameters it
actually depends on. A bubble point that does not depend on a predicted
parameter is not marked as predicted.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from procsigma.value import Source, Value


@dataclass
class ParamSet:
    """Model parameters with uncertainty and provenance, kept as parallel dicts of arrays."""

    mean: dict[str, np.ndarray] = field(default_factory=dict)
    sigma: dict[str, np.ndarray] = field(default_factory=dict)
    source: dict[str, np.ndarray] = field(default_factory=dict)
    ref: dict[str, np.ndarray] = field(default_factory=dict)

    def set(self, name: str, values: Any) -> None:
        """Store a parameter from a (nested) list of ``Value``, or a single ``Value``."""
        arr = np.asarray(values, dtype=object)
        flat = arr.reshape(-1)
        self.mean[name] = np.array([v.value for v in flat], float).reshape(arr.shape)
        self.sigma[name] = np.array([v.sigma for v in flat], float).reshape(arr.shape)
        self.source[name] = np.array([int(v.source) for v in flat], int).reshape(arr.shape)
        self.ref[name] = np.array([v.ref for v in flat], object).reshape(arr.shape)

    def get(self, name: str) -> np.ndarray:
        """The parameter as an array of ``Value``."""
        m, s, c, r = self.mean[name], self.sigma[name], self.source[name], self.ref[name]
        out = np.empty(m.shape, object)
        for idx in np.ndindex(m.shape):
            out[idx] = Value(float(m[idx]), float(s[idx]), Source(int(c[idx])), str(r[idx]))
        return out

    def means(self) -> dict[str, jnp.ndarray]:
        return {k: jnp.asarray(v) for k, v in self.mean.items()}

    def names(self) -> list[str]:
        return list(self.mean)


@dataclass(frozen=True)
class Contribution:
    """One parameter entry's share of an output's variance."""

    param: str
    index: tuple[int, ...]
    variance: float
    ref: str


@dataclass(frozen=True)
class Estimate:
    """An output value with its uncertainty, source and uncertainty budget."""

    value: Value
    budget: tuple[Contribution, ...]

    def top(self, n: int = 3) -> tuple[Contribution, ...]:
        """The ``n`` largest variance contributions."""
        return tuple(sorted(self.budget, key=lambda c: -c.variance)[:n])


def _estimate(y: float, jac: dict[str, np.ndarray], params: ParamSet, label: str) -> Estimate:
    contribs = []
    var = 0.0
    weakest = Source.MEASURED
    for name in params.names():
        j = np.asarray(jac[name], float)
        s = params.sigma[name]
        v = (j * s) ** 2
        var += float(v.sum())
        scale = np.maximum(np.abs(params.mean[name]), s)
        scale = np.where(scale > 0.0, scale, 1.0)
        depends = np.abs(j) * scale > 1e-9 * max(abs(y), 1e-300)
        if np.any(depends):
            weakest = Source(max(int(weakest), int(params.source[name][depends].max())))
        for idx in np.ndindex(v.shape):
            if v[idx] > 0.0:
                contribs.append(Contribution(name, idx, float(v[idx]), str(params.ref[name][idx])))
    return Estimate(Value(float(y), float(np.sqrt(var)), weakest, label), tuple(contribs))


def propagate(
    fn: Callable[[dict[str, jnp.ndarray]], Any], params: ParamSet, label: str = ""
) -> Any:
    """Evaluate ``fn(theta)`` at the parameter means and attach first-order uncertainty.

    ``fn`` must return a scalar, an array, or a dict of those. The result has the same
    structure with every number replaced by an ``Estimate``.
    """
    theta = params.means()
    y = fn(theta)
    jac = jax.jacfwd(fn)(theta)

    def wrap(yv, jv, key=""):
        yv = np.asarray(yv, float)
        lab = f"{label}{key}" if label else key
        out = np.empty(yv.shape, object)
        for idx in np.ndindex(yv.shape):
            jsel = {k: np.asarray(jv[k])[idx] for k in jv}
            out[idx] = _estimate(float(yv[idx]), jsel, params, lab)
        return out[()] if out.shape == () else list(out.reshape(-1)) if out.ndim == 1 else out

    if isinstance(y, dict):
        return {k: wrap(y[k], jac[k], f"{k}") for k in y}
    return wrap(y, jac)
