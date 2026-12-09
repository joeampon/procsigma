"""Numbers that carry their uncertainty and their source.

This is the core idea of Procsigma: a property or result is never a bare float.
It carries a standard uncertainty (sigma) and a provenance tag saying whether it
was measured, correlated, fitted, predicted by a model, or assumed.

Arithmetic propagates sigma to first order. The result's source is the least
trustworthy source among its inputs, so a prediction can never be passed off as
a measurement.

Limitations (read before trusting a sigma):

* Inputs are assumed INDEPENDENT. Thermodynamic parameters are often correlated
  (NRTL tau pairs, coefficients of one correlation); for those, this
  understates or overstates the uncertainty. Use a covariance or Monte Carlo.
* Arithmetic DROPS each input's ``ref`` and keeps no lineage or uncertainty
  budget. The result's ``ref`` is empty.
* Units are not handled yet.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum


class Source(IntEnum):
    """Where a number came from, ordered from most to least trustworthy."""

    MEASURED = 0  # experimental data point
    CORRELATED = 1  # validated correlation of measured data (e.g. DIPPR-style)
    FITTED = 2  # parameter regressed to data by us or a paper
    PREDICTED = 3  # model prediction (group contribution, ML, COSMO)
    ASSUMED = 4  # user or default guess with no data behind it


def _weakest(*sources: Source) -> Source:
    return Source(max(sources))


@dataclass(frozen=True)
class Value:
    """A number with a standard uncertainty and a provenance tag."""

    value: float
    sigma: float = 0.0
    source: Source = Source.ASSUMED
    ref: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(self.value):
            raise ValueError(f"value must be finite, got {self.value}")
        if not (self.sigma >= 0.0 and math.isfinite(self.sigma)):
            raise ValueError(f"sigma must be finite and >= 0, got {self.sigma}")

    @property
    def rel_sigma(self) -> float:
        """Relative uncertainty, sigma / |value|."""
        if self.value == 0.0:
            return math.inf if self.sigma > 0 else 0.0
        return self.sigma / abs(self.value)

    @staticmethod
    def _coerce(other: Value | float) -> Value:
        if isinstance(other, Value):
            return other
        # A plain number is treated as exact and does not weaken the source.
        return Value(float(other), 0.0, Source.MEASURED, "exact constant")

    def __add__(self, other: Value | float) -> Value:
        o = self._coerce(other)
        return Value(
            self.value + o.value,
            math.hypot(self.sigma, o.sigma),
            _weakest(self.source, o.source),
        )

    __radd__ = __add__

    def __neg__(self) -> Value:
        return Value(-self.value, self.sigma, self.source, self.ref)

    def __sub__(self, other: Value | float) -> Value:
        return self + (-self._coerce(other))

    def __rsub__(self, other: Value | float) -> Value:
        return self._coerce(other) - self

    def __mul__(self, other: Value | float) -> Value:
        o = self._coerce(other)
        v = self.value * o.value
        s = math.hypot(o.value * self.sigma, self.value * o.sigma)
        return Value(v, s, _weakest(self.source, o.source))

    __rmul__ = __mul__

    def __truediv__(self, other: Value | float) -> Value:
        o = self._coerce(other)
        if o.value == 0.0:
            raise ZeroDivisionError("division by a Value equal to zero")
        v = self.value / o.value
        s = math.hypot(self.sigma / o.value, self.value * o.sigma / o.value**2)
        return Value(v, s, _weakest(self.source, o.source))

    def __rtruediv__(self, other: Value | float) -> Value:
        return self._coerce(other) / self

    def __repr__(self) -> str:
        ref = f", ref={self.ref!r}" if self.ref else ""
        return f"Value({self.value:g} ± {self.sigma:g}, {self.source.name}{ref})"
