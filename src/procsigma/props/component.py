"""Pure-component constants with uncertainty and provenance.

Data comes from the open ``chemicals`` library (MIT license), which compiles
critically evaluated tables (IUPAC, NIST WebBook, CoolProp/HEOS), handbooks
(CRC, Yaws) and group-contribution estimates (Joback). ``chemicals`` does not
report uncertainties, so Procsigma assigns a default standard uncertainty per
source table, listed in ``DEFAULT_REL_SIGMA``. Each default is itself marked in
the value's reference, so it can be swapped for a source-reported uncertainty
later without changing any model code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from procsigma.value import Source, Value

# Source table -> (provenance, relative sigma for Tc, Pc, omega).
# Defaults chosen to be conservative for each class of source; see module docstring.
DEFAULT_REL_SIGMA: dict[str, tuple[Source, float, float, float]] = {
    "IUPAC": (Source.MEASURED, 0.002, 0.01, 0.02),
    "HEOS": (Source.MEASURED, 0.002, 0.01, 0.02),
    "WEBBOOK": (Source.MEASURED, 0.002, 0.01, 0.02),
    "MATTHEWS": (Source.MEASURED, 0.005, 0.02, 0.03),
    "CRC": (Source.CORRELATED, 0.005, 0.02, 0.03),
    "PSRK": (Source.CORRELATED, 0.005, 0.02, 0.03),
    "PD": (Source.CORRELATED, 0.005, 0.02, 0.03),
    "PINAMARTINES": (Source.CORRELATED, 0.005, 0.02, 0.03),
    "YAWS": (Source.CORRELATED, 0.01, 0.03, 0.05),
    "JOBACK": (Source.PREDICTED, 0.02, 0.05, 0.10),
    "WILSON_JASPERSON": (Source.PREDICTED, 0.02, 0.05, 0.10),
}
_FALLBACK = (Source.ASSUMED, 0.05, 0.10, 0.20)

# Relative standard uncertainty of a DIPPR-101 vapor pressure fit inside its range, used
# when the compound has no reference EOS to check the fit against.
PSAT_REL_SIGMA = 0.01
HVAP_REL_SIGMA = 0.02  # DIPPR-106 heat of vaporization, when no reference EOS check exists

_PSAT_SIGMA_FILE = Path(__file__).resolve().parents[1] / "data" / "psat_sigma.json"


@lru_cache(maxsize=1)
def hvap_sigma_table() -> dict:
    """Per-compound DIPPR-106 sigma from deviations against CoolProp reference EOS
    (see scripts/hvap_sigma_from_reference_eos.py). Keyed by CAS number."""
    return json.loads((_PSAT_SIGMA_FILE.parent / "hvap_sigma.json").read_text())["compounds"]


@lru_cache(maxsize=1)
def psat_sigma_table() -> dict:
    """Per-compound DIPPR-101 sigma from deviations against CoolProp reference EOS
    (see scripts/psat_sigma_from_reference_eos.py). Keyed by CAS number."""
    return json.loads(_PSAT_SIGMA_FILE.read_text())["compounds"]


@dataclass(frozen=True)
class Component:
    """A pure compound and the constants the property models need. SI units throughout."""

    name: str
    cas: str
    mw: float  # g/mol, exact from formula
    Tc: Value  # K
    Pc: Value  # Pa
    omega: Value  # acentric factor, dimensionless
    psat_coeffs: tuple[float, ...] | None  # DIPPR-101 C1..C5 (Pa, K), None if unavailable
    psat_range: tuple[float, float] | None  # K
    psat_ref: str
    cp_ig: tuple[float, ...] | None = None  # Poling a0..a4, Cp/R polynomial in T
    hvap106: tuple[float, ...] | None = None  # DIPPR-106: Tc, C1 [J/mol], C2, C3, C4
    hvap_range: tuple[float, float] | None = None  # K

    @classmethod
    def from_name(cls, name: str) -> Component:
        """Look up a compound by name, CAS number, formula or SMILES in ``chemicals``."""
        import chemicals
        from chemicals import acentric, critical
        from chemicals import vapor_pressure as vp

        cas = chemicals.CAS_from_any(name)
        meta = chemicals.search_chemical(cas)

        def pick(methods_fn, value_fn, idx):
            methods = methods_fn(cas)
            if not methods:
                raise LookupError(f"no {value_fn.__name__} data for {name} ({cas})")
            m = methods[0]
            src, *rels = DEFAULT_REL_SIGMA.get(m, _FALLBACK)
            v = float(value_fn(cas, method=m))
            return Value(v, rels[idx] * abs(v), src, f"chemicals:{m} (default sigma)")

        Tc = pick(critical.Tc_methods, critical.Tc, 0)
        Pc = pick(critical.Pc_methods, critical.Pc, 1)
        omega = pick(acentric.omega_methods, acentric.omega, 2)

        coeffs = rng = None
        ref = "Lee-Kesler from Tc, Pc, omega"
        table = vp.Psat_data_Perrys2_8
        if cas in table.index:
            row = table.loc[cas]
            coeffs = tuple(float(row[f"C{i}"]) for i in range(1, 6))
            rng = (float(row["Tmin"]), float(row["Tmax"]))
            ref = "Perry's 8th ed. Table 2-8 (DIPPR-101), via chemicals"
        from chemicals import heat_capacity as hc
        from chemicals import phase_change as pc

        cp = hv = hv_rng = None
        if cas in hc.Cp_data_Poling.index:
            row = hc.Cp_data_Poling.loc[cas]
            if all(np.isfinite(float(row[f"a{i}"])) for i in range(5)):
                cp = tuple(float(row[f"a{i}"]) for i in range(5))
        if cas in pc.phase_change_data_Perrys2_150.index:
            row = pc.phase_change_data_Perrys2_150.loc[cas]
            hv = (float(row["Tc"]),) + tuple(float(row[f"C{i}"]) for i in range(1, 5))
            hv_rng = (float(row["Tmin"]), float(row["Tmax"]))
        return cls(meta.common_name or name, cas, float(meta.MW), Tc, Pc, omega, coeffs, rng, ref,
                   cp, hv, hv_rng)

    @property
    def hvap_value_source(self) -> tuple[float, str]:
        """Relative sigma of the DIPPR-106 heat of vaporization and where it comes from."""
        checked = hvap_sigma_table().get(self.cas)
        if checked is None:
            return HVAP_REL_SIGMA, "default sigma"
        lo, hi = checked["T_range"]
        return checked["rel_sigma"], (f"sigma = RMS deviation from CoolProp {checked['fluid']} "
                                      f"reference EOS, {lo:.0f} to {hi:.0f} K")

    @property
    def psat_value_source(self) -> tuple[Source, float, str, tuple[float, float] | None]:
        """Provenance, relative sigma, sigma's origin and the T range where it was checked."""
        if self.psat_coeffs is None:
            return Source.PREDICTED, 0.05, "default sigma", None
        checked = psat_sigma_table().get(self.cas)
        if checked is None:
            return Source.CORRELATED, PSAT_REL_SIGMA, "default sigma", None
        lo, hi = checked["T_range"]
        why = (f"sigma = RMS deviation from CoolProp {checked['fluid']} reference EOS, "
               f"{lo:.0f} to {hi:.0f} K")
        return Source.CORRELATED, checked["rel_sigma"], why, (lo, hi)
