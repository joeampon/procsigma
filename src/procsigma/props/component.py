"""Pure-component constants with uncertainty and provenance.

Data comes from the open ``chemicals`` library (MIT license), which compiles
critically evaluated tables (IUPAC, NIST WebBook, CoolProp/HEOS), handbooks
(CRC, Yaws) and group-contribution estimates (Joback). ``chemicals`` does not
report uncertainties, so Procsigma assigns a default standard uncertainty per
source table, listed in ``DEFAULT_REL_SIGMA``. Each default is itself marked in
the value's reference, so it can be swapped for a source-reported uncertainty
later without changing any model code.

Vapor pressure (DIPPR-101) and heat of vaporization (DIPPR-106) come by default from
Procsigma's own fits to the reference equations of state in CoolProp (MIT license),
``data/pure_open.json``, made by scripts/fit_open_pure_coefficients.py. Perry's Handbook
tables (via ``chemicals``) are used only for a compound with no such fit, or when asked for
with ``data="perrys"``; their terms do not allow redistribution (docs/data-licenses.md),
so Procsigma reads them at run time and ships none of their values.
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
_OPEN_FILE = _PSAT_SIGMA_FILE.parent / "pure_open.json"

# Where DIPPR-101 / DIPPR-106 coefficients may come from, in order (see Component.from_name).
DATA_SOURCES = {"open": ("open", "perrys"), "open_only": ("open",), "perrys": ("perrys",)}
OPEN_REF = "Procsigma fit to the CoolProp {fluid} reference EOS ({eos})"
PERRYS_PSAT_REF = "Perry's 8th ed. Table 2-8 (DIPPR-101), via chemicals"
PERRYS_HVAP_REF = "Perry's DIPPR-106 via chemicals"


@lru_cache(maxsize=1)
def open_table() -> dict:
    """DIPPR-101 and DIPPR-106 fits to CoolProp reference EOS, keyed by CAS number."""
    return json.loads(_OPEN_FILE.read_text())["compounds"]


def _open_why(f: dict) -> str:
    lo, hi = f["T_range"]
    return (f"sigma = reference EOS uncertainty {100 * f['eos_rel_uncertainty']:.1f} % combined "
            f"with the fit's RMS deviation from it, fitted {lo:.0f} to {hi:.0f} K")


def _perrys_why(c: dict) -> str:
    """Where a Perry's fit's sigma comes from: its RMS deviation from the reference EOS, or a
    floor when that deviation is smaller (the floor then sets sigma, and the text says so)."""
    lo, hi = c["T_range"]
    rng = f"CoolProp {c['fluid']} reference EOS, {lo:.0f} to {hi:.0f} K"
    if c["rel_sigma"] > c["rms_rel_dev"] + 1e-5:  # rel_sigma is rounded to 5 decimals
        return (f"sigma = floor of {100 * c['rel_sigma']:.2g} % (the RMS deviation from the "
                f"{rng} is smaller, {100 * c['rms_rel_dev']:.2g} %)")
    return f"sigma = RMS deviation from the {rng}"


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
    hvap_ref: str = ""
    psat_data: str = ""  # "open", "perrys" or "" (Lee-Kesler estimate)
    hvap_data: str = ""

    @classmethod
    def from_name(cls, name: str, data: str = "open") -> Component:
        """Look up a compound by name, CAS number, formula or SMILES in ``chemicals``.

        ``data`` picks where the vapor pressure and heat of vaporization coefficients come
        from: "open" (default) uses Procsigma's fits to CoolProp reference EOS and falls
        back to Perry's tables only for a compound that has none; "open_only" never uses
        Perry's (vapor pressure then falls back to Lee-Kesler, and enthalpy is unavailable);
        "perrys" uses Perry's tables as before."""
        if data not in DATA_SOURCES:
            raise ValueError(f"data must be one of {sorted(DATA_SOURCES)}, got {data!r}")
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

        from chemicals import heat_capacity as hc
        from chemicals import phase_change as pc

        order = DATA_SOURCES[data]
        coeffs = rng = None
        ref, psat_data = "Lee-Kesler from Tc, Pc, omega", ""
        hv = hv_rng = None
        hv_ref, hvap_data = "", ""
        fit = open_table().get(cas) if "open" in order else None
        if fit is not None:
            how = OPEN_REF.format(fluid=fit["fluid"], eos=fit["eos_ref"])
            coeffs = tuple(fit["psat101"]["C"])
            rng = tuple(fit["psat101"]["T_range"])
            ref, psat_data = f"{how}, DIPPR-101 form", "open"
            hv = tuple(fit["hvap106"]["C"])
            hv_rng = tuple(fit["hvap106"]["T_range"])
            hv_ref, hvap_data = f"{how}, DIPPR-106 form", "open"
        elif "perrys" in order:
            table = vp.Psat_data_Perrys2_8
            if cas in table.index:
                row = table.loc[cas]
                coeffs = tuple(float(row[f"C{i}"]) for i in range(1, 6))
                rng = (float(row["Tmin"]), float(row["Tmax"]))
                ref, psat_data = PERRYS_PSAT_REF, "perrys"
            if cas in pc.phase_change_data_Perrys2_150.index:
                row = pc.phase_change_data_Perrys2_150.loc[cas]
                hv = (float(row["Tc"]),) + tuple(float(row[f"C{i}"]) for i in range(1, 5))
                hv_rng = (float(row["Tmin"]), float(row["Tmax"]))
                hv_ref, hvap_data = PERRYS_HVAP_REF, "perrys"

        cp = None
        if cas in hc.Cp_data_Poling.index:
            row = hc.Cp_data_Poling.loc[cas]
            if all(np.isfinite(float(row[f"a{i}"])) for i in range(5)):
                cp = tuple(float(row[f"a{i}"]) for i in range(5))
        return cls(meta.common_name or name, cas, float(meta.MW), Tc, Pc, omega, coeffs, rng, ref,
                   cp, hv, hv_rng, hv_ref, psat_data, hvap_data)

    @property
    def hvap_value_source(self) -> tuple[float, str]:
        """Relative sigma of the DIPPR-106 heat of vaporization and where it comes from."""
        if self.hvap_data == "open":
            f = open_table()[self.cas]["hvap106"]
            return f["rel_sigma"], _open_why(f)
        checked = hvap_sigma_table().get(self.cas)
        if checked is None:
            return HVAP_REL_SIGMA, "default sigma"
        return checked["rel_sigma"], _perrys_why(checked)

    @property
    def psat_value_source(self) -> tuple[Source, float, str, tuple[float, float] | None]:
        """Provenance, relative sigma, sigma's origin and the T range where it was checked."""
        if self.psat_coeffs is None:
            return Source.PREDICTED, 0.05, "default sigma", None
        if self.psat_data == "open":
            f = open_table()[self.cas]["psat101"]
            lo, hi = f["T_range"]
            return Source.CORRELATED, f["rel_sigma"], _open_why(f), (lo, hi)
        checked = psat_sigma_table().get(self.cas)
        if checked is None:
            return Source.CORRELATED, PSAT_REL_SIGMA, "default sigma", None
        return Source.CORRELATED, checked["rel_sigma"], _perrys_why(checked), tuple(checked["T_range"])
