"""Fit DIPPR-101 vapor pressure and DIPPR-106 heat of vaporization coefficients to the
reference equations of state in CoolProp (MIT license), for every pure fluid it has.

These fits replace Perry's Handbook tables (McGraw Hill; DIPPR 801 data, AIChE), whose
terms do not allow redistribution (docs/data-licenses.md). The coefficients written here
are Procsigma's own least-squares fits to values computed from each fluid's reference EOS
in CoolProp; no coefficient is copied from a handbook or databank.

For each fluid, 200 temperatures from the triple point (or CoolProp's lowest saturation
temperature) to an upper limit: 0.999 Tc for Psat and 0.995 Tc for Hvap, lowered to 0.99
then 0.98 then 0.95 Tc until the fit deviates from the EOS by at most 5 % everywhere in its
range (the fitted range is recorded, and the package treats use outside it as an
extrapolation). A fluid whose fit still deviates more at 0.95 Tc is skipped.
- DIPPR-101, ln P = C1 + C2/T + C3 ln T + C4 T^C5, is linear in C1..C4 for fixed C5; C5 is
  the one of 1, 2, 6 with the smallest RMS deviation in ln P.
- DIPPR-106, Hvap = C1 (1 - Tr)^(C2 + C3 Tr + C4 Tr^2) with Tc from the EOS, is linear in
  ln C1, C2, C3, C4 after taking logs.
Each fit's relative sigma combines, in quadrature, the reference EOS's own uncertainty
(EOS_UNCERTAINTY below, taken from the EOS paper where it states one) and the fit's deviation
from the EOS: the larger of its RMS deviation over the whole fitted range and over
0.5 to 0.9 Tc, where process calculations usually sit.
Pseudo-pure fluids (mixtures such as Air and the R4xx refrigerant blends) are skipped: a single
vapor pressure curve means nothing for them. So are ortho and para hydrogen and deuterium,
which CoolProp keys by a non-standard CAS number (normal hydrogen and deuterium stay).

Run: pip install coolprop && python scripts/fit_open_pure_coefficients.py
Writes src/procsigma/data/pure_open.json.
"""

import json
import math
import re
from pathlib import Path

import CoolProp.CoolProp as CP
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "src" / "procsigma" / "data" / "pure_open.json"
MAX_DEV = 0.05
N = 200
BAND = (0.5, 0.9)  # reduced temperatures of the local RMS deviation

# Relative standard uncertainty (k = 1) of each reference EOS in vapor pressure and heat of
# vaporization. An EOS paper usually states its vapor pressure uncertainty but not its Hvap
# uncertainty; then Hvap gets the vapor pressure value, since by Clausius-Clapeyron
# Hvap = T dP/dT (v_vap - v_liq) inherits the error of the vapor pressure curve and of the
# saturated vapor density.
EOS_UNCERTAINTY = {
    "Ethanol": {
        "psat": 0.01, "hvap": 0.01,
        "source": "Schroeder, Penoncello and Schroeder, J. Phys. Chem. Ref. Data 43, 043102 "
                  "(2014), abstract: vapor pressure and saturated vapor density within +-1 % at "
                  "300 K and above (higher near the triple point). No Hvap uncertainty stated, "
                  "so the vapor pressure value is used. Calorimetric Hvap at the normal boiling "
                  "point (NIST WebBook: 38.56, 38.7, 38.8 kJ/mol) sits 0.9 to 1.5 % below the "
                  "EOS, consistent with this.",
    },
    "Water": {
        "psat": 0.002, "hvap": 0.005,
        "source": "Assumed. IAPWS R6-95(2018) gives IAPWS-95's saturation uncertainties only "
                  "as a figure (Fig. 4) and IAPWS Advisory Note No. 1 (2003) its Hvap "
                  "uncertainty only as a figure; neither was read. IAPWS-95 is expected to be "
                  "well inside 0.2 % and 0.5 % (not verified), so these are kept as before.",
    },
}
DEFAULT_UNCERTAINTY = {
    "psat": 0.01, "hvap": 0.01,
    "source": "Assumed 1 %: this EOS's stated uncertainty has not been looked up.",
}


def _sat(fluid, T):
    p = CP.PropsSI("P", "T", T, "Q", 0, fluid)
    h = CP.PropsSI("HMOLAR", "T", T, "Q", 1, fluid) - CP.PropsSI("HMOLAR", "T", T, "Q", 0, fluid)
    return p, h


def _grid(fluid, Tc, hi):
    lo = CP.PropsSI("Tmin", fluid)
    try:
        lo = max(lo, CP.PropsSI("Ttriple", fluid))
    except ValueError:
        pass
    T, P, H = [], [], []
    for t in np.linspace(lo, hi * Tc, N):
        try:
            p, h = _sat(fluid, float(t))
        except ValueError:
            continue
        if p > 0 and h > 0 and math.isfinite(p) and math.isfinite(h):
            T.append(float(t)), P.append(p), H.append(h)
    return np.array(T), np.array(P), np.array(H)


def fit_psat(T, P):
    best = None
    for c5 in (1.0, 2.0, 6.0):
        A = np.column_stack([np.ones_like(T), 1 / T, np.log(T), T**c5])
        c, *_ = np.linalg.lstsq(A, np.log(P), rcond=None)
        dev = A @ c - np.log(P)
        rms = float(np.sqrt(np.mean(dev**2)))
        if best is None or rms < best[2]:
            best = ([*map(float, c), c5], dev, rms)
    return best


def fit_hvap(T, H, Tc):
    Tr = T / Tc
    L = np.log(1 - Tr)
    A = np.column_stack([np.ones_like(T), L, Tr * L, Tr**2 * L])
    c, *_ = np.linalg.lstsq(A, np.log(H), rcond=None)
    dev = A @ c - np.log(H)
    return [Tc, float(math.exp(c[0])), *map(float, c[1:])], dev, float(np.sqrt(np.mean(dev**2)))


def _fit_down(fluid, Tc, limits, what, fit):
    """Fit up to the highest limit whose fit stays within MAX_DEV of the EOS."""
    for hi in limits:
        T, P, H = _grid(fluid, Tc, hi)
        if len(T) < N // 2:
            raise ValueError("too few saturation points")
        c, dev, rms = fit(T, P if what == "P" else H)
        if float(np.max(np.abs(dev))) <= MAX_DEV:
            return T, c, dev, rms
    return None


def _band_rms(T, dev, Tc):
    """RMS deviation over BAND (reduced temperature), or None if the fit has no point there."""
    m = (T >= BAND[0] * Tc) & (T <= BAND[1] * Tc)
    return float(np.sqrt(np.mean(dev[m] ** 2))) if m.any() else None


def _block(T, c, dev, rms, Tc, floor):
    band = _band_rms(T, dev, Tc)
    fit_dev = max(rms, band or 0.0)
    return {"C": [float(f"{v:.12g}") for v in c], "T_range": [round(T[0], 3), round(T[-1], 3)],
            "rms_rel_dev": round(rms, 6),
            "rms_rel_dev_05_09Tc": None if band is None else round(band, 6),
            "max_rel_dev": round(float(np.max(np.abs(dev))), 6),
            "eos_rel_uncertainty": floor,
            "rel_sigma": round(math.hypot(floor, fit_dev), 5)}


def main():
    out, skipped = {}, {}
    for fluid in sorted(CP.get_global_param_string("FluidsList").split(",")):
        cas = CP.get_fluid_param_string(fluid, "CAS")
        if not cas or cas in out:
            continue
        if CP.get_fluid_param_string(fluid, "pure") != "true":
            skipped[fluid] = "pseudo-pure fluid (a mixture)"
            continue
        if not re.fullmatch(r"\d{2,7}-\d{2}-\d", cas):
            # ortho and para hydrogen and deuterium: spin isomers that CoolProp keys by a CAS
            # number with a letter added; no component lookup can reach them
            skipped[fluid] = f"no standard CAS number ({cas})"
            continue
        try:
            Tc = CP.PropsSI("Tcrit", fluid)
            psat = _fit_down(fluid, Tc, (0.999, 0.99, 0.98, 0.95), "P", fit_psat)
            hvap = _fit_down(fluid, Tc, (0.995, 0.99, 0.98, 0.95), "H",
                             lambda T, H, Tc=Tc: fit_hvap(T, H, Tc))
        except ValueError as e:
            skipped[fluid] = str(e)[:80]
            continue
        if psat is None or hvap is None:
            skipped[fluid] = "fit deviates more than 5 % even up to 0.95 Tc"
            continue
        unc = EOS_UNCERTAINTY.get(fluid, DEFAULT_UNCERTAINTY)
        out[cas] = {
            "fluid": fluid,
            "eos_ref": CP.get_fluid_param_string(fluid, "BibTeX-EOS"),
            "eos_uncertainty_source": unc["source"],
            "psat101": _block(*psat, Tc, unc["psat"]),
            "hvap106": _block(*hvap, Tc, unc["hvap"]),
        }
    meta = {"method": __doc__.strip().splitlines()[0],
            "coolprop_version": CP.get_global_param_string("version"),
            "coolprop_license": "MIT",
            "sigma": "hypot(eos_rel_uncertainty, max(rms_rel_dev, rms_rel_dev_05_09Tc))",
            "max_dev": MAX_DEV, "skipped": skipped}
    OUT.write_text(json.dumps({"meta": meta, "compounds": out}, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(out)} compounds to {OUT}; skipped {len(skipped)}")


if __name__ == "__main__":
    main()
