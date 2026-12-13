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
Each fit's relative sigma is its RMS deviation in ln P or ln Hvap from the EOS over that
range, with the same floors the old Perry's checks used (0.2 % for Psat, 0.5 % for Hvap)
standing in for the EOS's own uncertainty.

Run: pip install coolprop && python scripts/fit_open_pure_coefficients.py
Writes src/procsigma/data/pure_open.json.
"""

import json
import math
from pathlib import Path

import CoolProp.CoolProp as CP
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "src" / "procsigma" / "data" / "pure_open.json"
PSAT_FLOOR, HVAP_FLOOR, MAX_DEV = 0.002, 0.005, 0.05
N = 200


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


def main():
    out, skipped = {}, {}
    for fluid in sorted(CP.get_global_param_string("FluidsList").split(",")):
        cas = CP.get_fluid_param_string(fluid, "CAS")
        if not cas or cas in out:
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
        (Tp, cp, dp, rp), (Th, ch, dh, rh) = psat, hvap
        mp, mh = float(np.max(np.abs(dp))), float(np.max(np.abs(dh)))
        out[cas] = {
            "fluid": fluid,
            "eos_ref": CP.get_fluid_param_string(fluid, "BibTeX-EOS"),
            "psat101": {"C": [float(f"{v:.12g}") for v in cp], "T_range": [round(Tp[0], 3), round(Tp[-1], 3)],
                        "rms_rel_dev": round(rp, 6), "max_rel_dev": round(mp, 6),
                        "rel_sigma": round(max(rp, PSAT_FLOOR), 5)},
            "hvap106": {"C": [float(f"{v:.12g}") for v in ch], "T_range": [round(Th[0], 3), round(Th[-1], 3)],
                        "rms_rel_dev": round(rh, 6), "max_rel_dev": round(mh, 6),
                        "rel_sigma": round(max(rh, HVAP_FLOOR), 5)},
        }
    meta = {"method": __doc__.strip().splitlines()[0],
            "coolprop_version": CP.get_global_param_string("version"),
            "coolprop_license": "MIT", "psat_floor": PSAT_FLOOR, "hvap_floor": HVAP_FLOOR,
            "max_dev": MAX_DEV, "skipped": skipped}
    OUT.write_text(json.dumps({"meta": meta, "compounds": out}, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(out)} compounds to {OUT}; skipped {len(skipped)}")


if __name__ == "__main__":
    main()
