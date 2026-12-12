"""Derive vapor pressure uncertainties by comparing DIPPR-101 fits with reference EOS.

For every compound that has both a Perry's DIPPR-101 vapor pressure fit (via
``chemicals``) and a reference-quality Helmholtz equation of state in CoolProp,
compute the relative deviation ln(P_DIPPR / P_ref) on 60 temperatures between
the 1 kPa point and 0.98 Tc, inside the DIPPR range. The RMS deviation becomes
the multiplier's sigma, with a floor of 0.2 % standing in for the reference EOS's
own uncertainty. Writes src/procsigma/data/psat_sigma.json.

Run: pip install coolprop chemicals && python scripts/psat_sigma_from_reference_eos.py
"""

import json
import math
from pathlib import Path

import CoolProp.CoolProp as CP
import numpy as np
from chemicals import vapor_pressure as vp

FLOOR = 0.002
OUT = Path(__file__).resolve().parents[1] / "src" / "procsigma" / "data" / "psat_sigma.json"


def dippr(T, c):
    return math.exp(c[0] + c[1] / T + c[2] * math.log(T) + c[3] * T ** c[4])


def main():
    table = vp.Psat_data_Perrys2_8
    out = {}
    for fluid in CP.get_global_param_string("FluidsList").split(","):
        cas = CP.get_fluid_param_string(fluid, "CAS")
        if cas not in table.index:
            continue
        row = table.loc[cas]
        c = [float(row[f"C{i}"]) for i in range(1, 6)]
        Tc = CP.PropsSI("Tcrit", fluid)
        Tt = CP.PropsSI("Ttriple", fluid)
        lo = max(float(row["Tmin"]), Tt)
        hi = min(float(row["Tmax"]), 0.98 * Tc)
        try:
            T1k = CP.PropsSI("T", "P", 1000.0, "Q", 0, fluid)
            lo = max(lo, T1k)
        except ValueError:
            pass
        if hi - lo < 10.0:
            continue
        Ts = np.linspace(lo, hi, 60)
        dev = []
        for T in Ts:
            try:
                dev.append(math.log(dippr(T, c) / CP.PropsSI("P", "T", T, "Q", 0, fluid)))
            except ValueError:
                continue
        if len(dev) < 30:
            continue
        dev = np.array(dev)
        rms = float(np.sqrt(np.mean(dev**2)))
        out[cas] = {
            "fluid": fluid,
            "rel_sigma": round(max(rms, FLOOR), 5),
            "rms_rel_dev": round(rms, 6),
            "max_rel_dev": round(float(np.max(np.abs(dev))), 6),
            "T_range": [round(lo, 2), round(hi, 2)],
            "n": len(dev),
        }
    meta = {
        "method": __doc__.strip().splitlines()[0],
        "coolprop_version": CP.get_global_param_string("version"),
        "floor": FLOOR,
    }
    OUT.write_text(json.dumps({"meta": meta, "compounds": out}, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(out)} compounds to {OUT}")


if __name__ == "__main__":
    main()
