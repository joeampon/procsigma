"""Derive heat-of-vaporization uncertainties by comparing DIPPR-106 fits with reference EOS.

Same approach as psat_sigma_from_reference_eos.py: RMS relative deviation of Perry's
DIPPR-106 fit from the CoolProp reference EOS (H_vapor - H_liquid at saturation), on 60
temperatures between the 1 kPa point and 0.95 Tc inside the fit's range, with a 0.5 %
floor for the reference EOS itself. Writes src/procsigma/data/hvap_sigma.json.
"""

import json
import math
from pathlib import Path

import CoolProp.CoolProp as CP
import numpy as np
from chemicals import phase_change as pc

FLOOR = 0.005
OUT = Path(__file__).resolve().parents[1] / "src" / "procsigma" / "data" / "hvap_sigma.json"


def dippr106(T, Tc, C1, C2, C3, C4):
    Tr = T / Tc
    return C1 * (1 - Tr) ** (C2 + C3 * Tr + C4 * Tr**2)


def main():
    table = pc.phase_change_data_Perrys2_150
    out = {}
    for fluid in CP.get_global_param_string("FluidsList").split(","):
        cas = CP.get_fluid_param_string(fluid, "CAS")
        if cas not in table.index:
            continue
        row = table.loc[cas]
        c = [float(row[k]) for k in ("Tc", "C1", "C2", "C3", "C4")]
        Tc = CP.PropsSI("Tcrit", fluid)
        lo = max(float(row["Tmin"]), CP.PropsSI("Ttriple", fluid))
        hi = min(float(row["Tmax"]), 0.95 * Tc)
        try:
            lo = max(lo, CP.PropsSI("T", "P", 1000.0, "Q", 0, fluid))
        except ValueError:
            pass
        if hi - lo < 10.0:
            continue
        dev = []
        for T in np.linspace(lo, hi, 60):
            try:
                ref = (CP.PropsSI("Hmolar", "T", T, "Q", 1, fluid)
                       - CP.PropsSI("Hmolar", "T", T, "Q", 0, fluid))
                dev.append(math.log(dippr106(T, *c) / ref))
            except ValueError:
                continue
        if len(dev) < 30:
            continue
        rms = float(np.sqrt(np.mean(np.square(dev))))
        out[cas] = {"fluid": fluid, "rel_sigma": round(max(rms, FLOOR), 5),
                    "rms_rel_dev": round(rms, 6), "max_rel_dev": round(float(np.max(np.abs(dev))), 6),
                    "T_range": [round(lo, 2), round(hi, 2)], "n": len(dev)}
    meta = {"method": __doc__.strip().splitlines()[0],
            "coolprop_version": CP.get_global_param_string("version"), "floor": FLOOR}
    OUT.write_text(json.dumps({"meta": meta, "compounds": out}, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(out)} compounds to {OUT}")


if __name__ == "__main__":
    main()
