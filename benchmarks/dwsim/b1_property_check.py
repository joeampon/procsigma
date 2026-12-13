"""Check that DWSIM's "shared" B1 package reproduces Procsigma's property functions.

    python benchmarks/dwsim/b1_property_check.py

Before blaming either column solver for a difference, the inputs have to agree. This
evaluates vapor pressure, activity coefficients, and liquid and vapor molar enthalpy in
DWSIM (shared case of b1_dwsim.py) and in Procsigma (chemsep_defaults package) at a few
temperatures and compositions across the B1 column, and prints the differences.
"""

import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b1_dwsim as B

P = 101325.0
POINTS = [(351.3, 0.85), (353.0, 0.5), (356.0, 0.2), (360.0, 0.05), (372.5, 0.005)]


def dwsim_props(spec, data, fix_hE=False):
    from DWSIM.Automation import Automation3
    from DWSIM.Interfaces.Enums import StreamSpec
    from DWSIM.Interfaces.Enums.GraphicObjects import ObjectType
    from DWSIM.Thermodynamics import PropertyPackages
    from DWSIM.Thermodynamics.PropertyPackages import State
    from System import Array, Double

    sim = Automation3()
    fs = sim.CreateFlowsheet()
    for n in spec["components"]:
        fs.AddCompound(B.DW_NAME[n])
    pp = PropertyPackages.NRTLPropertyPackage()
    fs.AddPropertyPackage(pp)
    B.apply_shared(fs, pp, data)
    if fix_hE:
        B.correct_excess_enthalpy(pp)
    ms = fs.AddObject(ObjectType.MaterialStream, 0, 0, "S").GetAsObject()
    ms.PropertyPackage = pp
    ms.SetOverallComposition(Array[Double]([0.5, 0.5]))
    ms.SetPressure(P)
    ms.SetTemperature(350.0)
    ms.SpecType = StreamSpec.Temperature_and_Pressure
    pp.CurrentMaterialStream = ms
    mw = np.array([data["components"][n]["mw"] for n in spec["components"]])
    rows = []
    for T, x1 in POINTS:
        x = np.array([x1, 1 - x1])
        xa = Array[Double](list(x))
        psat = [pp.AUX_PVAPi(B.DW_NAME[n], T) for n in spec["components"]]
        gam = list(pp.m_act.CalcActivityCoefficients(T, xa, pp.GetArguments()))
        mmw = float(x @ mw)  # kg/kmol
        hl = pp.DW_CalcEnthalpy(xa, T, P, State.Liquid) * mmw  # kJ/kg * kg/kmol = J/mol
        hv = pp.DW_CalcEnthalpy(xa, T, P, State.Vapor) * mmw
        rows.append((T, x1, psat, gam, hl, hv))
    return rows


def procsigma_props(spec):
    import jax.numpy as jnp

    from procsigma.props import PropertyPackage

    pkg = PropertyPackage.nrtl(spec["components"])
    th = pkg.params.means()
    rows = []
    for T, x1 in POINTS:
        x = jnp.array([x1, 1 - x1])
        psat = list(np.asarray(pkg.psat(th, T)))
        gam = list(np.exp(np.asarray(pkg.ln_gamma(th, T, x))))
        hl = float(pkg.h_liquid(th, T, x))
        hv = float(pkg.h_vapor(th, T, x))
        rows.append((T, x1, psat, gam, hl, hv))
    return rows


def main():
    B.load_dwsim(B.os.environ.get("DWSIM_DIR", "/opt/dwsim/dwsim"))
    spec = yaml.safe_load((B.REPO / "benchmarks/specs/b1_ethanol_water_column.yaml").read_text())
    data = B.shared_data(spec)
    p = procsigma_props(spec)
    for fix in (False, True):
        print("\nDWSIM shared package" + (" with corrected h^E" if fix else " as shipped (Excess mode)"))
        table(dwsim_props(spec, data, fix), p)


def table(d, p):
    print("T K    xEtOH  dPsat_EtOH% dPsat_W%  dgam_EtOH% dgam_W%  dhL J/mol dhV J/mol")
    for (T, x1, ps1, g1, hl1, hv1), (_, _, ps2, g2, hl2, hv2) in zip(d, p):
        print(f"{T:6.1f} {x1:6.3f} {100*(ps1[0]/ps2[0]-1):10.4f} {100*(ps1[1]/ps2[1]-1):9.4f}"
              f" {100*(g1[0]/g2[0]-1):10.4f} {100*(g1[1]/g2[1]-1):8.4f}"
              f" {hl1-hl2:10.2f} {hv1-hv2:9.2f}   (Procsigma hL {hl2:.0f}, hV {hv2:.0f})")


if __name__ == "__main__":
    main()
