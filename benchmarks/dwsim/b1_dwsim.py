"""Run benchmark B1 (ethanol-water column) in DWSIM, headless, and write its results.

    python benchmarks/dwsim/b1_dwsim.py [--dwsim-dir /opt/dwsim/dwsim] [--quick]

Three property cases:

shared           The solver test with DWSIM as shipped. DWSIM is given the data Procsigma
                 uses on the checked-out commit: NRTL b_ij and alpha and the DIPPR-101 vapor
                 pressure from benchmarks/params/b1_ethanol_water_column.yaml (checksum
                 checked against the spec), and the ideal-gas Cp (Poling) and DIPPR-106 heat
                 of vaporization that procsigma.props.Component uses. Liquid enthalpy = ideal
                 gas - Hvap + NRTL excess enthalpy (DWSIM's "Excess" mode), ideal vapor, no
                 Poynting factor. This is Procsigma's model, except that DWSIM 9.0.5's NRTL
                 excess enthalpy is wrong (it differentiates gamma, not ln gamma, with T).
shared_hE_fixed  As shared, with DWSIM's liquid enthalpy replaced by the same "Excess" formula
                 using the correct d(ln gamma)/dT, computed from DWSIM's own NRTL. This is the
                 clean solver test: any remaining gap comes from the column solvers.
native           The data test. DWSIM's own defaults for an NRTL package: its ChemSep
                 pure-component data, Lee-Kesler enthalpies, Poynting factor on, and its
                 built-in NRTL pair (the same ChemSep table Procsigma uses for ethanol-water).

The B1 spec (30 stages, feed on 20) is solved with DWSIM's Naphtali-Sandholm solver. Its
Wang-Henke solver does not converge it (the attempt is recorded). From DWSIM's own default
start, Wang-Henke fails and Naphtali-Sandholm had no answer after 15 minutes, so runs start
from Procsigma's solved profile (cmo_seed(solve=True)) or from another case's converged
DWSIM profile (see plan()). A 12-stage variant (feed on 8), where both DWSIM solvers converge, checks the two
solvers against each other.

Requires DWSIM 9 for Linux (it runs on .NET 8) and pythonnet 3. Writes
benchmarks/results/b1_ethanol_water_column_dwsim.json and, for the shared and native cases at
the B1 spec, benchmarks/dwsim/b1_<case>.dwxmz, which open in the DWSIM desktop app.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
R_CAL = 1.98721  # cal/(mol K); DWSIM's NRTL uses tau = A / (1.98721 T), A in cal/mol
R_J = 8.314462618  # J/(mol K), as in procsigma.props.psat.cp_ig_integral
SOLVERS = ["Wang-Henke (Bubble Point)", "Napthali-Sandholm (Simultaneous Correction)"]


def load_dwsim(dwsim_dir: str):
    from pythonnet import load

    load("coreclr", runtime_config=os.path.join(dwsim_dir, "DWSIM.UI.Desktop.runtimeconfig.json"))
    import clr

    sys.path.append(dwsim_dir)
    for a in ["DWSIM.Automation", "DWSIM.Interfaces", "DWSIM.GlobalSettings",
              "DWSIM.SharedClasses", "DWSIM.Thermodynamics", "DWSIM.UnitOperations",
              "DWSIM.Inspector", "System.Buffers"]:
        clr.AddReference(os.path.join(dwsim_dir, a + ".dll"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shared_data(spec):
    """Everything Procsigma's B1 model uses, read the way Procsigma reads it."""
    from procsigma.props.component import Component

    pfile = REPO / spec["parameters"]["shared_set"]["file"]
    if sha256(pfile) != spec["parameters"]["shared_set"]["sha256"]:
        raise SystemExit(f"{pfile} does not match the SHA-256 pinned in the spec")
    p = yaml.safe_load(pfile.read_text())
    comps = {}
    for name in spec["components"]:
        c = Component.from_name(name)
        vp = p["vapor_pressure"][name]
        comps[name] = {
            "psat101": [vp["C1"], vp["C2"], vp["C3"], vp["C4"], vp["C5"]],
            "cp_ig_poling": list(c.cp_ig),
            "hvap106": list(c.hvap106),  # Tc, C1 [J/mol], C2, C3, C4
            "mw": c.mw,
        }
    nrtl = p["activity_model"]
    return {"param_file": str(pfile.relative_to(REPO)), "param_sha256": sha256(pfile),
            "b_ethanol_water_K": nrtl["b_ij_K"]["ethanol-water"],
            "b_water_ethanol_K": nrtl["b_ij_K"]["water-ethanol"],
            "alpha": nrtl["alpha"], "components": comps}


DW_NAME = {"ethanol": "Ethanol", "water": "Water"}


def apply_shared(fs, pp, data):
    """Put Procsigma's data into DWSIM's compounds and NRTL package."""
    from DWSIM.Thermodynamics.PropertyPackages import PropertyPackage

    pp.EnthalpyEntropyCpCvCalculationMode = PropertyPackage.EnthalpyEntropyCpCvCalcMode.Excess
    pp.LiquidFugacity_UsePoyntingCorrectionFactor = False
    for name, d in data["components"].items():
        c = fs.SelectedCompounds[DW_NAME[name]]
        c.OriginalDB = "User"  # coefficient forms below are read as ChemSep/DIPPR equations
        c.VaporPressureEquation = "101"  # ln P[Pa] = A + B/T + C ln T + D T^E
        (c.Vapor_Pressure_Constant_A, c.Vapor_Pressure_Constant_B, c.Vapor_Pressure_Constant_C,
         c.Vapor_Pressure_Constant_D, c.Vapor_Pressure_Constant_E) = d["psat101"]
        # Poling Cp/R = a0 + a1 T + ... -> equation 100, Cp in J/(kmol K)
        a = [R_J * 1000.0 * ai for ai in d["cp_ig_poling"]]
        c.IdealgasCpEquation = "100"
        (c.Ideal_Gas_Heat_Capacity_Const_A, c.Ideal_Gas_Heat_Capacity_Const_B,
         c.Ideal_Gas_Heat_Capacity_Const_C, c.Ideal_Gas_Heat_Capacity_Const_D,
         c.Ideal_Gas_Heat_Capacity_Const_E) = a
        # DIPPR-106: DWSIM takes Tc from Critical_Temperature and A in J/kmol
        Tc, C1, C2, C3, C4 = d["hvap106"]
        c.Critical_Temperature = Tc
        c.VaporizationEnthalpyEquation = "106"
        c.HVap_A, c.HVap_B, c.HVap_C, c.HVap_D, c.HVap_E = C1 * 1000.0, C2, C3, C4, 0.0
    ip = pp.m_uni.InteractionParameters["Ethanol"]["Water"]
    ip.A12 = data["b_ethanol_water_K"] * R_CAL
    ip.A21 = data["b_water_ethanol_K"] * R_CAL
    ip.B12 = ip.B21 = ip.C12 = ip.C21 = 0.0
    ip.alpha12 = data["alpha"]


def correct_excess_enthalpy(pp):
    """Replace DWSIM's liquid enthalpy with the same "Excess" formula but h^E from d ln(gamma)/dT.

    DWSIM 9.0.5 (PropertyPackages/Models/NRTL.vb, DLNGAMMA_DT) differentiates gamma rather than
    ln(gamma), so its h^E = -R T^2 sum x_i d(gamma_i)/dT is too large by about a factor gamma_i.
    This override keeps everything else in DWSIM's Excess-mode liquid enthalpy unchanged."""
    import math

    from DWSIM.Thermodynamics.PropertyPackages import PropertyPackage, State
    from System import Array, Double, Func

    def h(Vx, T, P, st, p):
        if st != State.Liquid:
            return p.RET_Hid(298.15, T, Vx)
        eps = 0.01
        g1 = list(p.m_act.CalcActivityCoefficients(T - eps, Vx, p.GetArguments()))
        g2 = list(p.m_act.CalcActivityCoefficients(T + eps, Vx, p.GetArguments()))
        hex_ = -8.314 * T**2 * sum(x * (math.log(b) - math.log(a)) / (2 * eps)
                                   for x, a, b in zip(Vx, g1, g2))  # kJ/kmol
        return (p.RET_Hid(298.15, T, Vx) + P / 1000.0 / p.AUX_LIQDENS(T, Vx, P, 0.0, False)
                + hex_ / p.AUX_MMM(Vx)
                - p.RET_HVAPM(p.AUX_CONVERT_MOL_TO_MASS(Vx), T))  # kJ/kg

    pp.EnthalpyCalculationOverride = Func[Array[Double], Double, Double, State, PropertyPackage,
                                          Double](h)
    pp.OverrideEnthalpyCalculation = True


def describe_pp(fs, pp):
    out = {"enthalpy_mode": str(pp.EnthalpyEntropyCpCvCalculationMode),
           "vapor_fugacity": str(pp.VaporPhaseFugacityCalculationMode),
           "poynting": bool(pp.LiquidFugacity_UsePoyntingCorrectionFactor), "compounds": {}}
    for k in ["Ethanol", "Water"]:
        c = fs.SelectedCompounds[k]
        out["compounds"][k] = {
            "db": c.OriginalDB, "Tc_K": c.Critical_Temperature,
            "psat": [c.VaporPressureEquation, c.Vapor_Pressure_Constant_A,
                     c.Vapor_Pressure_Constant_B, c.Vapor_Pressure_Constant_C,
                     c.Vapor_Pressure_Constant_D, c.Vapor_Pressure_Constant_E],
            "cp_ig": [c.IdealgasCpEquation, c.Ideal_Gas_Heat_Capacity_Const_A,
                      c.Ideal_Gas_Heat_Capacity_Const_B, c.Ideal_Gas_Heat_Capacity_Const_C,
                      c.Ideal_Gas_Heat_Capacity_Const_D, c.Ideal_Gas_Heat_Capacity_Const_E],
            "hvap": [c.VaporizationEnthalpyEquation, c.HVap_A, c.HVap_B, c.HVap_C, c.HVap_D,
                     c.HVap_E]}
    ip = pp.m_uni.InteractionParameters["Ethanol"]["Water"]
    out["nrtl_cal_per_mol"] = {"A12(ethanol,water)": ip.A12, "A21(water,ethanol)": ip.A21,
                               "B12": ip.B12, "B21": ip.B21, "C12": ip.C12, "C21": ip.C21,
                               "alpha": ip.alpha12}
    return out


TOL = 1e-5  # DWSIM's own convergence measure for each solver (see README)
MAXIT = 50  # see README: Naphtali-Sandholm first runs Wang-Henke with this same limit


def cmo_seed(spec, solve=False):
    """A starting profile for DWSIM's column solvers, which do not converge the 30-stage
    column from their own default start (a flash of the feed at a linear temperature
    profile). This is the constant-molar-overflow + bubble-point profile that Procsigma
    starts its own Newton solve from: flows from the reflux ratio and distillate rate,
    compositions and temperatures from the component balances and bubble points with the
    shared NRTL. No energy balance is used, so it is a start, not Procsigma's answer.
    With solve=True the profile is instead Procsigma's converged MESH solution (shared
    parameters, mean values), which is a closer start; plan() uses that one.
    Returns T [K], L and V [mol/s], x and y [mole fractions] per stage, condenser first."""
    import numpy as np

    from procsigma.props import PropertyPackage
    from procsigma.props.equilibrium import _newton
    from procsigma.units import ColumnSpec
    from procsigma.units.column import _compiled, _initial_guess, _unpack

    feed, c1 = spec["feeds"]["F1"], spec["units"]["C1"]
    comps = spec["components"]
    z = np.array([feed["mole_fractions"][c] for c in comps])
    cs = ColumnSpec(stages=c1["stages"], feed_stage=c1["feed_stage"],
                    pressure=c1["pressure_bar"] * 1e5, reflux_ratio=c1["reflux_ratio_molar"],
                    distillate=c1["distillate_kmol_h"], feed_flow=feed["flow_kmol_h"],
                    feed_z=tuple(z))
    pkg = PropertyPackage.nrtl(comps)
    th = pkg.params.means()
    _, K_of, f, j, _ = _compiled(pkg, cs)
    u = _initial_guess(pkg, cs, K_of, th)
    if solve:  # the same Newton solve, with the same step limits, as distillation_column()
        n, F = pkg.n, cs.feed_flow
        max_step = np.r_[np.tile(np.r_[np.full(n, 0.2), 10.0, 0.2 * F, 0.2 * F], cs.stages),
                         10.0]
        u = _newton(lambda u_, t, *a: f(u_, t), lambda u_, t, *a: j(u_, t), u, th, (),
                    max_step, tol=1e-9, maxiter=100)
    x, T, L, V, _ = (np.asarray(a) for a in _unpack(np.asarray(u), cs.stages, pkg.n))
    K = np.array([np.asarray(K_of(th, t, xi)) for t, xi in zip(T, x)])
    y = K * x
    y /= y.sum(axis=1, keepdims=True)
    V[0] = 1e-10  # total condenser, as DWSIM sets it
    return {"T": T.tolist(), "L": (L / 3.6).tolist(), "V": (V / 3.6).tolist(),
            "x": x.tolist(), "y": y.tolist(),
            "from": "procsigma_solution" if solve else "cmo_seed"}


def converged_profile(col, note):
    """A converged DWSIM column's stage profile, in cmo_seed()'s format, to start another run."""
    return {"T": list(col.Tf), "L": list(col.Lf), "V": list(col.Vf),
            "x": [list(r) for r in col.xf], "y": [list(r) for r in col.yf], "from": note}


def set_estimates(col, seed):
    from System import Array, Double

    col.SetInitialTemperatureEstimates(Array[Double](seed["T"]))
    col.SetInitialLiquidMolarFlowEstimates(Array[Double](seed["L"]))
    col.SetInitialVaporMolarFlowEstimates(Array[Double](seed["V"]))
    # SetInitialMolarCompositionEstimates appends to the lists DWSIM already holds (one
    # empty entry per stage), so the solver would read those zeros. Clear them first.
    col.InitialEstimates.LiqCompositions.Clear()
    col.InitialEstimates.VapCompositions.Clear()
    col.SetInitialMolarCompositionEstimates(
        Array[Array[Double]]([Array[Double](r) for r in seed["x"]]),
        Array[Array[Double]]([Array[Double](r) for r in seed["y"]]))


def build(spec, case, solver, data, seed=None):
    from DWSIM.Automation import Automation3
    from DWSIM.Interfaces.Enums import StreamSpec
    from DWSIM.Interfaces.Enums.GraphicObjects import ObjectType
    from DWSIM.Thermodynamics import PropertyPackages
    from System import Array, Double

    feed = spec["feeds"]["F1"]
    c1 = spec["units"]["C1"]
    P = feed["pressure_bar"] * 1e5
    assert abs(c1["pressure_bar"] - feed["pressure_bar"]) < 1e-12

    sim = Automation3()
    fs = sim.CreateFlowsheet()
    for name in spec["components"]:
        fs.AddCompound(DW_NAME[name])
    pp = PropertyPackages.NRTLPropertyPackage()
    fs.AddPropertyPackage(pp)
    if case.startswith("shared"):
        apply_shared(fs, pp, data)
    if case == "shared_hE_fixed":
        correct_excess_enthalpy(pp)

    f1 = fs.AddObject(ObjectType.MaterialStream, 50, 100, "F1").GetAsObject()
    d = fs.AddObject(ObjectType.MaterialStream, 300, 50, "D").GetAsObject()
    b = fs.AddObject(ObjectType.MaterialStream, 300, 200, "B").GetAsObject()
    qc = fs.AddObject(ObjectType.EnergyStream, 300, 0, "QC").GetAsObject()
    qr = fs.AddObject(ObjectType.EnergyStream, 300, 250, "QR").GetAsObject()
    col = fs.AddObject(ObjectType.DistillationColumn, 150, 100, "C1").GetAsObject()
    for o in (f1, d, b, col):
        o.PropertyPackage = pp

    z = [feed["mole_fractions"][c] for c in spec["components"]]
    f1.SetOverallComposition(Array[Double](z))
    f1.SetPressure(P)
    f1.SetMolarFlow(feed["flow_kmol_h"] * 1000.0 / 3600.0)  # mol/s
    f1.SpecType = StreamSpec.Pressure_and_VaporFraction
    f1.Phases[2].Properties.molarfraction = 0.0

    N = c1["stages"]  # condenser and reboiler included, as in the spec
    col.SetNumberOfStages(N)
    for st in col.Stages:
        st.P = P
        st.Efficiency = 1.0
    col.CondenserDeltaP = 0.0
    col.ConnectFeed(f1, c1["feed_stage"] - 1)  # DWSIM index 0 = condenser = spec stage 1
    col.SetStreamFeedStage(f1, c1["feed_stage"] - 1)
    col.ConnectDistillate(d)
    col.ConnectBottoms(b)
    col.ConnectCondenserDuty(qc)
    col.ConnectReboilerDuty(qr)
    col.SetCondenserSpec("Reflux Ratio", c1["reflux_ratio_molar"], "")
    col.SetReboilerSpec("Product_Molar_Flow_Rate",
                        feed["flow_kmol_h"] - c1["distillate_kmol_h"], "kmol/h")
    if seed is not None:
        set_estimates(col, seed)
    col.SolvingMethodName = solver
    col.MaxIterations = MAXIT
    col.InternalLoopTolerance = TOL
    col.ExternalLoopTolerance = TOL

    return sim, fs, pp, f1, d, b, col


def balances(f1, d, b, col):
    """Overall component and energy balances from DWSIM's own stream results."""
    F, D, B = (s.GetMolarFlow() * 3.6 for s in (f1, d, b))  # kmol/h
    zF, zD, zB = (list(s.GetOverallComposition()) for s in (f1, d, b))
    H = [s.GetMassFlow() * s.GetMassEnthalpy() for s in (f1, d, b)]  # kg/s * kJ/kg = kW
    return {"ethanol_balance_kmol_h": F * zF[0] - D * zD[0] - B * zB[0],
            "energy_balance_kW": H[0] - H[1] - H[2] + abs(col.ReboilerDuty)
                                 - abs(col.CondenserDuty)}


def build_and_solve(spec, case, solver, data, save_to=None, seed=None, return_column=False):
    sim, fs, pp, f1, d, b, col = build(spec, case, solver, data, seed)
    t = time.time()
    errs = sim.CalculateFlowsheet4(fs)
    secs = time.time() - t
    errors = [str(e.Message) for e in errs] if errs is not None else []
    if save_to is not None:
        sim.SaveFlowsheet(fs, str(save_to), True)

    T = [st.T for st in col.Stages]
    out = {
        "solver": solver,
        "converged": bool(col.Calculated) and not errors,
        "errors": errors,
        "seconds": round(secs, 1),
        "feed_T_K": f1.GetTemperature(),
        "feed_stage_index_used": col.GetStreamFeedStageIndex(f1) + 1,
        "distillate kmol/h": d.GetMolarFlow() * 3.6,
        "bottoms kmol/h": b.GetMolarFlow() * 3.6,
        "distillate ethanol mole fraction": d.GetOverallComposition()[0],
        "bottoms ethanol mole fraction": b.GetOverallComposition()[0],
        "condenser duty kW": abs(col.CondenserDuty),
        "reboiler duty kW": abs(col.ReboilerDuty),
        "stage temperatures K": T,
        "checks": balances(f1, d, b, col),
        "property_package": describe_pp(fs, pp),
    }
    return (out, col) if return_column else out


CASES = ["shared", "shared_hE_fixed", "native"]
WH, NS = SOLVERS


def plan(variant):
    """The runs for one column size, in order. Each entry: (case, solver, start), where start
    is "procsigma" (cmo_seed(solve=True)), "cmo" (cmo_seed()) or the case whose converged
    DWSIM profile it starts from.

    Naphtali-Sandholm at the 30-stage spec is sensitive to its start. shared_hE_fixed and
    shared converge in seconds from Procsigma's solution. The native case did not converge
    within several minutes from Procsigma's CMO start or its solution with c45c6da's data,
    so it starts from the shared_hE_fixed solution. Shared started from the shared_hE_fixed
    solution failed after 10 minutes, and native started from the shared solution had not
    converged after 7. With c98f319's data native converged from both the CMO start and
    the shared_hE_fixed solution to the same answer (benchmarks/dwsim/README.md).
    Wang-Henke always starts from cmo."""
    ns = [("shared_hE_fixed", NS, "procsigma"), ("native", NS, "shared_hE_fixed"),
          ("shared", NS, "procsigma")]
    wh = [(c, WH, "cmo") for c in (["native"] if variant == "b1" else CASES)]
    return ns + wh


VARIANTS = {"b1": None, "small": (12, 8)}  # (stages, feed stage) overrides; None = the spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dwsim-dir", default=os.environ.get("DWSIM_DIR", "/opt/dwsim/dwsim"))
    ap.add_argument("--quick", action="store_true",
                    help="only the B1 spec, native and shared_hE_fixed, Naphtali-Sandholm")
    ap.add_argument("--tol", type=float, default=TOL)
    ap.add_argument("--maxit", type=int, default=MAXIT)
    args = ap.parse_args()
    globals().update(TOL=args.tol, MAXIT=args.maxit)
    load_dwsim(args.dwsim_dir)
    from DWSIM.Automation import Automation3

    spec_path = REPO / "benchmarks" / "specs" / "b1_ethanol_water_column.yaml"
    spec0 = yaml.safe_load(spec_path.read_text())
    data = shared_data(spec0)
    version = str(Automation3().GetVersion())
    results = []
    for variant in (["b1"] if args.quick else ["b1", "small"]):
        spec = yaml.safe_load(spec_path.read_text())
        if VARIANTS[variant]:
            spec["units"]["C1"]["stages"], spec["units"]["C1"]["feed_stage"] = VARIANTS[variant]
        c1 = spec["units"]["C1"]
        profiles = {}
        steps = plan(variant)[:2] if args.quick else plan(variant)
        for case, solver, start in steps:
            seed = (cmo_seed(spec, solve=start == "procsigma") if start in ("cmo", "procsigma")
                    else profiles.get(start))
            if seed is None:
                continue  # the run it would start from did not converge
            # No flowsheet for shared_hE_fixed: its enthalpy fix is Python code that a .dwxmz
            # file cannot carry, so the file would reopen with DWSIM's own (wrong) enthalpy.
            first = case not in profiles and solver == NS and case != "shared_hE_fixed"
            save = HERE / f"b1_{case}.dwxmz" if variant == "b1" and first else None
            r, col = build_and_solve(spec, case, solver, data, save_to=save, seed=seed,
                                     return_column=True)
            if r["converged"] and case not in profiles:
                profiles[case] = converged_profile(col, f"{case} converged")
            r.update(case=case, stages=c1["stages"], feed_stage=c1["feed_stage"],
                     b1_spec=variant == "b1", start=start,
                     flowsheet=f"benchmarks/dwsim/{save.name}" if save else None)
            print(variant, case, solver, "from", start,
                  "converged" if r["converged"] else f"FAILED {r['errors']}",
                  f"xD={r['distillate ethanol mole fraction']:.6f}",
                  f"Qc={r['condenser duty kW']:.3f} Qr={r['reboiler duty kW']:.3f}",
                  f"{r['seconds']} s", flush=True)
            results.append(r)
    try:  # the Procsigma commit whose data the shared cases used
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    out = {"benchmark": spec0["id"], "procsigma_commit": commit, "dwsim_version": version,
           "dwsim_build": "dwsim_9.0.5-amd64.7z from sourceforge.net/projects/dwsim "
                          "(SHA-1 ba6f37e47d532fb8018645635a78beb7cf3ea8fb), .NET 8.0 runtime",
           "tolerance": TOL, "max_iterations": MAXIT,
           "shared_data": data, "runs": results}
    path = REPO / "benchmarks" / "results" / "b1_ethanol_water_column_dwsim.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
