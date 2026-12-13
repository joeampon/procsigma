"""Compare DWSIM's B1 results with Procsigma's results and error bars, and write a table.

    python benchmarks/dwsim/compare_b1.py [--procsigma LABEL=PATH ...]

Reads benchmarks/results/b1_ethanol_water_column_dwsim.json (from b1_dwsim.py) and one or
more Procsigma results files (benchmarks/run.py output). By default that is the checked-out
commit's own benchmarks/results/b1_ethanol_water_column_procsigma.json. Pass another commit's
file with --procsigma, e.g. --procsigma "PR 6 (83f42c6)=path/to/its/results.json".

For the 12-stage variant it solves Procsigma's column itself with the shared package of the
checked-out code (no calibrated run: the variant is a solver check only).

Writes benchmarks/results/b1_ethanol_water_column_dwsim_comparison.md.

z = (DWSIM - Procsigma) / Procsigma's sigma. |z| > 1 means DWSIM falls outside Procsigma's
one-sigma bar; |z| > 2 outside its two-sigma (about 95 %) bar.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "benchmarks" / "results"
SHARED = "chemsep_defaults (shared parameters for the solver test)"
CALIB = "calibrated (fitted to measured data, error bars checked on held-out studies)"
QTY = [("distillate ethanol mole fraction", "xD", 5), ("bottoms ethanol mole fraction", "xB", 5),
       ("condenser duty kW", "Qc kW", 2), ("reboiler duty kW", "Qr kW", 2)]
CASE_NAME = {"shared": "DWSIM, shared data, as shipped",
             "shared_hE_fixed": "DWSIM, shared data, excess enthalpy fixed",
             "native": "DWSIM, its own data"}


def head():
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def ps_point(block):
    """Procsigma values and sigmas from a run.py results block."""
    out = {k: (block[k]["value"], block[k]["sigma"]) for k, _, _ in QTY}
    out["T"] = [(t["value"], t["sigma"]) for t in block["stage temperatures K"]]
    return out


def ps_small(stages, feed_stage):
    import yaml

    from procsigma.props import PropertyPackage
    from procsigma.units import ColumnSpec, distillation_column

    spec = yaml.safe_load((REPO / "benchmarks/specs/b1_ethanol_water_column.yaml").read_text())
    f, c1 = spec["feeds"]["F1"], spec["units"]["C1"]
    comps = spec["components"]
    cs = ColumnSpec(stages=stages, feed_stage=feed_stage, pressure=c1["pressure_bar"] * 1e5,
                    reflux_ratio=c1["reflux_ratio_molar"], distillate=c1["distillate_kmol_h"],
                    feed_flow=f["flow_kmol_h"],
                    feed_z=tuple(f["mole_fractions"][c] for c in comps))
    r = distillation_column(PropertyPackage.nrtl(comps), cs)
    v = lambda e: (float(e.value.value), float(e.value.sigma))
    out = {"distillate ethanol mole fraction": v(r["x_distillate"][0]),
           "bottoms ethanol mole fraction": v(r["x_bottoms"][0]),
           "condenser duty kW": v(r["Q_condenser_kW"]),
           "reboiler duty kW": v(r["Q_reboiler_kW"]), "T": [v(e) for e in r["T_stages"]]}
    return out


def fmt(x, nd):
    return f"{x:.{nd}f}"


def zstr(z):
    s = f"{z:+.2f}"
    return f"**{s}**" if abs(z) > 1 else s


def t_summary(dw_T, ps_T):
    dT = [a - b for a, (b, _) in zip(dw_T, ps_T)]
    zs = [d / s for d, (_, s) in zip(dT, ps_T)]
    i = max(range(len(dT)), key=lambda k: abs(dT[k]))
    j = max(range(len(zs)), key=lambda k: abs(zs[k]))
    return (f"largest gap {dT[i]:+.3f} K on stage {i + 1}; largest z {zs[j]:+.2f} on stage "
            f"{j + 1}; {sum(abs(z) > 1 for z in zs)} of {len(zs)} stages outside the one-sigma bar")


def table(rows, ref, ref_label, lines):
    """rows: list of (label, dwsim run). ref: Procsigma point."""
    lines.append(f"| | {ref_label} | " + " | ".join(lab for lab, _ in rows) + " |")
    lines.append("|---" * (len(rows) + 2) + "|")
    for k, short, nd in QTY:
        v, s = ref[k]
        cells = [f"{fmt(r[k], nd)} ({zstr((r[k] - v) / s)})" for _, r in rows]
        lines.append(f"| {short} | {fmt(v, nd)} ± {fmt(s, nd)} | " + " | ".join(cells) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procsigma", action="append", default=[], metavar="LABEL=PATH")
    args = ap.parse_args()
    dw = json.loads((RES / "b1_ethanol_water_column_dwsim.json").read_text())
    sources = [(f"this commit ({dw.get('procsigma_commit', head())})",
                RES / "b1_ethanol_water_column_procsigma.json")]
    for a in args.procsigma:
        lab, path = a.split("=", 1)
        sources.append((lab, Path(path)))
    runs = dw["runs"]
    b1 = {}
    for r in runs:  # the first converged B1-spec run of each case
        if r["b1_spec"] and r["converged"]:
            b1.setdefault(r["case"], r)
    lines = ["# B1 (ethanol-water column): DWSIM against Procsigma", "",
             (f"{dw['dwsim_version']} ({dw['dwsim_build']}), solved headless by "
              "benchmarks/dwsim/b1_dwsim.py. Procsigma numbers are value ± one sigma; each "
              "DWSIM cell gives DWSIM's value and, in brackets, z = (DWSIM - Procsigma) / "
              "sigma. Bold z is outside Procsigma's one-sigma bar."), ""]

    lines += ["## Runs", "", ("| Case | Solver | Stages | Start | Result | Seconds | "
                              "Ethanol balance kmol/h | Energy balance kW |"),
              "|---|---|---|---|---|---|---|---|"]
    for r in runs:
        res = "converged" if r["converged"] else "did not converge"
        c = r.get("checks", {})
        eb = f"{c['ethanol_balance_kmol_h']:.1e}" if r["converged"] else ""
        en = f"{c['energy_balance_kW']:.1e}" if r["converged"] else ""
        start = {"cmo": "CMO profile", "procsigma": "Procsigma solution"}.get(
            r["start"], f"{r['start']} solution")
        lines.append(f"| {r['case']} | {r['solver']} | {r['stages']} (feed {r['feed_stage']}) | "
                     f"{start} | {res} | {r['seconds']} | {eb} | {en} |")
    lines.append("")
    nat = [r for r in runs if r["b1_spec"] and r["converged"] and r["case"] == "native"]
    if len(nat) > 1:
        a, b = nat[0], nat[1]
        gaps = [abs(a[k] - b[k]) for k, _, _ in QTY[:2]], [abs(a[k] - b[k]) for k, _, _ in QTY[2:]]
        dT = max(abs(x - y) for x, y in zip(a["stage temperatures K"], b["stage temperatures K"]))
        lines += [(f"Start check: the native case from the {a['start']} start and from the "
                   f"{b['start']} start differ by at most {max(gaps[0]):.1e} in mole fraction, "
                   f"{max(gaps[1]):.1e} kW in duty and {dT:.1e} K in stage temperature."), ""]

    for i, (lab, path) in enumerate(sources):
        ps = json.loads(Path(path).read_text())["procsigma"]
        # The shared cases carry the data of the commit DWSIM was run with, so against any
        # other Procsigma commit only the native case (DWSIM's own data) is a fair comparison.
        cases = ("shared", "shared_hE_fixed", "native") if i == 0 else ("native",)
        for name, key in (("shared parameters", SHARED), ("calibrated", CALIB)):
            ref = ps_point(ps[key])
            lines += [f"## B1 spec, Procsigma {lab}, {name}", ""]
            rows = [(CASE_NAME[c], b1[c]) for c in cases if c in b1]
            table(rows, ref, f"Procsigma {name}", lines)
            lines.append("")
            for c, r in rows:
                lines.append(f"- Stage temperatures, {c}: {t_summary(r['stage temperatures K'], ref['T'])}.")
            lines.append("")

    mc_key = {"x_distillate[0]": QTY[0][0], "x_bottoms[0]": QTY[1][0],
              "Q_condenser_kW": QTY[2][0], "Q_reboiler_kW": QTY[3][0]}
    for case in ("shared", "calibrated"):
        mc_path = RES / f"b1_ethanol_water_column_mc_{case}.json"
        if not mc_path.exists() or "native" not in b1:
            continue
        mc = json.loads(mc_path.read_text())
        lines += [(f"## Monte Carlo next to the linear bar, Procsigma {sources[0][0]}, {case}"),
                  "", (f"From {mc_path.name} ({mc['samples']} samples, "
                       f"{mc['failed_to_converge']} failed). DWSIM is the native case; "
                       "\"in 95 %\" is whether it falls inside the Monte Carlo 2.5 to 97.5 % "
                       "interval."), "",
                  ("| | Linear value ± sigma | Monte Carlo std / linear sigma | Monte Carlo 95 % "
                   "interval | DWSIM, its own data | In 95 % |"), "|---|---|---|---|---|---|"]
        for k, o in mc["outputs"].items():
            q = mc_key[k]
            short, nd = next((sh, n) for kk, sh, n in QTY if kk == q)
            lin, m = o["linear"], o["monte_carlo"]
            v = b1["native"][q]
            inside = "yes" if m["p2_5"] <= v <= m["p97_5"] else "**no**"
            lines.append(f"| {short} | {fmt(lin['value'], nd)} ± {fmt(lin['sigma'], nd)} | "
                         f"{o['std_over_linear_sigma']:.2f} | {fmt(m['p2_5'], nd)} to "
                         f"{fmt(m['p97_5'], nd)} | {fmt(v, nd)} | {inside} |")
        lines.append("")

    small = [r for r in runs if not r["b1_spec"] and r["converged"]]
    if small:
        N, nf = small[0]["stages"], small[0]["feed_stage"]
        ref = ps_small(N, nf)
        lines += [(f"## {N}-stage variant (feed on {nf}), both DWSIM solvers, Procsigma "
                   f"{dw.get('procsigma_commit', head())} shared parameters"), ""]
        rows = [(f"{r['case']}, {r['solver'].split(' (')[0]}, from {r['start']}", r)
                for r in small]
        table(rows, ref, "Procsigma shared", lines)
        lines.append("")
    out = RES / "b1_ethanol_water_column_dwsim_comparison.md"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
