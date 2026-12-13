"""Monte Carlo check of the linear B1 error bars.

    python scripts/mc_b1.py 200 [--case calibrated|shared]

Samples every parameter (correlated groups jointly), re-solves the column, and prints the
linear and Monte Carlo spread side by side for distillate and bottoms purity and both duties.
``--case shared`` checks the ChemSep shared-parameter column (no model-error term) instead of
the calibrated one. Writes benchmarks/results/b1_ethanol_water_column_mc_<case>.json.
About 5 s per sample.
"""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from procsigma.data import ethanol_water_calibrated
from procsigma.props import PropertyPackage
from procsigma.props.equilibrium import ConvergenceError
from procsigma.units.column import ColumnSpec, distillation_column

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "benchmarks" / "specs" / "b1_ethanol_water_column.yaml"


def sample(params, rng):
    p = copy.deepcopy(params)
    grouped = {e for g in p.groups.values() for e in g[0]}
    for k in p.mean:
        noise = rng.standard_normal(p.mean[k].shape) * p.sigma[k]
        for idx in np.ndindex(p.mean[k].shape):
            if (k, idx) not in grouped:
                p.mean[k][idx] += noise[idx]
    for entries, cov in p.groups.values():
        d = rng.multivariate_normal(np.zeros(len(entries)), cov)
        for (k, idx), v in zip(entries, d, strict=True):
            p.mean[k][idx] += v
            if k == "nrtl_alpha":
                p.mean[k][idx[::-1]] = p.mean[k][idx]
    return p


def main(n, case="calibrated"):
    spec = yaml.safe_load(SPEC.read_text())
    comps, feed, c1 = spec["components"], spec["feeds"]["F1"], spec["units"]["C1"]
    col = ColumnSpec(stages=c1["stages"], feed_stage=c1["feed_stage"],
                     pressure=c1["pressure_bar"] * 1e5, reflux_ratio=c1["reflux_ratio_molar"],
                     distillate=c1["distillate_kmol_h"], feed_flow=feed["flow_kmol_h"],
                     feed_z=tuple(feed["mole_fractions"][c] for c in comps))
    pkg = ethanol_water_calibrated() if case == "calibrated" else PropertyPackage.nrtl(comps)
    lin = distillation_column(pkg, col)
    keys = {"xD": ("x_distillate", 0), "xB": ("x_bottoms", 0),
            "Qc": ("Q_condenser_kW", None), "Qr": ("Q_reboiler_kW", None)}

    def pick(r, key, i):
        return r[key][i] if i is not None else r[key]

    rng = np.random.default_rng(1)
    out = {k: [] for k in keys}
    fails = 0
    for _ in range(n):
        try:
            r = distillation_column(pkg.with_params(sample(pkg.params, rng)), col,
                                    uncertainty=False)
        except ConvergenceError:
            fails += 1
            continue
        for k, (key, i) in keys.items():
            out[k].append(float(pick(r, key, i)))
    res = {"case": case, "samples": n, "seed": 1, "failed_to_converge": fails, "outputs": {}}
    for k, (key, i) in keys.items():
        e = pick(lin, key, i).value
        v = np.array(out[k])
        lo, hi = np.percentile(v, 2.5), np.percentile(v, 97.5)
        res["outputs"][key if i is None else f"{key}[{i}]"] = {
            "linear": {"value": e.value, "sigma": e.sigma},
            "monte_carlo": {"mean": float(v.mean()), "std": float(v.std()),
                            "p2_5": float(lo), "p97_5": float(hi), "n": len(v)},
            "std_over_linear_sigma": float(v.std() / e.sigma)}
        print(f"{k}: linear {e.value:.5g} ± {e.sigma:.3g} | MC mean {v.mean():.5g} std {v.std():.3g}"
              f" 95% [{lo:.5g}, {hi:.5g}] n={len(v)}")
    print("failed to converge:", fails)
    path = ROOT / "benchmarks" / "results" / f"b1_ethanol_water_column_mc_{case}.json"
    path.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    case = sys.argv[sys.argv.index("--case") + 1] if "--case" in sys.argv else "calibrated"
    args = [a for a in args if a != case]
    main(int(args[0]) if args else 200, case)
