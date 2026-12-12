"""Run a benchmark spec through Procsigma and write its results with uncertainties.

    python benchmarks/run.py b1

Writes benchmarks/results/<id>_procsigma.json. Reference values from Aspen Plus
and DWSIM are added when those runs exist; until then each comparison is "pending".
"""

import json
import sys
import time
from pathlib import Path

import yaml

from procsigma.props import PropertyPackage
from procsigma.units import ColumnSpec, distillation_column

HERE = Path(__file__).resolve().parent


def _est(e):
    v = e.value
    return {"value": v.value, "sigma": v.sigma, "source": v.source.name,
            "top_contributors": [{"param": c.param, "index": list(c.index),
                                  "sigma": c.variance**0.5, "ref": c.ref} for c in e.top(3)]}


def run_b1(spec, calibrated=False):
    comps = spec["components"]
    feed = spec["feeds"]["F1"]
    c1 = spec["units"]["C1"]
    z = tuple(feed["mole_fractions"][c] for c in comps)
    col = ColumnSpec(stages=c1["stages"], feed_stage=c1["feed_stage"],
                     pressure=c1["pressure_bar"] * 1e5, reflux_ratio=c1["reflux_ratio_molar"],
                     distillate=c1["distillate_kmol_h"], feed_flow=feed["flow_kmol_h"], feed_z=z)
    if calibrated:
        from procsigma.data import ethanol_water_calibrated

        pkg = ethanol_water_calibrated()
    else:
        pkg = PropertyPackage.nrtl(comps)
    t = time.time()
    r = distillation_column(pkg, col)
    return {
        "distillate ethanol mole fraction": _est(r["x_distillate"][0]),
        "bottoms ethanol mole fraction": _est(r["x_bottoms"][0]),
        "condenser duty kW": _est(r["Q_condenser_kW"]),
        "reboiler duty kW": _est(r["Q_reboiler_kW"]),
        "stage temperatures K": [_est(e) for e in r["T_stages"]],
        "checks": r["checks"],
        "domain_warnings": r["warnings"],
        "seconds": round(time.time() - t, 1),
    }


RUNNERS = {"b1": ("b1_ethanol_water_column.yaml", run_b1)}


def main(bid):
    fname, runner = RUNNERS[bid]
    spec = yaml.safe_load((HERE / "specs" / fname).read_text())
    results = {"chemsep_defaults (shared parameters for the solver test)": runner(spec),
               "calibrated (fitted to measured data, error bars checked on held-out studies)":
                   runner(spec, calibrated=True)}
    out = {"benchmark": spec["id"], "procsigma": results,
           "compare": [dict(c, status="pending Aspen Plus and DWSIM reference runs")
                       for c in spec["compare"]]}
    path = HERE / "results" / f"{spec['id']}_procsigma.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "b1")
