"""One NRTL fit to a binary's liquid-liquid and three-phase data (optionally also its
vapor-liquid data), with error bars calibrated on studies left out of the fit.

    python scripts/fit_vle_lle_binary.py butanol_water [--jobs N] [--with-vapor] [--out PATH]

Data used: data/lle/<system>_thermoml.csv (mutual solubilities) and the three-phase
temperatures that ``procsigma.data.load_vlle`` selects. With --with-vapor, also the vapor
composition at the three-phase point where one is shipped and data/vle/<system>_thermoml.csv.
The shipped butanol-water fit is the one without vapor data: the fit with it was worse at
B2's 40 C decanter (see README). Points that carry their published
uncertainties are weighted by them; the others use SIGMAS below. Then every study is left out in turn, the
joint fit is redone, and the study is predicted. The model-error term is calibrated two
ways ("rms": mean z^2 = 1; "coverage95": 95 % within 2 sigma), each checked nested (the
scored study is also left out of the calibration). Writes
src/procsigma/data/nrtl_fits/<system>_vle_lle.json, or PATH with --out (--with-vapor
requires --out, so the shipped file is never replaced by accident). Run from the repo root.
"""

import argparse
import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from procsigma.calibrate import (
    Calibration,
    coverage_by_kind,
    held_out_joint_predictions,
    nested_rows,
    solve_sigma_delta,
)
from procsigma.data import HERE, LLE_SYSTEMS, SYSTEMS, load_lle, load_vle, load_vlle
from procsigma.fit import fit_vle_lle
from procsigma.props import PropertyPackage

FREE = [("nrtl_a", (0, 1)), ("nrtl_a", (1, 0)), ("nrtl_b", (0, 1)), ("nrtl_b", (1, 0)),
        ("nrtl_alpha", (0, 1))]
SIGMAS = {"sigma_T": 0.1, "sigma_y": 0.005, "sigma_lnx": 0.03, "sigma_T3": 0.2}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def _data(system, vapor=False):
    """Measured points and the starting package (the saved LLE-only fit, which is close).
    Without ``vapor`` no VLE points are used and three-phase points keep only T."""
    names, _ = LLE_SYSTEMS[system]
    pkg = PropertyPackage.nrtl(list(names))
    lle, vlle = load_lle(system), load_vlle(system)
    if vapor:
        vle = load_vle(system) if system in SYSTEMS else []
    else:
        vle = []
        vlle = [{k: v for k, v in p.items() if k not in ("y", "sigma_y", "y_doi")} for p in vlle]
    lle_fit = json.loads((HERE / "nrtl_fits" / f"{system}_lle.json").read_text())
    p = copy.deepcopy(pkg.params)
    for (name, idx), v in zip(FREE, lle_fit["values"], strict=True):
        p.mean[name][tuple(idx)] = v
        if name == "nrtl_alpha":
            p.mean[name][tuple(idx)[::-1]] = v
    return vle, lle, vlle, pkg.with_params(p)


def _one_study(system, study, vapor=False):
    vle, lle, vlle, start = _data(system, vapor)
    return held_out_joint_predictions(start, FREE, vle, lle, vlle, SIGMAS, start=start,
                                      only=[study])


def _held_out(system, studies, jobs, vapor=False):
    """Leave-one-study-out rows, in study order; with jobs > 1 the studies run in parallel
    processes (same rows as the serial loop)."""
    if jobs > 1:
        with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as ex:
            parts = list(ex.map(_one_study, [system] * len(studies), studies,
                                [vapor] * len(studies)))
    else:
        parts = [_one_study(system, s, vapor) for s in studies]
    for s, part in zip(studies, parts, strict=True):
        log(f"  held out {s}: {len(part[0])} rows")
    return tuple(np.concatenate(a) for a in zip(*parts, strict=True))


def main(system, jobs=1, save_held_out=None, vapor=False, out_path=None):
    if vapor and not out_path:
        raise SystemExit("--with-vapor needs --out: the shipped fit is the one without vapor data")
    vle, lle, vlle, start = _data(system, vapor)
    studies = sorted({p["doi"] for p in lle + vlle + vle})
    log(f"{system}: {len(vle)} VLE, {len(lle)} LLE, {len(vlle)} three-phase points, "
        f"{len(studies)} studies")

    res = fit_vle_lle(start, FREE, vle, lle, vlle, ref=f"joint fit, {len(studies)} studies",
                      **SIGMAS)
    log(f"joint fit done, reduced chi2 {res.reduced_chi2:.2f}")
    fitted = res.package
    tp = fitted.three_phase_point(101325.0, uncertainty=False)

    labels, kinds, R, Vp, Vu = _held_out(system, studies, jobs, vapor)
    log("leave-one-study-out done")
    if save_held_out:
        np.savez(save_held_out, labels=labels, kinds=kinds, R=R, Vp=Vp, Vu=Vu)
    targets = {}
    for target in ("rms", "coverage95"):
        sd = solve_sigma_delta(R, Vp, Vu, target)
        cal = Calibration(sd, {}, {}, len(R), sorted(set(labels.tolist())), R, Vp, Vu, labels)
        Rn, Vn = nested_rows(cal, target)
        targets[target] = {
            "sigma_delta": sd,
            "coverage_held_out_after": coverage_by_kind(kinds, R, Vp + Vu * sd**2),
            "coverage_nested": coverage_by_kind(kinds, Rn, Vn),
        }
    before = coverage_by_kind(kinds, R, Vp)
    out = {
        "system": system, "kind": "vle_lle",
        "n_points": len(vle) + len(lle) + len(vlle), "n_studies": len(studies),
        "n_vle_points": len(vle), "n_lle_points": len(lle), "n_vlle_points": len(vlle),
        "vlle_points": vlle,
        "entries": [[n, list(i)] for n, i in FREE],
        "values": res.values.tolist(), "cov": res.cov.tolist(),
        "sigma": res.sigma.tolist(), "reduced_chi2": res.reduced_chi2, "dof": res.dof,
        "assumed_data_sigma": SIGMAS,
        "three_phase_point_101325_Pa": {"T": float(tp["T"]), "x_I": float(tp["x_I"][0]),
                                        "x_II": float(tp["x_II"][0]), "y": float(tp["y"][0])},
        "model_error": {
            # "sigma_delta" and "coverage_nested" repeat the rms target, the default.
            "sigma_delta": targets["rms"]["sigma_delta"],
            "coverage_nested": targets["rms"]["coverage_nested"],
            "coverage_held_out_before": before,
            "nested_method": "fast (only sigma_delta nested)",
            "targets": targets,
        },
        "held_out": {"study": labels.tolist(), "kind": kinds.tolist(),
                     "residual": R.tolist(), "var_param": Vp.tolist(), "var_unit": Vu.tolist()},
    }
    path = Path(out_path) if out_path else HERE / "nrtl_fits" / f"{system}_vle_lle.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    log(f"wrote {path}")
    for t, v in targets.items():
        log(t, f"sigma_delta {v['sigma_delta']:.4f}",
            {k: round(c["within_2_sigma"], 3) for k, c in v["coverage_nested"].items()})
    log("before", {k: round(c["within_2_sigma"], 3) for k, c in before.items()})
    log("three-phase point at 101.325 kPa", out["three_phase_point_101325_Pa"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("system", nargs="?", default="butanol_water")
    ap.add_argument("--jobs", type=int, default=1, help="processes for the leave-one-out loop")
    ap.add_argument("--save-held-out", help="also write the held-out rows to this .npz file")
    ap.add_argument("--with-vapor", action="store_true",
                    help="also fit the VLE file and the vapor at the three-phase point")
    ap.add_argument("--out", help="write the fit here instead of the shipped file")
    a = ap.parse_args()
    main(a.system, a.jobs, a.save_held_out, a.with_vapor, a.out)
