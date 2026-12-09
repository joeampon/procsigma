"""Open data shipped with Procsigma, each file documented with its sources."""

from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_vle(system: str = "ethanol_water", binary_only: bool = True) -> list[dict]:
    """Measured isobaric T-x-y points as dicts for ``procsigma.fit.fit_vle``.

    Each point has P [Pa], x, T [K], y and the source DOI. See data/vle/README.md.
    """
    path = HERE / "vle" / f"{system}_thermoml.csv"
    points = []
    with path.open() as fh:
        for r in csv.DictReader(fh):
            x, y = float(r["x_ethanol"]), float(r["y_ethanol"])
            if binary_only and not 0.0 < x < 1.0:
                continue
            points.append({"P": float(r["P_kPa"]) * 1e3, "x": [x, 1 - x], "T": float(r["T_K"]),
                           "y": [y, 1 - y], "doi": r["doi"]})
    return points


def ethanol_water_calibrated():
    """NRTL package for ethanol-water with parameters fitted to the shipped ThermoML data
    (with their covariance) and the model-error term calibrated on held-out studies.
    Built from data/nrtl_fits/ethanol_water.json; regenerate with
    scripts/fit_ethanol_water_nrtl.py."""
    import copy
    import json

    from procsigma.props import PropertyPackage
    from procsigma.value import Source

    fit = json.loads((HERE / "nrtl_fits" / "ethanol_water.json").read_text())
    pkg = PropertyPackage.nrtl(["ethanol", "water"])
    p = copy.deepcopy(pkg.params)
    entries = [(n, tuple(i)) for n, i in fit["entries"]]
    ref = "fit to 107 ThermoML points, 5 studies (data/vle/README.md)"
    for (n, i), v in zip(entries, fit["values"], strict=True):
        p.mean[n][i] = v
        p.source[n][i] = int(Source.FITTED)
        p.ref[n][i] = ref
    p.correlate("ethanol_water_fit", entries, fit["cov"])
    me = fit["model_error"]
    p.sigma["gE_delta"][0] = me["sigma_delta"]
    p.source["gE_delta"][0] = int(Source.FITTED)
    p.ref["gE_delta"][0] = ("model error calibrated on held-out studies; nested 2-sigma "
                            f"coverage {me['coverage_nested']['all']['within_2_sigma']:.0%}")
    return pkg.with_params(p)
