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
