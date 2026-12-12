"""Open data shipped with Procsigma, each file documented with its sources."""

from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256_lf(path) -> str:
    """SHA-256 of a text data file with CRLF read as LF.

    The published checksums are of the LF files in the repository. ``.gitattributes``
    keeps them LF on checkout, and this makes the check independent of line endings
    for copies that were converted anyway (e.g. a Windows checkout made before that)."""
    import hashlib

    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# system -> component names (light component first, as in the CSV columns)
SYSTEMS = {
    "ethanol_water": ("ethanol", "water"),
    "methanol_water": ("methanol", "water"),
}


def load_vle(system: str = "ethanol_water", binary_only: bool = True) -> list[dict]:
    """Measured isobaric T-x-y points as dicts for ``procsigma.fit.fit_vle``.

    Each point has P [Pa], x, T [K], y and the source DOI. See data/vle/README.md.
    """
    light = SYSTEMS[system][0]
    path = HERE / "vle" / f"{system}_thermoml.csv"
    points = []
    with path.open() as fh:
        for r in csv.DictReader(fh):
            x, y = float(r[f"x_{light}"]), float(r[f"y_{light}"])
            if binary_only and not 0.0 < x < 1.0:
                continue
            points.append({"P": float(r["P_kPa"]) * 1e3, "x": [x, 1 - x], "T": float(r["T_K"]),
                           "y": [y, 1 - y], "doi": r["doi"]})
    return points


# Liquid-liquid systems: component names, first component's column in the CSV
LLE_SYSTEMS = {"butanol_water": (("1-butanol", "water"), "x_butan1ol")}


def load_lle(system: str = "butanol_water") -> list[dict]:
    """Measured binary liquid-liquid compositions for ``procsigma.fit.fit_lle``.

    Each point has T [K], x (first component, in that liquid), phase ("I" = richer in
    the first component, "II" = the other) and the source DOI. See data/lle/README.md.
    """
    _, col = LLE_SYSTEMS[system]
    path = HERE / "lle" / f"{system}_thermoml.csv"
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    xs = [float(r[col]) for r in rows]
    cut = 0.5 * (min(xs) + max(xs))
    return [{"T": float(r["T_K"]), "x": x, "phase": "I" if x > cut else "II", "doi": r["doi"]}
            for r, x in zip(rows, xs, strict=True)]


def calibrated(system: str, kind: str = "vle"):
    """NRTL package with parameters fitted to the shipped ThermoML data (with their
    covariance) and the model-error term calibrated on held-out studies. Built from
    data/nrtl_fits/<system>.json (``kind="vle"``, regenerate with scripts/fit_binary.py)
    or <system>_lle.json (``kind="lle"``, scripts/fit_lle_binary.py)."""
    import copy
    import json

    from procsigma.props import PropertyPackage
    from procsigma.value import Source

    if kind == "lle":
        fit = json.loads((HERE / "nrtl_fits" / f"{system}_lle.json").read_text())
        pkg = PropertyPackage.nrtl(list(LLE_SYSTEMS[system][0]))
    else:
        fit = json.loads((HERE / "nrtl_fits" / f"{system}.json").read_text())
        pkg = PropertyPackage.nrtl(list(SYSTEMS[system]))
    p = copy.deepcopy(pkg.params)
    entries = [(n, tuple(i)) for n, i in fit["entries"]]
    ref = (f"fit to {fit['n_points']} ThermoML {kind.upper()} points, {fit['n_studies']} "
           f"studies (data/{kind}/README.md)")
    for (n, i), v in zip(entries, fit["values"], strict=True):
        p.mean[n][i] = v
        if n == "nrtl_alpha":
            p.mean[n][i[::-1]] = v
        p.source[n][i] = int(Source.FITTED)
        p.ref[n][i] = ref
    p.correlate(f"{system}_{kind}_fit" if kind == "lle" else f"{system}_fit", entries, fit["cov"])
    me = fit["model_error"]
    p.sigma["gE_delta"][0] = me["sigma_delta"]
    p.source["gE_delta"][0] = int(Source.FITTED)
    p.ref["gE_delta"][0] = ("model error calibrated on held-out studies; nested 2-sigma "
                            f"coverage {me['coverage_nested']['all']['within_2_sigma']:.0%}")
    return pkg.with_params(p)


def ethanol_water_calibrated():
    """Shortcut for ``calibrated("ethanol_water")``."""
    return calibrated("ethanol_water")
