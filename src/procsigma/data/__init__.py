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
    "butanol_water": ("1-butanol", "water"),
}
# CSV column suffix where it is not the first component's name
VLE_COLUMNS = {"butanol_water": "butan1ol"}


def load_vle(system: str = "ethanol_water", binary_only: bool = True) -> list[dict]:
    """Measured isobaric T-x-y points as dicts for ``procsigma.fit.fit_vle``.

    Each point has P [Pa], x, T [K], y and the source DOI. See data/vle/README.md.
    Where the file gives the published expanded uncertainties (95 %, columns ``U_T_K`` and
    ``U_y_<component>``), the point also has ``sigma_T`` and ``sigma_y``, the standard
    uncertainties U / 2, which ``procsigma.fit`` uses in place of its default weights.
    """
    light = VLE_COLUMNS.get(system, SYSTEMS[system][0])
    path = HERE / "vle" / f"{system}_thermoml.csv"
    points = []
    with path.open() as fh:
        for r in csv.DictReader(fh):
            x, y = float(r[f"x_{light}"]), float(r[f"y_{light}"])
            if binary_only and not 0.0 < x < 1.0:
                continue
            p = {"P": float(r["P_kPa"]) * 1e3, "x": [x, 1 - x], "T": float(r["T_K"]),
                 "y": [y, 1 - y], "doi": r["doi"]}
            if r.get("U_T_K"):
                p["sigma_T"] = float(r["U_T_K"]) / 2
            if r.get(f"U_y_{light}"):
                p["sigma_y"] = float(r[f"U_y_{light}"]) / 2
            points.append(p)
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


# Three-phase (vapor + two liquids) points. Only studies whose paper reports isobaric
# vapor-liquid-liquid equilibrium are used; their binary three-phase temperature is the row
# at the stated pressure in the LLE file. See data/lle/README.md.
VLLE_STUDIES = {
    "butanol_water": {
        "10.1016/j.jct.2014.07.021": "Gomis et al. 2014, isobaric VLLE at 101.3 kPa "
                                     "(water + 1-butanol + p-xylene; binary edge)",
    },
}

# Measured vapor composition at a study's three-phase point: first component's mole
# fraction, its published expanded uncertainty (95 %) and the paper it was read from.
# Gomis et al. 2018 (water + 1-butanol + 2-pentanol, same group) report the same binary
# three-phase point as Gomis et al. 2014 (365.85 K; 0.021 and 0.362 butanol in the two
# liquids) together with its vapor, so the point is counted once, under the 2014 study.
VLLE_VAPOR = {
    "butanol_water": {
        "10.1016/j.jct.2014.07.021": {"y": 0.246, "U_y": 0.02,
                                      "source": "10.1016/j.jct.2018.03.024"},
    },
}


def load_vlle(system: str = "butanol_water") -> list[dict]:
    """Measured binary three-phase points: dicts with P [Pa], T [K] and the source DOI, plus
    ``y`` (vapor mole fraction of the first component), ``sigma_y`` (U / 2) and ``y_doi``
    where ``VLLE_VAPOR`` has the vapor.

    Taken from the LLE file: for each study in ``VLLE_STUDIES``, its rows at the highest
    temperature with a stated pressure."""
    if system not in LLE_SYSTEMS:
        raise KeyError(system)
    path = HERE / "lle" / f"{system}_thermoml.csv"
    with path.open() as fh:
        rows = [r for r in csv.DictReader(fh) if r["doi"] in VLLE_STUDIES.get(system, {})]
    out = []
    for doi in sorted({r["doi"] for r in rows}):
        rs = [r for r in rows if r["doi"] == doi and r["P_kPa"]]
        top = max(float(r["T_K"]) for r in rs)
        P = {float(r["P_kPa"]) for r in rs if float(r["T_K"]) == top}
        if len(P) != 1:
            raise ValueError(f"{doi}: ambiguous pressure at its three-phase temperature")
        pt = {"P": P.pop() * 1e3, "T": top, "doi": doi}
        vap = VLLE_VAPOR.get(system, {}).get(doi)
        if vap:
            pt |= {"y": vap["y"], "sigma_y": vap["U_y"] / 2, "y_doi": vap["source"]}
        out.append(pt)
    return out


def calibrated(system: str, kind: str = "vle", target: str | None = None):
    """NRTL package with parameters fitted to the shipped ThermoML data (with their
    covariance) and the model-error term calibrated on held-out studies. Built from
    data/nrtl_fits/<system>.json (``kind="vle"``, regenerate with scripts/fit_binary.py)
    or <system>_lle.json (``kind="lle"``, scripts/fit_lle_binary.py), or
    <system>_vle_lle.json (``kind="vle_lle"``, scripts/fit_vle_lle_binary.py; ``target`` picks
    its "rms" or "coverage95" calibration, default "rms")."""
    import copy
    import json

    from procsigma.props import PropertyPackage
    from procsigma.value import Source

    if kind in ("lle", "vle_lle"):
        fit = json.loads((HERE / "nrtl_fits" / f"{system}_{kind}.json").read_text())
        pkg = PropertyPackage.nrtl(list(LLE_SYSTEMS[system][0]))
    else:
        fit = json.loads((HERE / "nrtl_fits" / f"{system}.json").read_text())
        pkg = PropertyPackage.nrtl(list(SYSTEMS[system]))
    p = copy.deepcopy(pkg.params)
    entries = [(n, tuple(i)) for n, i in fit["entries"]]
    ref = (f"fit to {fit['n_points']} ThermoML {kind.upper().replace('_', ' + ')} points, "
           f"{fit['n_studies']} studies (data/README files)")
    for (n, i), v in zip(entries, fit["values"], strict=True):
        p.mean[n][i] = v
        if n == "nrtl_alpha":
            p.mean[n][i[::-1]] = v
        p.source[n][i] = int(Source.FITTED)
        p.ref[n][i] = ref
    p.correlate(f"{system}_fit" if kind == "vle" else f"{system}_{kind}_fit", entries, fit["cov"])
    me = fit["model_error"]
    if kind == "vle_lle" and target is None:
        target = "rms"
    p.sigma["gE_delta"][0] = me["sigma_delta"]
    p.source["gE_delta"][0] = int(Source.FITTED)
    p.ref["gE_delta"][0] = ("model error calibrated on held-out studies; nested 2-sigma "
                            f"coverage {me['coverage_nested']['all']['within_2_sigma']:.0%}")
    if target is not None:  # a joint fit saves one calibration per target
        cal = me["targets"][target]
        p.sigma["gE_delta"][0] = cal["sigma_delta"]
        p.ref["gE_delta"][0] = (f"model error calibrated on held-out studies ({target}); "
                                "nested 2-sigma coverage "
                                f"{cal['coverage_nested']['all']['within_2_sigma']:.0%}")
    return pkg.with_params(p)


def ethanol_water_calibrated():
    """Shortcut for ``calibrated("ethanol_water")``."""
    return calibrated("ethanol_water")
