"""Distillation column (MESH) and benchmark B1."""

import copy
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from procsigma.props import PropertyPackage
from procsigma.units import ColumnSpec, distillation_column

pytest.importorskip("thermo")

SPEC = Path(__file__).resolve().parents[1] / "benchmarks" / "specs" / "b1_ethanol_water_column.yaml"
B1 = yaml.safe_load(SPEC.read_text())


@pytest.fixture(scope="module")
def b1():
    c = B1["units"]["C1"]
    f = B1["feeds"]["F1"]
    spec = ColumnSpec(stages=c["stages"], feed_stage=c["feed_stage"],
                      pressure=c["pressure_bar"] * 1e5, reflux_ratio=c["reflux_ratio_molar"],
                      distillate=c["distillate_kmol_h"], feed_flow=f["flow_kmol_h"],
                      feed_z=(f["mole_fractions"]["ethanol"], f["mole_fractions"]["water"]))
    pkg = PropertyPackage.nrtl(B1["components"])
    return pkg, spec, distillation_column(pkg, spec)


def test_enthalpy_of_vaporization_near_literature():
    pkg = PropertyPackage.nrtl(["ethanol", "water"])
    th = pkg.params.means()
    for i, T, lit in ((0, 351.44, 38.56e3), (1, 373.124, 40.65e3)):  # J/mol at normal bp
        pure = jnp.eye(2)[i]
        dh = pkg.h_vapor(th, T, pure) - pkg.h_liquid(th, T, pure)
        assert float(dh) == pytest.approx(lit, rel=0.02)


def test_b1_balances_close(b1):
    r = b1[2]
    ch = r["checks"]
    assert ch["max_residual"] < 1e-8
    assert ch["component_balance_kmol_h"] < 1e-9
    assert ch["energy_balance_kW"] < 1e-6
    assert ch["flows_positive"]


def test_b1_is_physically_sensible(b1):
    _, spec, r = b1
    xD = r["x_distillate"][0].value.value
    xB = r["x_bottoms"][0].value.value
    assert 0.7 < xD < 0.894  # cannot cross the azeotrope
    assert xB < 0.02
    T = np.array([e.value.value for e in r["T_stages"]])
    assert np.all(np.diff(T) > -1e-6)  # hotter going down
    assert T[0] == pytest.approx(351.3, abs=0.6)
    assert T[-1] < 373.2
    # Condenser duty is roughly the vapor flow times the heat of vaporization.
    V1 = (spec.reflux_ratio + 1) * spec.distillate * 1e3 / 3600  # mol/s
    assert r["Q_condenser_kW"].value.value == pytest.approx(V1 * 39.0, rel=0.05)


def test_b1_outputs_carry_uncertainty_and_exact_derivatives(b1):
    pkg, spec, r = b1
    Qc = r["Q_condenser_kW"]
    assert Qc.value.sigma > 0
    assert Qc.top(1)[0].param == "dhvap_f"
    c = next(c for c in Qc.budget if c.param == "dhvap_f" and c.index == (0,))
    p = copy.deepcopy(pkg.params)
    h = 1e-5
    p.mean["dhvap_f"][0] += h
    pert = distillation_column(pkg.with_params(p), spec, uncertainty=False)
    fd = (pert["Q_condenser_kW"] - Qc.value.value) / h
    assert abs(fd) == pytest.approx(np.sqrt(c.variance) / pkg.params.sigma["dhvap_f"][0],
                                    rel=1e-4)


def test_more_reflux_gives_purer_distillate(b1):
    pkg, spec, r = b1
    hi = distillation_column(pkg, ColumnSpec(**{**spec.__dict__, "reflux_ratio": 5.0}),
                             uncertainty=False)
    assert hi["x_distillate"][0] > r["x_distillate"][0].value.value
    assert hi["Q_reboiler_kW"] > r["Q_reboiler_kW"].value.value


def test_bad_column_specs_are_rejected():
    with pytest.raises(ValueError):
        ColumnSpec(30, 1, 101325.0, 3.0, 11.0, 100.0, (0.1, 0.9))
    with pytest.raises(ValueError):
        ColumnSpec(30, 20, 101325.0, 3.0, 120.0, 100.0, (0.1, 0.9))


def test_b1_stays_inside_validated_ranges(b1):
    _, _, r = b1
    assert r["warnings"] == []


def test_column_outside_a_correlation_range_widens_sigma_or_fails(b1):
    import dataclasses

    pkg, spec, base = b1
    narrow = copy.copy(pkg)  # same compiled model; only the declared ranges change
    narrow.components = [dataclasses.replace(c, psat_range=(300.0, 360.0))
                         if c.name == "water" else c for c in pkg.components]
    r = distillation_column(narrow, spec)
    assert any("water" in w and "outside the vapor pressure fit" in w for w in r["warnings"])
    # Same solution, wider error bars, weaker source.
    assert r["x_bottoms"][0].value.value == pytest.approx(base["x_bottoms"][0].value.value)
    assert r["Q_reboiler_kW"].value.sigma > base["Q_reboiler_kW"].value.sigma
    assert r["Q_reboiler_kW"].value.source >= base["Q_reboiler_kW"].value.source
    with pytest.raises(ValueError, match="outside the validated property range"):
        distillation_column(narrow, spec, strict=True)
