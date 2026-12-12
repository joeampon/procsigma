"""Physics sanity checks on the pinned B1 parameters (ethanol-water, NRTL, ideal vapor).

These do not run benchmark B1. They check that the pinned parameter file reproduces
known ethanol-water behavior at 1 atm, so a wrong sign or swapped index is caught.
"""

import math
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

PARAMS = Path(__file__).resolve().parent.parent / "benchmarks" / "params" / "b1_ethanol_water_column.yaml"
P_ATM = 101325.0


@pytest.fixture(scope="module")
def p():
    return yaml.safe_load(PARAMS.read_text())


def psat(c, T):
    return math.exp(c["C1"] + c["C2"] / T + c["C3"] * math.log(T) + c["C4"] * T ** c["C5"])


def gammas(p, x1, T):
    b = p["activity_model"]["b_ij_K"]
    a = p["activity_model"]["alpha"]
    t12, t21 = b["ethanol-water"] / T, b["water-ethanol"] / T
    g12, g21 = math.exp(-a * t12), math.exp(-a * t21)
    x2 = 1.0 - x1
    ln1 = x2**2 * (t21 * (g21 / (x1 + x2 * g21)) ** 2 + t12 * g12 / (x2 + x1 * g12) ** 2)
    ln2 = x1**2 * (t12 * (g12 / (x2 + x1 * g12)) ** 2 + t21 * g21 / (x1 + x2 * g21) ** 2)
    return math.exp(ln1), math.exp(ln2)


def bubble(p, x1, P=P_ATM):
    """Bubble temperature and vapor ethanol fraction, by bisection on T."""
    vp = p["vapor_pressure"]

    def f(T):
        g1, g2 = gammas(p, x1, T)
        return x1 * g1 * psat(vp["ethanol"], T) + (1 - x1) * g2 * psat(vp["water"], T) - P

    lo, hi = 300.0, 400.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    T = 0.5 * (lo + hi)
    g1, _ = gammas(p, x1, T)
    return T, x1 * g1 * psat(vp["ethanol"], T) / P


def test_pure_boiling_points(p):
    assert bubble(p, 1.0)[0] == pytest.approx(351.44, abs=0.2)  # ethanol
    assert bubble(p, 0.0)[0] == pytest.approx(373.12, abs=0.2)  # water


def test_minimum_boiling_azeotrope(p):
    xs = [0.80 + 0.001 * i for i in range(151)]
    x_az = min(xs, key=lambda x: abs(bubble(p, x)[1] - x))
    T_az = bubble(p, x_az)[0]
    # Measured: about 0.89 ethanol at 351.3 K. These parameters put it a little lower.
    assert 0.85 < x_az < 0.91
    assert T_az == pytest.approx(351.3, abs=0.5)
    assert T_az < bubble(p, 1.0)[0]


def test_feed_bubble_point_regression(p):
    # Cross-checked against thermo 0.6.1 FlashVL with the same parameters: 359.70 K, y = 0.4403.
    T, y = bubble(p, 0.10)
    assert T == pytest.approx(359.70, abs=0.05)
    assert y == pytest.approx(0.4403, abs=0.002)
