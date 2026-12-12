"""A binary NRTL parameter set can give two separate liquid-liquid gaps at one
temperature. mutual_solubility must then split a feed inside a gap, never a stable
feed between the gaps, and say that a second gap exists."""

import copy

import numpy as np
import pytest

pytest.importorskip("thermo")

# Joint VLE/LLE/VLLE NRTL values for 1-butanol + water from a refit with the
# Gomis 2007 VLE (nrtl_a 01, 10, nrtl_b 01, 10, alpha). At 288.15 K they give an
# aqueous gap and a second, narrower gap on the butanol-rich side.
TWO_GAP = {("nrtl_a", (0, 1)): -7.5134, ("nrtl_a", (1, 0)): 3.4686,
           ("nrtl_b", (0, 1)): 3070.99, ("nrtl_b", (1, 0)): 41.740,
           ("nrtl_alpha", (0, 1)): 0.43443, ("nrtl_alpha", (1, 0)): 0.43443}


@pytest.fixture(scope="module")
def two_gap():
    from procsigma.data import calibrated

    base = calibrated("butanol_water", "lle")
    p = copy.deepcopy(base.params)
    for (name, ij), v in TWO_GAP.items():
        p.mean[name][ij] = v
    return base.with_params(p)


def test_model_really_has_two_gaps_at_288_K(two_gap):
    ranges = two_gap._unstable_ranges(288.15)
    assert len(ranges) == 2
    (lo1, hi1), (lo2, hi2) = ranges
    assert hi1 < lo2  # a stable stretch lies between them
    mid = 0.5 * (lo1 + hi2)  # the old feed: midpoint of all unstable points
    assert hi1 < mid < lo2
    one = two_gap.lle_TP(288.15, np.array([mid, 1 - mid]), uncertainty=False)
    assert one["phase"] == "one liquid"


def test_mutual_solubility_splits_the_widest_gap_and_warns(two_gap):
    o = two_gap.mutual_solubility(288.15, uncertainty=False)
    assert o["phase"] == "two liquids"
    assert float(o["x_II"][0]) < 0.05
    assert float(o["x_I"][0]) > 0.3
    assert any("2 liquid-liquid gaps" in w for w in o["warnings"])


def test_one_gap_gives_no_warning(two_gap):
    o = two_gap.mutual_solubility(318.15, uncertainty=False)
    assert len(two_gap._unstable_ranges(318.15)) == 1
    assert not any("gaps" in w for w in o["warnings"])
