import math

import pytest

from procsigma import Source, Value


def test_addition_combines_sigma_in_quadrature():
    a = Value(10.0, 3.0, Source.MEASURED)
    b = Value(5.0, 4.0, Source.MEASURED)
    c = a + b
    assert c.value == 15.0
    assert c.sigma == pytest.approx(5.0)


def test_result_source_is_least_trustworthy_input():
    measured = Value(1.0, 0.01, Source.MEASURED)
    predicted = Value(2.0, 0.2, Source.PREDICTED)
    assert (measured * predicted).source is Source.PREDICTED
    assert (measured + 1.0).source is Source.MEASURED


def test_plain_numbers_are_exact():
    a = Value(2.0, 0.1, Source.FITTED)
    b = 3 * a
    assert b.value == 6.0
    assert b.sigma == pytest.approx(0.3)
    assert b.source is Source.FITTED


def test_division_relative_errors_add_in_quadrature():
    a = Value(10.0, 0.3, Source.MEASURED)  # 3 %
    b = Value(2.0, 0.08, Source.MEASURED)  # 4 %
    c = a / b
    assert c.value == 5.0
    assert c.rel_sigma == pytest.approx(0.05)


def test_subtraction_and_reverse_ops():
    a = Value(4.0, 0.3, Source.CORRELATED)
    assert (10 - a).value == 6.0
    assert (10 - a).sigma == pytest.approx(0.3)
    assert (8 / a).value == 2.0


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        Value(1.0, -0.1)
    with pytest.raises(ValueError):
        Value(math.nan)
    with pytest.raises(ZeroDivisionError):
        Value(1.0) / Value(0.0)
