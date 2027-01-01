import numpy as np

from slipcheck.confidence import coverage_curve, pick_threshold, reliability, value_at

RAW = {"slip_number": "A-1", "items": [{"unit_price": "4.10"}]}


def test_value_at_header_and_rows():
    assert value_at(RAW, "slip_number", None) == "A-1"
    assert value_at(RAW, "unit_price", 0) == "4.10"
    assert value_at(RAW, "unit_price", 5) is None      # row the model didn't return


def test_coverage_curve_orders_by_confidence():
    p = np.array([0.6, 0.9, 0.7])
    y = np.array([False, True, True])
    cov, acc, thr = coverage_curve(p, y)
    assert list(thr) == [0.9, 0.7, 0.6]
    assert list(acc) == [1.0, 1.0, 2 / 3]


def test_pick_threshold_plain_accuracy():
    p = np.array([0.9, 0.8, 0.7, 0.6])
    y = np.array([True, True, True, False])
    assert pick_threshold(p, y, 0.99, z=0) == 0.7


def test_conservative_threshold_is_stricter():
    rng = np.random.default_rng(0)
    p = np.sort(rng.random(2000))[::-1]
    y = rng.random(2000) < (0.97 + 0.03 * p)   # higher score -> more likely correct
    assert pick_threshold(p, y, 0.99) >= pick_threshold(p, y, 0.99, z=0)


def test_perfect_scores_have_zero_calibration_error():
    p = np.array([1.0, 1.0, 0.0, 0.0])
    y = np.array([1.0, 1.0, 0.0, 0.0])
    _, ece = reliability(p, y)
    assert ece == 0
