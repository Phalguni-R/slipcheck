import copy
import random
from datetime import date

from slipcheck.evaluate import bootstrap_ci, compare_slip, norm, read_found
from slipcheck.generate import make_slip


def truth_and_pred():
    truth = make_slip(random.Random(3), 0)["slip"]
    pred = copy.deepcopy(truth)
    pred["delivery_date"] = date.fromisoformat(truth["delivery_date"]).strftime("%m/%d/%Y")
    return truth, pred


def test_numbers_compare_by_value():
    assert norm("unit_price", "32") == norm("unit_price", "32.00")


def test_dates_compare_by_value():
    assert norm("delivery_date", "09/04/2026") == norm("delivery_date", "2026-09-04")


def test_text_ignores_case_and_spacing_but_not_spelling():
    assert norm("description", "roma  TOMATOES") == norm("description", "Roma Tomatoes")
    assert norm("description", "Roma Tomatos") != norm("description", "Roma Tomatoes")


def test_perfect_prediction_scores_100():
    truth, pred = truth_and_pred()
    records, extra = compare_slip(truth, pred)
    assert all(r["correct"] for r in records) and extra == 0


def test_missing_row_counts_as_wrong():
    truth, pred = truth_and_pred()
    pred["items"] = pred["items"][:-1]
    records, _ = compare_slip(truth, pred)
    last = len(truth["items"]) - 1
    assert not any(r["correct"] for r in records if r["row"] == last)


def test_read_rate_finds_everything_in_perfect_output():
    truth, pred = truth_and_pred()
    assert all(read_found(truth, {"raw": pred}))


def test_bootstrap_ci_brackets_the_estimate():
    per_slip = [(9, 10)] * 50 + [(5, 10)] * 50   # true rate = 70%
    lo, hi = bootstrap_ci(per_slip)
    assert 0 <= lo <= 0.7 <= hi <= 1


def test_text_ignores_punctuation():
    assert norm("received_by", "L. Garcia") == norm("received_by", "L Garcia")
    assert norm("supplier", "Erie Meat & Poultry") == norm("supplier", "Erie Meat + Poultry")
    assert norm("slip_number", "C-7924") != norm("slip_number", "6-7924")
