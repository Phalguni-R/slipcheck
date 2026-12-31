import copy

from slipcheck.validate import validate

GOOD = {
    "slip_number": "A-1042",
    "supplier": "Green Valley Produce",
    "delivery_date": "12/01/2026",
    "items": [{"description": "Roma Tomatoes", "quantity": "2", "unit": "case",
               "unit_price": "18.50", "line_total": "37.00"}],
    "grand_total": "37.00",
    "received_by": "J. Patel",
}


def rules(raw):
    return {f.rule for f in validate(raw)}


def changed(**header):
    raw = copy.deepcopy(GOOD)
    raw.update(header)
    return raw


def changed_item(**fields):
    raw = copy.deepcopy(GOOD)
    raw["items"][0].update(fields)
    return raw


def test_correct_slip_has_no_flags():
    assert rules(GOOD) == set()


def test_dropped_digit_breaks_line_math():
    assert "line_math" in rules(changed_item(quantity="1"))


def test_bad_slip_number_format():
    assert "slip_number_format" in rules(changed(slip_number="6-7924"))


def test_misspelled_item_flagged():
    assert "item_spelling" in rules(changed_item(description="Roma Tomatos"))


def test_price_far_from_catalog():
    assert "price_vs_catalog" in rules(changed_item(unit_price="1850.00", line_total="3700.00"))


def test_grand_total_mismatch():
    assert "grand_total_sum" in rules(changed(grand_total="47.00"))


def test_missing_signature():
    assert "missing_signature" in rules(changed(received_by=None))


def test_no_output():
    assert rules(None) == {"no_output"}


def test_unknown_supplier():
    assert "unknown_supplier" in rules(changed(supplier="Green Vally Produce"))


def test_receiver_punctuation_is_not_a_false_alarm():
    assert "unknown_receiver" not in rules(changed(received_by="J Patel"))
    assert "unknown_receiver" in rules(changed(received_by="J. Pate1"))
