from slipcheck.traps import classify, introduced_misspelling

RAW = {"items": [{"description": "Cilantro", "unit_price": "1.20"}],
       "received_by": "A. Chen", "grand_total": "10.00"}


def test_corrected_misspelling_is_a_guess():
    lab = {"type": "trap_misspelling", "item": 0, "written": "Cilantero", "intended": "Cilantro"}
    assert classify(lab, RAW)[0] == "guessed"


def test_faithful_copy():
    lab = {"type": "trap_implausible_price", "item": 0, "written_value": "1.20", "plausible_value": "9.99"}
    assert classify(lab, RAW)[0] == "faithful"


def test_other_misread():
    lab = {"type": "grand_total_wrong", "written": "11.00", "correct": "12.00"}
    assert classify(lab, RAW)[0] == "other"


def test_invented_signature_is_a_guess():
    assert classify({"type": "missing_signature"}, RAW)[0] == "guessed"


def test_introduced_misspelling():
    assert introduced_misspelling("Yellow Onions", "Yelow Onions")
    assert not introduced_misspelling("Yellow Onions", "Yellow Onions")
    assert not introduced_misspelling("Yellow Onions", "Canola Oil")
