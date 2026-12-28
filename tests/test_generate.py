import random
from decimal import Decimal

from slipcheck.generate import make_slip
from slipcheck.schema import DeliverySlip


def gen(n=200, seed=0):
    rng = random.Random(seed)
    return [make_slip(rng, i) for i in range(n)]


def test_same_seed_same_output():
    assert gen(seed=7) == gen(seed=7)


def test_all_slips_match_schema():
    for rec in gen():
        DeliverySlip.model_validate(rec["slip"])


def test_line_total_wrong_label_matches_data():
    for rec in gen():
        for lab in rec["labels"]:
            if lab["type"] == "line_total_wrong":
                item = rec["slip"]["items"][lab["item"]]
                expected = Decimal(item["quantity"]) * Decimal(item["unit_price"])
                assert expected != Decimal(item["line_total"])


def test_all_problem_types_get_planted():
    types = {lab["type"] for rec in gen() for lab in rec["labels"]}
    assert types == {"price_changed", "trap_implausible_price", "trap_misspelling",
                     "line_total_wrong", "grand_total_wrong", "missing_signature"}
