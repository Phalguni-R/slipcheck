from decimal import Decimal

import pytest
from pydantic import ValidationError

from slipcheck.schema import DeliverySlip

VALID = {
    "slip_number": "A-1042",
    "supplier": "Green Valley Produce",
    "delivery_date": "2026-12-01",
    "items": [
        {"description": "roma tomatoes", "quantity": "2", "unit": "case",
         "unit_price": "18.50", "line_total": "37.00"},
    ],
    "grand_total": "37.00",
    "received_by": "J. Patel",
}


def test_valid_slip_parses_and_coerces_types():
    slip = DeliverySlip.model_validate(VALID)
    assert slip.items[0].unit_price == Decimal("18.50")
    assert slip.delivery_date.year == 2026


def test_wrong_arithmetic_still_parses():
    bad_math = {**VALID, "grand_total": "99.00"}
    DeliverySlip.model_validate(bad_math)  # schema must NOT reject this


def test_negative_quantity_rejected():
    bad = {**VALID, "items": [{**VALID["items"][0], "quantity": "-1"}]}
    with pytest.raises(ValidationError):
        DeliverySlip.model_validate(bad)


def test_empty_items_rejected():
    with pytest.raises(ValidationError):
        DeliverySlip.model_validate({**VALID, "items": []})