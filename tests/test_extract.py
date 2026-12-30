from datetime import date
from decimal import Decimal

import pytest

from slipcheck.extract import parse_date, parse_money, to_delivery_slip

RAW = {
    "slip_number": "F-6653",
    "supplier": "Empire Dairy Co.",
    "delivery_date": "09/04/2026",
    "items": [{"description": "Romain Lettuce", "quantity": "9", "unit": "case",
               "unit_price": "32.00", "line_total": "288.00"}],
    "grand_total": "$1,292.20",
    "received_by": None,
}


def test_parse_money_strips_symbols():
    assert parse_money("$1,292.20") == Decimal("1292.20")


def test_parse_money_rejects_garbage():
    with pytest.raises(ValueError):
        parse_money("12a.5")


def test_parse_date_us_format():
    assert parse_date("09/04/2026") == date(2026, 9, 4)


def test_to_delivery_slip_keeps_values_as_written():
    slip = to_delivery_slip(RAW)
    assert slip.items[0].description == "Romain Lettuce"   # misspelling kept
    assert slip.grand_total == Decimal("1292.20")
    assert slip.received_by is None


def test_missing_required_field_raises():
    with pytest.raises(ValueError):
        to_delivery_slip({**RAW, "supplier": None})
