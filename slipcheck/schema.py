from datetime import date
from decimal import Decimal

from pydantic import BaseModel, Field


class LineItem(BaseModel):
    description: str                      # as written on the slip, e.g. "roma tom"
    quantity: Decimal = Field(ge=0)       # 0 allowed: item listed but not delivered
    unit: str | None = None               # "case", "lb", "bx"
    unit_price: Decimal = Field(ge=0)
    line_total: Decimal = Field(ge=0)     # as written, even if the arithmetic is wrong


class DeliverySlip(BaseModel):
    slip_number: str
    supplier: str
    delivery_date: date
    items: list[LineItem] = Field(min_length=1)
    grand_total: Decimal = Field(ge=0)
    received_by: str | None = None        # signature/name; None if missing