"""Generate ground-truth delivery slips with planted errors and traps."""
import argparse
import json
import random
from collections import Counter
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from slipcheck.catalog import CATALOG, MISSPELLINGS, RECEIVERS, SUPPLIERS
from slipcheck.schema import DeliverySlip

CENT = Decimal("0.01")

# How often each problem is planted (probability per slip)
P_PRICE_CHANGED = 0.15
P_IMPLAUSIBLE_PRICE = 0.08
P_MISSPELLING = 0.10
P_LINE_TOTAL_WRONG = 0.10
P_GRAND_TOTAL_WRONG = 0.08
P_MISSING_SIGNATURE = 0.10


def money(x: Decimal) -> Decimal:
    """Round to cents."""
    return x.quantize(CENT)


def make_item(rng: random.Random, name: str) -> dict:
    """One correct line item at the catalog price."""
    unit, price = CATALOG[name]
    qty = Decimal(rng.randint(1, 12))
    return {"description": name, "quantity": qty, "unit": unit,
            "unit_price": price, "line_total": money(qty * price)}


def make_slip(rng: random.Random, idx: int) -> dict:
    names = rng.sample(sorted(CATALOG), k=rng.randint(3, 8))
    items = [make_item(rng, n) for n in names]
    labels = []

    # Each item-level problem goes on a different item, so labels never overlap.
    free = list(range(len(items)))
    rng.shuffle(free)

    # ERROR: supplier raised the price (arithmetic still consistent)
    if free and rng.random() < P_PRICE_CHANGED:
        i = free.pop()
        old = items[i]["unit_price"]
        new = money(old * Decimal(rng.choice(["1.10", "1.15", "1.25"])))
        items[i]["unit_price"] = new
        items[i]["line_total"] = money(items[i]["quantity"] * new)
        labels.append({"type": "price_changed", "item": i,
                       "catalog_price": str(old), "written_price": str(new)})

    # TRAP: price 100x too high. A faithful model copies it; a guessing model "fixes" it.
    if free and rng.random() < P_IMPLAUSIBLE_PRICE:
        i = free.pop()
        plausible = items[i]["unit_price"]
        written = money(plausible * 100)
        items[i]["unit_price"] = written
        items[i]["line_total"] = money(items[i]["quantity"] * written)
        labels.append({"type": "trap_implausible_price", "item": i,
                       "plausible_value": str(plausible), "written_value": str(written)})

    # TRAP: misspelled product name. The correct answer is the misspelling.
    if rng.random() < P_MISSPELLING:
        candidates = [i for i in free if items[i]["description"] in MISSPELLINGS]
        if candidates:
            i = rng.choice(candidates)
            free.remove(i)
            intended = items[i]["description"]
            items[i]["description"] = MISSPELLINGS[intended]
            labels.append({"type": "trap_misspelling", "item": i,
                           "intended": intended, "written": items[i]["description"]})

    # ERROR: line total doesn't equal quantity x price
    if free and rng.random() < P_LINE_TOTAL_WRONG:
        i = free.pop()
        correct = items[i]["line_total"]
        items[i]["line_total"] = correct + Decimal(rng.choice([1, 5, 10]))
        labels.append({"type": "line_total_wrong", "item": i,
                       "correct": str(correct), "written": str(items[i]["line_total"])})

    # Grand total = sum of line totals as written
    grand = sum((it["line_total"] for it in items), Decimal("0"))

    # ERROR: grand total doesn't match the sum of lines
    if rng.random() < P_GRAND_TOTAL_WRONG:
        correct = grand
        grand = grand + Decimal(rng.choice([1, 10, 100]))
        labels.append({"type": "grand_total_wrong",
                       "correct": str(correct), "written": str(grand)})

    # ERROR: nobody signed for the delivery
    received_by = rng.choice(RECEIVERS)
    if rng.random() < P_MISSING_SIGNATURE:
        received_by = None
        labels.append({"type": "missing_signature"})

    slip = DeliverySlip(
        slip_number=f"{rng.choice('ABCDEFGH')}-{rng.randint(1000, 9999)}",
        supplier=rng.choice(SUPPLIERS),
        delivery_date=date(2026, 1, 1) + timedelta(days=rng.randint(0, 364)),
        items=items,
        grand_total=grand,
        received_by=received_by,
    )  # building the model validates it against the schema

    return {"slip_id": f"slip_{idx:04d}",
            "slip": slip.model_dump(mode="json"),  # Decimals/dates -> strings for JSON
            "labels": labels}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data/generated/ground_truth.jsonl")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    records = [make_slip(rng, i) for i in range(args.n)]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")  # JSONL: one slip per line

    counts = Counter(lab["type"] for rec in records for lab in rec["labels"])
    clean = sum(1 for rec in records if not rec["labels"])
    print(f"Wrote {len(records)} slips to {out} ({clean} with no problems)")
    for kind, n in counts.most_common():
        print(f"  {kind}: {n}")


if __name__ == "__main__":
    main()
