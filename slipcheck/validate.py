"""Business-rule validation: checks a model's extraction can't fake."""
import argparse
import difflib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

from slipcheck.catalog import CATALOG, RECEIVERS, SUPPLIERS
from slipcheck.evaluate import compare_slip
from slipcheck.extract import parse_date, parse_money

SLIP_NUMBER = re.compile(r"^[A-Z]-\d{4}$")     # e.g. C-7924
TOLERANCE = Decimal("0.01")                    # allow 1 cent of rounding
PRICE_TOLERANCE = Decimal("0.02")              # flag prices >2% away from catalog
EARLIEST, LATEST = date(2020, 1, 1), date(2027, 12, 31)
CATALOG_LOWER = {name.lower(): name for name in CATALOG}


@dataclass
class Flag:
    rule: str          # which rule fired
    fields: list       # [(field, row), ...]; row is None for header fields
    message: str       # human-readable reason, shown to the reviewer


def catalog_lookup(description: str) -> str | None:
    """Exact catalog name, or the closest one if it's similar enough, else None."""
    d = description.lower()
    if d in CATALOG_LOWER:
        return CATALOG_LOWER[d]
    close = difflib.get_close_matches(d, list(CATALOG_LOWER), n=1, cutoff=0.75)
    return CATALOG_LOWER[close[0]] if close else None


def number_or_flag(value, field, row, flags):
    """Parse a number; if it can't be read, record a flag and return None."""
    try:
        if value is None:
            raise ValueError
        return parse_money(value)
    except ValueError:
        flags.append(Flag("unreadable_number", [(field, row)], f"{field} is not a number: {value!r}"))
        return None


def validate(raw: dict | None) -> list[Flag]:
    if not raw:
        return [Flag("no_output", [("*", None)], "model returned nothing")]
    flags: list[Flag] = []

    # Header checks
    sn = (raw.get("slip_number") or "").strip()
    if not SLIP_NUMBER.match(sn):
        flags.append(Flag("slip_number_format", [("slip_number", None)],
                          f"expected a slip number like 'C-1234', got {sn!r}"))

    try:
        d = parse_date(raw.get("delivery_date") or "")
        if not EARLIEST <= d <= LATEST:
            raise ValueError
    except ValueError:
        flags.append(Flag("bad_date", [("delivery_date", None)],
                          f"date is not valid: {raw.get('delivery_date')!r}"))

    if not (raw.get("received_by") or "").strip():
        flags.append(Flag("missing_signature", [("received_by", None)], "no one signed for this delivery"))
    
    def key(text):  # compare names ignoring case, spaces and punctuation
        return re.sub(r"[^a-z0-9]", "", (text or "").lower())

    supplier = raw.get("supplier")
    if key(supplier) not in {key(s) for s in SUPPLIERS}:
        flags.append(Flag("unknown_supplier", [("supplier", None)], f"{supplier!r} is not a known supplier"))

    receiver = raw.get("received_by")
    if key(receiver) and key(receiver) not in {key(r) for r in RECEIVERS}:
        flags.append(Flag("unknown_receiver", [("received_by", None)], f"{receiver!r} is not on the staff list"))   

    # Row checks
    line_totals = []
    for i, item in enumerate(raw.get("items") or []):
        qty = number_or_flag(item.get("quantity"), "quantity", i, flags)
        price = number_or_flag(item.get("unit_price"), "unit_price", i, flags)
        total = number_or_flag(item.get("line_total"), "line_total", i, flags)
        line_totals.append(total)

        if None not in (qty, price, total) and abs(qty * price - total) > TOLERANCE:
            flags.append(Flag("line_math", [("quantity", i), ("unit_price", i), ("line_total", i)],
                              f"row {i + 1}: {qty} x {price} = {qty * price}, but slip says {total}"))

        desc = (item.get("description") or "").strip()
        match = catalog_lookup(desc)
        if match is None:
            flags.append(Flag("unknown_item", [("description", i)], f"row {i + 1}: {desc!r} is not in the catalog"))
            continue
        unit, catalog_price = CATALOG[match]
        if match.lower() != desc.lower():
            flags.append(Flag("item_spelling", [("description", i)],
                              f"row {i + 1}: {desc!r} looks like catalog item {match!r}"))
        if (item.get("unit") or "").strip().lower() != unit:
            flags.append(Flag("unit_mismatch", [("unit", i)],
                              f"row {i + 1}: unit {item.get('unit')!r}, catalog says {unit!r}"))
        if price is not None and abs(price - catalog_price) > PRICE_TOLERANCE * catalog_price:
            flags.append(Flag("price_vs_catalog", [("unit_price", i)],
                              f"row {i + 1}: price {price}, catalog price {catalog_price}"))

    # Total check
    grand = number_or_flag(raw.get("grand_total"), "grand_total", None, flags)
    if grand is not None and line_totals and None not in line_totals:
        if abs(sum(line_totals) - grand) > TOLERANCE:
            involved = [("grand_total", None)] + [("line_total", i) for i in range(len(line_totals))]
            flags.append(Flag("grand_total_sum", involved,
                              f"lines add up to {sum(line_totals)}, but grand total says {grand}"))
    return flags


# ---------- Measuring how well the rules work ----------
# Which rule should fire for each planted problem in the ground truth
EXPECTED_RULE = {
    "price_changed": "price_vs_catalog",
    "trap_implausible_price": "price_vs_catalog",
    "trap_misspelling": "item_spelling",
    "line_total_wrong": "line_math",
    "grand_total_wrong": "grand_total_sum",
    "missing_signature": "missing_signature",
}


def flagged_fields(flags: list[Flag]) -> set:
    return {(f, r) for flag in flags for f, r in flag.fields}


def fired(flags: list[Flag], rule: str, row=None) -> bool:
    return any(f.rule == rule and (row is None or any(r == row for _, r in f.fields)) for f in flags)


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.1f}%)" if b else f"{a}/0"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="folder name inside data/results")
    parser.add_argument("--truth", default="data/generated/ground_truth.jsonl")
    parser.add_argument("--results", default="data/results")
    parser.add_argument("--out", default="data/reports")
    args = parser.parse_args()

    with open(args.truth) as f:
        truth_by_id = {rec["slip_id"]: rec for rec in map(json.loads, f)}
    results = [json.loads(p.read_text()) for p in sorted((Path(args.results) / args.model).glob("*.json"))]

    s, rule_counts, silent = Counter(), Counter(), Counter()
    planted, planted_hit = Counter(), Counter()
    saved = []

    for res in results:
        truth_rec = truth_by_id[res["slip_id"]]
        raw = res.get("raw")
        flags = validate(raw)
        everything = any(f.rule == "no_output" for f in flags)

        records, _ = compare_slip(truth_rec["slip"], raw)
        wrong = {(r["field"], r["row"]) for r in records if not r["correct"]}
        caught = wrong if everything else wrong & flagged_fields(flags)

        s["fields_wrong"] += len(wrong)
        s["fields_caught"] += len(caught)
        for field, _ in wrong - caught:
            silent[field] += 1

        if wrong:
            s["error_slips"] += 1
            s["error_slips_flagged"] += bool(flags)
        else:
            s["perfect_slips"] += 1
            if flags and truth_rec["labels"]:
                s["perfect_flagged_paper_problem"] += 1
            elif flags:
                s["perfect_false_alarm"] += 1
            elif not truth_rec["labels"]:
                s["perfect_no_problem"] += 1

        for f in flags:
            rule_counts[f.rule] += 1
        for lab in truth_rec["labels"]:
            planted[lab["type"]] += 1
            planted_hit[lab["type"]] += fired(flags, EXPECTED_RULE[lab["type"]], lab.get("item"))

        saved.append({"slip_id": res["slip_id"], "difficulty": res["difficulty"],
                      "flags": [asdict(f) for f in flags]})

    clean_total = s["perfect_no_problem"] + s["perfect_false_alarm"]
    print(f"\nValidation report: {args.model} ({len(results)} slips)\n")
    print("Model errors caught by the rules")
    print(f"  wrong fields flagged:          {pct(s['fields_caught'], s['fields_wrong'])}")
    print(f"  slips with errors sent to review: {pct(s['error_slips_flagged'], s['error_slips'])}")
    print("\nSlips the model read perfectly")
    print(f"  flagged because the paper has a real problem: {s['perfect_flagged_paper_problem']}")
    print(f"  false alarms (nothing wrong anywhere):        {pct(s['perfect_false_alarm'], clean_total)}")
    print("\nPlanted problems detected")
    for kind in EXPECTED_RULE:
        if planted[kind]:
            print(f"  {kind:<24}{pct(planted_hit[kind], planted[kind])}")
    print("\nSilent errors the rules can't see (left for confidence scoring)")
    for field, n in silent.most_common():
        print(f"  {field:<16}{n}")
    print("\nHow often each rule fired")
    for rule, n in rule_counts.most_common():
        print(f"  {rule:<22}{n}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / f"validation_{args.model}.jsonl"
    with out_path.open("w") as f:
        for row in saved:
            f.write(json.dumps(row) + "\n")
    print(f"\nSaved flags per slip to {out_path}")


if __name__ == "__main__":
    main()
