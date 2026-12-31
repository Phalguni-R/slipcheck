"""Score every model's results against ground truth."""
import argparse
import json
import random
import re
import statistics
from collections import defaultdict
from datetime import date
from pathlib import Path

from slipcheck.extract import parse_date, parse_money

HEADER_FIELDS = ["slip_number", "supplier", "delivery_date", "grand_total", "received_by"]
ITEM_FIELDS = ["description", "quantity", "unit", "unit_price", "line_total"]
NUMERIC_FIELDS = {"quantity", "unit_price", "line_total", "grand_total"}
SKIP_FOR_READ_RATE = {"quantity", "unit"}  # too short to search for fairly in raw text


# ---------- What counts as "the same" ----------
def norm(field, value):
    """Turn a value into a comparable form."""
    if value is None:
        return None
    s = " ".join(str(value).split())          # collapse extra spaces
    if not s:
        return None
    if field in NUMERIC_FIELDS:
        try:
            return parse_money(s)              # "32" == "32.00"
        except ValueError:
            return ("unparseable", s)
    if field == "delivery_date":
        try:
            return parse_date(s)               # "09/04/2026" == "2026-09-04"
        except ValueError:
            return ("unparseable", s)
    return re.sub(r"[^a-z0-9]", "", s.lower())  # ignore case, spaces, punctuation; NOT spelling

# ---------- Field accuracy (structured models) ----------
def compare_slip(truth: dict, pred: dict | None):
    """One record per ground-truth field saying whether the model got it right.
    Rows are matched by position. Returns (records, number of extra predicted rows)."""
    pred = pred or {}
    records = []
    for f in HEADER_FIELDS:
        p = pred.get(f)
        records.append({"field": f, "row": None, "truth": truth[f], "pred": p,
                        "correct": norm(f, truth[f]) == norm(f, p)})

    pred_items = pred.get("items") or []
    for i, item in enumerate(truth["items"]):
        p_item = pred_items[i] if i < len(pred_items) else {}
        for f in ITEM_FIELDS:
            p = p_item.get(f)
            records.append({"field": f, "row": i, "truth": item[f], "pred": p,
                            "correct": norm(f, item[f]) == norm(f, p)})

    return records, max(0, len(pred_items) - len(truth["items"]))


# ---------- Read rate (works for every model, including Tesseract) ----------
def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def as_written(field, value) -> str:
    """The value as it appears on the slip image."""
    if field == "delivery_date":
        return date.fromisoformat(value).strftime("%m/%d/%Y")
    return str(value)


def written_values(truth: dict):
    for f in HEADER_FIELDS:
        if truth[f] is not None and f not in SKIP_FOR_READ_RATE:
            yield as_written(f, truth[f])
    for item in truth["items"]:
        for f in ITEM_FIELDS:
            if item[f] is not None and f not in SKIP_FOR_READ_RATE:
                yield as_written(f, item[f])


def output_text(result: dict) -> str:
    """All text a model produced, as one string."""
    if "text" in result:                        # Tesseract
        return result["text"] or ""
    raw = result.get("raw") or {}
    parts = [raw.get(f) for f in HEADER_FIELDS]
    for item in raw.get("items") or []:
        parts += [item.get(f) for f in ITEM_FIELDS]
    return " | ".join(str(p) for p in parts if p is not None)


def read_found(truth: dict, result: dict) -> list[bool]:
    text = squash(output_text(result))
    return [squash(v) in text for v in written_values(truth)]


# ---------- Confidence intervals ----------
def bootstrap_ci(per_slip: list[tuple[int, int]], n_boot: int = 1000, seed: int = 0):
    """95% CI by resampling whole slips. per_slip = [(correct, total), ...]."""
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        sample = [per_slip[rng.randrange(len(per_slip))] for _ in per_slip]
        stats.append(sum(c for c, _ in sample) / sum(t for _, t in sample))
    stats.sort()
    return stats[int(0.025 * n_boot)], stats[int(0.975 * n_boot) - 1]


# ---------- Putting it together ----------
def rate(c, t):
    return c / t if t else None


def summarize(model: str, results: dict, truth_by_id: dict, ids: list[str]):
    structured = "raw" in results[ids[0]]
    per_slip_read, per_slip_field, field_records = [], [], []
    by_field = defaultdict(lambda: [0, 0])
    by_diff = defaultdict(lambda: [0, 0])
    exact = parsed = extra = 0

    for sid in ids:
        res, truth = results[sid], truth_by_id[sid]["slip"]
        found = read_found(truth, res)
        per_slip_read.append((sum(found), len(found)))

        if structured:
            recs, extra_rows = compare_slip(truth, res.get("raw"))
            correct = sum(r["correct"] for r in recs)
            per_slip_field.append((correct, len(recs)))
            exact += correct == len(recs) and extra_rows == 0
            parsed += bool(res.get("parsed_ok"))
            extra += extra_rows
            for r in recs:
                by_field[r["field"]][0] += r["correct"]
                by_field[r["field"]][1] += 1
                by_diff[res["difficulty"]][0] += r["correct"]
                by_diff[res["difficulty"]][1] += 1
                field_records.append({"model": model, "slip_id": sid,
                                      "difficulty": res["difficulty"], **r})

    lat = sorted(r["latency_s"] for r in (results[i] for i in ids) if r.get("latency_s") is not None)
    summary = {
        "model": model,
        "n_slips": len(ids),
        "read_rate": rate(sum(c for c, _ in per_slip_read), sum(t for _, t in per_slip_read)),
        "read_rate_ci": bootstrap_ci(per_slip_read),
        "latency_median_s": round(statistics.median(lat), 2) if lat else None,
        "latency_p95_s": lat[int(0.95 * (len(lat) - 1))] if lat else None,
    }
    if structured:
        summary.update({
            "field_accuracy": rate(sum(c for c, _ in per_slip_field), sum(t for _, t in per_slip_field)),
            "field_accuracy_ci": bootstrap_ci(per_slip_field),
            "slip_exact_match": rate(exact, len(ids)),
            "parse_ok_rate": rate(parsed, len(ids)),
            "extra_rows": extra,
            "by_field": {f: rate(*v) for f, v in by_field.items()},
            "by_difficulty": {d: rate(*v) for d, v in sorted(by_diff.items())},
        })
    return summary, field_records


def load_results(results_dir: str) -> dict:
    models = {}
    for d in sorted(Path(results_dir).iterdir()):
        files = list(d.glob("*.json")) if d.is_dir() else []
        if files:                                   # skip empty folders
            loaded = [json.loads(p.read_text()) for p in files]
            models[d.name] = {r["slip_id"]: r for r in loaded}
    return models


def pct(x):
    return "    -  " if x is None else f"{100 * x:6.1f}%"


def ci(c):
    return "" if not c else f"[{100 * c[0]:.1f}-{100 * c[1]:.1f}]"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--truth", default="data/generated/ground_truth.jsonl")
    parser.add_argument("--results", default="data/results")
    parser.add_argument("--out", default="data/reports")
    parser.add_argument("--subset", choices=["common", "all"], default="common",
                        help="common = only slips every model has results for")
    args = parser.parse_args()

    with open(args.truth) as f:
        truth_by_id = {rec["slip_id"]: rec for rec in map(json.loads, f)}
    models = load_results(args.results)
    if not models:
        raise SystemExit(f"No results found in {args.results}")
    common = sorted(set.intersection(*(set(r) for r in models.values())))

    summaries, all_records = [], []
    for model, results in models.items():
        ids = common if args.subset == "common" else sorted(results)
        s, recs = summarize(model, results, truth_by_id, ids)
        summaries.append(s)
        all_records += recs

    # ---- Print report ----
    print(f"\nSubset: {args.subset}" + (f" ({len(common)} slips)" if args.subset == "common" else ""))
    print(f"\n{'Model':<24}{'n':>5}  {'Read rate':<22}{'Field acc':<22}{'Exact slips':>11}{'Median s':>10}")
    for s in summaries:
        print(f"{s['model']:<24}{s['n_slips']:>5}  {pct(s['read_rate'])} {ci(s['read_rate_ci']):<14}"
              f"{pct(s.get('field_accuracy'))} {ci(s.get('field_accuracy_ci')):<14}"
              f"{pct(s.get('slip_exact_match')):>11}{str(s['latency_median_s']):>10}")

    structured = [s for s in summaries if "field_accuracy" in s]
    if structured:
        print(f"\nField accuracy by difficulty\n{'':<14}" + "".join(f"{s['model']:>24}" for s in structured))
        for d in ["clean", "medium", "hard", "extreme"]:
            print(f"{d:<14}" + "".join(f"{pct(s['by_difficulty'].get(d)):>24}" for s in structured))
        print(f"\nField accuracy by field\n{'':<14}" + "".join(f"{s['model']:>24}" for s in structured))
        for f in HEADER_FIELDS + ITEM_FIELDS:
            print(f"{f:<14}" + "".join(f"{pct(s['by_field'].get(f)):>24}" for s in structured))

    # ---- Save ----
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"summary_{args.subset}.json").write_text(json.dumps(summaries, indent=2))
    with (out / f"field_results_{args.subset}.jsonl").open("w") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")
    print(f"\nSaved summary and per-field results to {out}/")


if __name__ == "__main__":
    main()
