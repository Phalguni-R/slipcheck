"""Does the model read what's written, or guess what's plausible?"""
import argparse
import difflib
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from slipcheck.confidence import value_at
from slipcheck.evaluate import compare_slip, load_results, norm

# label type -> (field it affects, label key for what's WRITTEN, label key for the plausible GUESS)
TRAPS = {
    "trap_misspelling":       ("description", "written", "intended"),
    "trap_implausible_price": ("unit_price", "written_value", "plausible_value"),
    "price_changed":          ("unit_price", "written_price", "catalog_price"),
    "line_total_wrong":       ("line_total", "written", "correct"),
    "grand_total_wrong":      ("grand_total", "written", "correct"),
    "missing_signature":      ("received_by", None, None),   # written = blank
}
DIFFICULTIES = ["clean", "medium", "hard", "extreme"]
VERDICTS = ["faithful", "guessed", "other"]


def classify(label: dict, raw: dict | None):
    """Did the model copy what's written, return the plausible value, or something else?"""
    field, written_key, plausible_key = TRAPS[label["type"]]
    pred = value_at(raw, field, label.get("item"))
    if label["type"] == "missing_signature":
        verdict = "faithful" if norm(field, pred) is None else "guessed"   # invented a name
        return verdict, pred, None, None
    written, plausible = label[written_key], label[plausible_key]
    if norm(field, pred) == norm(field, written):
        verdict = "faithful"
    elif norm(field, pred) == norm(field, plausible):
        verdict = "guessed"
    else:
        verdict = "other"
    return verdict, pred, written, plausible


def introduced_misspelling(truth, pred) -> bool:
    """Model turned a correctly written word into a near-miss (e.g. Yellow -> Yelow)."""
    if truth is None or pred is None:
        return False
    a, b = norm("description", truth), norm("description", pred)
    return a != b and difflib.SequenceMatcher(None, a, b).ratio() >= 0.85


def analyze(results: dict, truth_by_id: dict) -> dict:
    by_type = defaultdict(Counter)       # trap type -> verdict counts
    by_diff = defaultdict(Counter)       # difficulty -> verdict counts (all traps)
    control_wrong, control_total = Counter(), Counter()
    introduced, text_total = Counter(), Counter()
    examples = []

    for sid, res in results.items():
        rec, raw = truth_by_id[sid], res.get("raw")
        touched = set()
        for lab in rec["labels"]:
            field = TRAPS[lab["type"]][0]
            touched.add((field, lab.get("item")))
            verdict, pred, written, plausible = classify(lab, raw)
            by_type[lab["type"]][verdict] += 1
            by_diff[res["difficulty"]][verdict] += 1
            if verdict == "guessed":
                examples.append({"slip_id": sid, "difficulty": res["difficulty"], "type": lab["type"],
                                 "written": written, "plausible": plausible, "model": pred})

        # Control: ordinary fields (not touched by any trap) on every slip
        records, _ = compare_slip(rec["slip"], raw)
        for r in records:
            if (r["field"], r["row"]) in touched:
                continue
            control_total[r["field"]] += 1
            control_wrong[r["field"]] += not r["correct"]
            if r["field"] in ("description", "supplier"):
                text_total[r["field"]] += 1
                introduced[r["field"]] += introduced_misspelling(r["truth"], r["pred"])

    return {"by_type": by_type, "by_diff": by_diff, "examples": examples,
            "control": {f: control_wrong[f] / control_total[f] for f in control_total},
            "introduced": introduced, "text_total": text_total, "n_slips": len(results)}


def rate(counter, key):
    n = sum(counter.values())
    return counter[key] / n if n else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--truth", default="data/generated/ground_truth.jsonl")
    parser.add_argument("--results", default="data/results")
    parser.add_argument("--out", default="data/reports")
    args = parser.parse_args()

    with open(args.truth) as f:
        truth_by_id = {rec["slip_id"]: rec for rec in map(json.loads, f)}
    models = {m: r for m, r in load_results(args.results).items() if "raw" in next(iter(r.values()))}

    analyses = {}
    for model, results in models.items():
        a = analyze(results, truth_by_id)
        analyses[model] = a
        print(f"\n=== {model} ({a['n_slips']} slips) ===")
        print(f"{'Trap / paper problem':<24}{'n':>4}{'faithful':>10}{'guessed':>10}{'other':>8}"
              f"{'normal error rate':>20}")
        for kind, counts in a["by_type"].items():
            field = TRAPS[kind][0]
            n = sum(counts.values())
            print(f"{kind:<24}{n:>4}" + "".join(f"{100 * counts[v] / n:>9.0f}%" if v != 'other'
                  else f"{100 * counts[v] / n:>7.0f}%" for v in VERDICTS)
                  + f"{100 * a['control'].get(field, 0):>19.1f}%")

        print("\nGuess rate by difficulty (all traps combined)")
        for d in DIFFICULTIES:
            c = a["by_diff"].get(d, Counter())
            n = sum(c.values())
            if n:
                print(f"  {d:<9}{c['guessed']:>3}/{n:<4} ({100 * c['guessed'] / n:.0f}%)")

        print("\nMisspellings INTRODUCED into correctly written text")
        for f in ("description", "supplier"):
            print(f"  {f:<12}{a['introduced'][f]} of {a['text_total'][f]} fields")

        print("\nExamples of guessing")
        for e in a["examples"][:8]:
            print(f"  {e['slip_id']} ({e['difficulty']}) {e['type']}: "
                  f"written {e['written']!r}, plausible {e['plausible']!r} -> model {e['model']!r}")

    # Chart: guess rate by difficulty, one bar per model
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    width = 0.8 / max(len(analyses), 1)
    plt.figure(figsize=(7, 4))
    for i, (model, a) in enumerate(analyses.items()):
        vals = [100 * (rate(a["by_diff"].get(d, Counter()), "guessed") or 0) for d in DIFFICULTIES]
        plt.bar([x + i * width for x in range(len(DIFFICULTIES))], vals, width, label=model)
    plt.xticks([x + width * (len(analyses) - 1) / 2 for x in range(len(DIFFICULTIES))], DIFFICULTIES)
    plt.ylabel("Traps where the model guessed (%)")
    plt.title("Guessing instead of reading, by photo difficulty")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "guess_rate.png", dpi=150)
    plt.close()

    summary = {m: {"by_type": {k: dict(v) for k, v in a["by_type"].items()},
                   "by_difficulty": {k: dict(v) for k, v in a["by_diff"].items()},
                   "control_error_rate": a["control"],
                   "introduced_misspellings": dict(a["introduced"]),
                   "examples": a["examples"]} for m, a in analyses.items()}
    (out / "traps_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nChart: {out}/guess_rate.png | Summary: {out}/traps_summary.json")


if __name__ == "__main__":
    main()
