"""Confidence scores for every extracted field, calibrated on held-out slips."""
import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                 # save charts to files, don't open windows
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

from slipcheck.evaluate import HEADER_FIELDS, ITEM_FIELDS, compare_slip, norm
from slipcheck.validate import flagged_fields, validate

FIELDS = HEADER_FIELDS + ITEM_FIELDS
FEATURES = ["flagged", "disagree", "slip_flags", "slip_disagree_rate"] + [f"is_{f}" for f in FIELDS]


# ---------- Signals (features) for each field ----------
def value_at(raw, field, row):
    """The model's value for one field (row=None for header fields)."""
    if not raw:
        return None
    if row is None:
        return raw.get(field)
    items = raw.get("items") or []
    return items[row].get(field) if row < len(items) else None


def field_rows(slip_id, truth, main_raw, second_raw):
    """One row per ground-truth field: runtime signals + whether the main read was correct."""
    records, _ = compare_slip(truth, main_raw)
    flags = validate(main_raw)
    flagged = flagged_fields(flags)
    everything = any(f.rule == "no_output" for f in flags)

    disagree = [norm(r["field"], value_at(main_raw, r["field"], r["row"]))
                != norm(r["field"], value_at(second_raw, r["field"], r["row"])) for r in records]
    slip_disagree_rate = sum(disagree) / len(records)

    rows = []
    for r, d in zip(records, disagree):
        feats = {
            "flagged": float(everything or (r["field"], r["row"]) in flagged),
            "disagree": float(d),
            "slip_flags": min(len(flags), 10) / 10,      # scaled to 0-1
            "slip_disagree_rate": slip_disagree_rate,
        }
        for f in FIELDS:
            feats[f"is_{f}"] = float(r["field"] == f)      # one-hot field type
        rows.append({"slip_id": slip_id, "field": r["field"], "row": r["row"],
                     "truth": r["truth"], "pred": r["pred"], "correct": r["correct"],
                     "features": feats})
    return rows


# ---------- Measuring ----------
def coverage_curve(p, y):
    """Approve fields from most to least confident. Returns coverage, accuracy, thresholds."""
    order = np.argsort(-p)
    n_approved = np.arange(1, len(y) + 1)
    accuracy = np.cumsum(y[order]) / n_approved
    return n_approved / len(y), accuracy, p[order]


def wilson_lower(correct, n, z=1.96):
    """Low end of the 95% range for accuracy, given `correct` right out of `n`."""
    phat = correct / n
    centre = phat + z ** 2 / (2 * n)
    margin = z * np.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2))
    return (centre - margin) / (1 + z ** 2 / n)


def pick_threshold(p, y, target, z=1.96):
    """Lowest threshold where we're ~95% sure the approved fields meet the target.
    z=0 means 'just use the observed accuracy' (the old, overconfident behaviour)."""
    order = np.argsort(-p)
    n = np.arange(1, len(y) + 1)
    lower = wilson_lower(np.cumsum(y[order]), n, z)
    ok = np.where(lower >= target)[0]
    return float(p[order][ok.max()]) if len(ok) else 1.01

def reliability(p, y, bins=10):
    """Per confidence bin: average score vs actual accuracy. Also ECE (average gap)."""
    edges = np.linspace(0, 1, bins + 1)
    points, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.sum():
            conf, acc = p[m].mean(), y[m].mean()
            points.append((conf, acc, int(m.sum())))
            ece += m.sum() / len(p) * abs(conf - acc)
    return points, ece


def strategy(name, approve, y):
    k = int(approve.sum())
    return {"name": name, "coverage": k / len(y),
            "accuracy": float(y[approve].mean()) if k else float("nan"),
            "errors_let_through": int((approve & ~y).sum())}


def load_dir(path):
    out = {}
    for p in Path(path).glob("*.json"):
        r = json.loads(p.read_text())
        out[r["slip_id"]] = r
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--truth", default="data/generated/ground_truth.jsonl")
    parser.add_argument("--results", default="data/results")
    parser.add_argument("--samples", default="data/samples")
    parser.add_argument("--target", type=float, default=0.995, help="accuracy required for auto-approve")
    parser.add_argument("--out", default="data/reports")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.truth) as f:
        truth_by_id = {rec["slip_id"]: rec for rec in map(json.loads, f)}
    main_res = load_dir(Path(args.results) / args.model)
    second_res = load_dir(Path(args.samples) / args.model)
    ids = sorted(set(main_res) & set(second_res))
    if not ids:
        raise SystemExit("No slips have both a main result and a second opinion yet.")

    # Split by slip, 50/50. Fields from one slip never end up on both sides.
    rng = random.Random(args.seed)
    shuffled = ids[:]
    rng.shuffle(shuffled)
    train_ids = set(shuffled[: len(ids) // 2])

    rows = []
    for sid in ids:
        rows += field_rows(sid, truth_by_id[sid]["slip"], main_res[sid].get("raw"), second_res[sid].get("raw"))
    X = np.array([[r["features"][k] for k in FEATURES] for r in rows])
    y = np.array([r["correct"] for r in rows], dtype=bool)
    is_train = np.array([r["slip_id"] in train_ids for r in rows])

    # Learn weights and the threshold on the TRAIN half only
    clf = LogisticRegression(max_iter=1000).fit(X[is_train], y[is_train])
    p = clf.predict_proba(X)[:, 1]
    threshold = pick_threshold(p[is_train], y[is_train], args.target)

    # Everything below is measured on the TEST half
    te = ~is_train
    p_te, y_te, X_te = p[te], y[te], X[te]
    flagged = X_te[:, FEATURES.index("flagged")] == 1
    disagree = X_te[:, FEATURES.index("disagree")] == 1

    strategies = [
        strategy("Approve everything", np.ones_like(y_te), y_te),
        strategy("Rules only", ~flagged, y_te),
        strategy("Rules + agreement", ~flagged & ~disagree, y_te),
        strategy(f"Confidence >= {threshold:.3f}", p_te >= threshold, y_te),
    ]
    points, ece = reliability(p_te, y_te)

    silent = ~y_te & ~flagged                      # errors no rule caught
    silent_caught = int((silent & (p_te < threshold)).sum())

    test_slips = sorted({r["slip_id"] for r, t in zip(rows, te) if t})
    approve_te = p_te >= threshold
    te_rows = [r for r, t in zip(rows, te) if t]
    slip_auto, slip_auto_wrong = 0, 0
    for sid in test_slips:
        idx = [i for i, r in enumerate(te_rows) if r["slip_id"] == sid]
        if all(approve_te[i] for i in idx):
            slip_auto += 1
            slip_auto_wrong += not all(y_te[i] for i in idx)

    # ---- Report ----
    print(f"\nConfidence report: {args.model}")
    print(f"Train: {len(train_ids)} slips | Test: {len(test_slips)} slips, {len(y_te)} fields, "
          f"{int((~y_te).sum())} wrong\n")
    print(f"{'Strategy':<26}{'Auto-approved':>14}{'Accuracy':>11}{'Errors let through':>20}")
    for s in strategies:
        print(f"{s['name']:<26}{100 * s['coverage']:>13.1f}%{100 * s['accuracy']:>10.2f}%"
              f"{s['errors_let_through']:>20}")
    print(f"\nSilent errors (no rule fired) sent to review by confidence: {silent_caught}/{int(silent.sum())}")
    print(f"Slips fully auto-approved: {slip_auto}/{len(test_slips)} "
          f"({100 * slip_auto / len(test_slips):.1f}%), of which {slip_auto_wrong} contain an error")
    print(f"Calibration error (ECE): {ece:.4f}  (0 = perfectly honest scores)")
    print("\nWhat each signal does (negative = lowers confidence)")
    for name, w in sorted(zip(FEATURES, clf.coef_[0]), key=lambda t: t[1]):
        print(f"  {name:<22}{w:+.2f}")

    # ---- Charts ----
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cov, acc, _ = coverage_curve(p_te, y_te)
    plt.figure(figsize=(7, 4.5))
    plt.plot(100 * cov, 100 * acc, label="Confidence threshold (test slips)")
    plt.axhline(100 * args.target, linestyle="--", color="grey", label=f"{100 * args.target:.0f}% target")
    for s in strategies:
        plt.scatter(100 * s["coverage"], 100 * s["accuracy"], zorder=3)
        plt.annotate(s["name"], (100 * s["coverage"], 100 * s["accuracy"]),
                     textcoords="offset points", xytext=(5, -12), fontsize=8)
    plt.xlabel("Fields auto-approved (%)")
    plt.ylabel("Accuracy of auto-approved fields (%)")
    plt.title("How much can be automated at each accuracy level")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(out / "coverage_accuracy.png", dpi=150)
    plt.close()

    plt.figure(figsize=(4.5, 4.5))
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfectly calibrated")
    plt.scatter([c for c, _, _ in points], [a for _, a, _ in points],
                s=[20 + n / 5 for _, _, n in points], label="Test fields (size = count)")
    plt.xlabel("Confidence score")
    plt.ylabel("Actual accuracy")
    plt.title(f"Reliability diagram (ECE {ece:.3f})")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(out / "reliability.png", dpi=150)
    plt.close()

    # ---- Save the model so the API can use it later ----
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    (models_dir / "confidence_model.json").write_text(json.dumps({
        "model": args.model, "features": FEATURES,
        "weights": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]),
        "threshold": threshold, "target_accuracy": args.target,
        "trained_on_slips": len(train_ids),
    }, indent=2))
    with (out / "confidence_fields.jsonl").open("w") as f:
        for r, score in zip(rows, p):
            f.write(json.dumps({**{k: r[k] for k in ("slip_id", "field", "row", "truth", "pred", "correct")},
                                "confidence": float(score), "split": "train" if r["slip_id"] in train_ids else "test"}) + "\n")
    print(f"\nCharts: {out}/coverage_accuracy.png, {out}/reliability.png")
    print("Model: models/confidence_model.json")


if __name__ == "__main__":
    main()
