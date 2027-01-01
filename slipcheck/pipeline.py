"""The full decision for one slip: extract twice, validate, score confidence, decide."""
import copy
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from slipcheck.confidence import FIELDS, value_at
from slipcheck.evaluate import HEADER_FIELDS, ITEM_FIELDS, norm
from slipcheck.validate import flagged_fields, validate

# An extractor takes (image_path, second_opinion) and returns the raw extraction dict (or None)
Extractor = Callable[[str, bool], dict | None]


def load_confidence_model(path: str = "models/confidence_model.json") -> dict:
    return json.loads(Path(path).read_text())


def score(features: dict, model: dict) -> float:
    """Logistic regression by hand: weighted sum of signals, squashed to 0-1."""
    z = model["intercept"] + sum(w * features[name] for name, w in zip(model["features"], model["weights"]))
    return 1 / (1 + math.exp(-z))


def model_fields(raw: dict) -> list[tuple]:
    """Every (field, row) the model returned."""
    keys = [(f, None) for f in HEADER_FIELDS]
    for i, _ in enumerate(raw.get("items") or []):
        keys += [(f, i) for f in ITEM_FIELDS]
    return keys


def process_slip(image_path: str, extractor: Extractor, confidence_model: dict) -> dict:
    main = extractor(image_path, False)
    second = extractor(image_path, True)
    if not main:
        return {"status": "needs_review", "slip": None, "fields": [],
                "flags": [{"rule": "no_output", "fields": [], "message": "model returned nothing"}]}

    flags = validate(main)
    flagged = flagged_fields(flags)
    reasons = {}
    for flag in flags:
        for key in flag.fields:
            reasons.setdefault(tuple(key), []).append(flag.message)

    keys = model_fields(main)
    disagree = {k: norm(k[0], value_at(main, *k)) != norm(k[0], value_at(second, *k)) for k in keys}
    slip_disagree_rate = sum(disagree.values()) / len(keys)

    fields = []
    for k in keys:
        feats = {"flagged": float(k in flagged), "disagree": float(disagree[k]),
                 "slip_flags": min(len(flags), 10) / 10, "slip_disagree_rate": slip_disagree_rate}
        for f in FIELDS:
            feats[f"is_{f}"] = float(k[0] == f)

        approved = not feats["flagged"] and not disagree[k]          # the shipped policy
        why = list(reasons.get(k, []))
        if disagree[k]:
            why.append(f"second reading disagreed: {value_at(second, *k)!r}")
        fields.append({"field": k[0], "row": k[1], "value": value_at(main, *k),
                       "confidence": round(score(feats, confidence_model), 4),
                       "status": "approved" if approved else "review", "reasons": why})

    status = "auto_approved" if all(f["status"] == "approved" for f in fields) else "needs_review"
    return {"status": status, "slip": main, "fields": fields, "flags": [asdict(f) for f in flags]}


# ---------- Extractors ----------
def gemini_extractor(model: str = "gemini-3.5-flash-lite") -> Extractor:
    """Real extractor: main read at temperature 0, second opinion at 1.0 on a perturbed image."""
    from dotenv import load_dotenv
    from google import genai

    from slipcheck.extract import extract_gemini, with_retries

    load_dotenv()
    client = genai.Client()

    def run(image_path: str, second_opinion: bool):
        result = with_retries(lambda: extract_gemini(
            client, image_path, model,
            temperature=1.0 if second_opinion else 0.0, perturb=second_opinion))
        return result["raw"]
    return run


DEMO_SLIP = {
    "slip_number": "A-1042", "supplier": "Green Valley Produce", "delivery_date": "12/01/2026",
    "items": [
        {"description": "Roma Tomatoes", "quantity": "2", "unit": "case", "unit_price": "18.50", "line_total": "37.00"},
        {"description": "Whole Milk", "quantity": "1", "unit": "gal", "unit_price": "4.10", "line_total": "41.00"},
    ],
    "grand_total": "78.00", "received_by": "J. Patel",
}


def demo_extractor() -> Extractor:
    """Fake extractor for trying the API without spending quota: always returns DEMO_SLIP.
    The milk row has a math error, and the second opinion reads the date differently."""
    def run(image_path: str, second_opinion: bool):
        raw = copy.deepcopy(DEMO_SLIP)
        if second_opinion:
            raw["delivery_date"] = "12/07/2026"
        return raw
    return run
