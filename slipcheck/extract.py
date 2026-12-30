"""Extract structured data from slip images with a vision-language model."""
import argparse
import json
import time
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

from slipcheck.schema import DeliverySlip

PROMPT = """You are transcribing a photo of a handwritten delivery slip.
Copy every value exactly as it is written, character for character.
- Do not fix spelling, do not correct prices or totals, and do not calculate anything.
- If a value looks wrong or unusual, still copy it exactly as written.
- If a field is empty, return null.
- Write numbers without currency symbols. Write the date exactly as it appears."""


# What the model returns: every value is a raw string, exactly as written.
class ExtractedItem(BaseModel):
    description: str | None
    quantity: str | None
    unit: str | None
    unit_price: str | None
    line_total: str | None


class ExtractedSlip(BaseModel):
    slip_number: str | None
    supplier: str | None
    delivery_date: str | None
    items: list[ExtractedItem]
    grand_total: str | None
    received_by: str | None


# Interpreting raw strings as typed values (our code, not the model)
DATE_FORMATS = ["%m/%d/%Y", "%m/%d/%y", "%Y-%m-%d"]


def parse_money(text: str) -> Decimal:
    cleaned = text.replace("$", "").replace(",", "").strip()
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        raise ValueError(f"not a number: {text!r}")


def parse_date(text: str) -> date:
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text.strip(), fmt).date()
        except ValueError:
            continue
    raise ValueError(f"unrecognised date: {text!r}")


def to_delivery_slip(raw: dict) -> DeliverySlip:
    """Turn raw transcribed strings into a typed DeliverySlip. Raises ValueError if it can't."""
    def need(value, name):
        if value is None:
            raise ValueError(f"missing {name}")
        return value

    items = [{
        "description": need(it["description"], "description"),
        "quantity": parse_money(need(it["quantity"], "quantity")),
        "unit": it["unit"],
        "unit_price": parse_money(need(it["unit_price"], "unit_price")),
        "line_total": parse_money(need(it["line_total"], "line_total")),
    } for it in raw["items"]]

    return DeliverySlip.model_validate({
        "slip_number": need(raw["slip_number"], "slip_number"),
        "supplier": need(raw["supplier"], "supplier"),
        "delivery_date": parse_date(need(raw["delivery_date"], "delivery_date")),
        "items": items,
        "grand_total": parse_money(need(raw["grand_total"], "grand_total")),
        "received_by": raw["received_by"],
    })


# Calling Gemini
def extract_gemini(client, image_path: str, model: str) -> dict:
    from google.genai import types

    start = time.perf_counter()
    resp = client.models.generate_content(
        model=model,
        contents=[
            types.Part.from_bytes(data=Path(image_path).read_bytes(), mime_type="image/jpeg"),
            PROMPT,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ExtractedSlip,   # forces JSON in exactly this shape
            temperature=0,
        ),
    )
    latency = time.perf_counter() - start

    raw = resp.parsed.model_dump() if resp.parsed else json.loads(resp.text)
    usage = resp.usage_metadata
    return {
        "raw": raw,
        "latency_s": round(latency, 2),
        "input_tokens": getattr(usage, "prompt_token_count", None),
        "output_tokens": getattr(usage, "candidates_token_count", None),
        "thinking_tokens": getattr(usage, "thoughts_token_count", None),
    }


def with_retries(fn, attempts: int = 5):
    """Retry on errors (e.g. rate limits), waiting longer each time: 5s, 10s, 20s, 40s."""
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:
            if i == attempts - 1:
                raise
            wait = 5 * 2 ** i
            print(f"  {e.__class__.__name__}: {str(e)[:100]} -> retrying in {wait}s")
            time.sleep(wait)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--manifest", default="data/generated/manifest.jsonl")
    parser.add_argument("--out", default="data/results")
    parser.add_argument("--limit", type=int, default=None, help="only process the first N slips")
    parser.add_argument("--delay", type=float, default=6.0, help="seconds between calls")
    args = parser.parse_args()

    load_dotenv()
    from google import genai
    client = genai.Client()  # reads GEMINI_API_KEY from the environment

    out_dir = Path(args.out) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.manifest) as f:
        entries = [json.loads(line) for line in f][: args.limit]

    done = skipped = 0
    for entry in entries:
        out_path = out_dir / f"{entry['slip_id']}.json"
        if out_path.exists():          # cached: don't spend quota twice
            skipped += 1
            continue

        result = with_retries(lambda: extract_gemini(client, entry["image"], args.model))
        try:
            to_delivery_slip(result["raw"])
            result["parsed_ok"], result["parse_error"] = True, None
        except ValueError as e:
            result["parsed_ok"], result["parse_error"] = False, str(e)

        result.update({"slip_id": entry["slip_id"], "model": args.model,
                       "difficulty": entry["difficulty"]})
        out_path.write_text(json.dumps(result, indent=2))
        done += 1
        print(f"{entry['slip_id']} ({entry['difficulty']}): "
              f"{result['latency_s']}s, parsed_ok={result['parsed_ok']}")
        time.sleep(args.delay)

    print(f"Done: {done} new, {skipped} cached, results in {out_dir}")


if __name__ == "__main__":
    main()
