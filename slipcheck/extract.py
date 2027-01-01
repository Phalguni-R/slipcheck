"""Extract structured data from slip images with a vision-language model."""
import argparse
import io
import json
import time
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image
from pydantic import BaseModel

from slipcheck.schema import DeliverySlip

DEFAULT_MODELS = {"gemini": "gemini-3.5-flash-lite", "ollama": "qwen2.5vl:7b"}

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


def perturbed_bytes(image_path: str, scale: float = 0.85) -> bytes:
    """Slightly different copy of the photo (smaller, re-compressed) for a second opinion."""
    img = Image.open(image_path)
    img = img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


# Backend 1: Gemini (cloud API)
def extract_gemini(client, image_path: str, model: str,
                   temperature: float = 0.0, perturb: bool = False) -> dict:
    from google.genai import types

    image = perturbed_bytes(image_path) if perturb else Path(image_path).read_bytes()
    start = time.perf_counter()
    resp = client.models.generate_content(
        model=model,
        contents=[types.Part.from_bytes(data=image, mime_type="image/jpeg"), PROMPT],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ExtractedSlip,
            temperature=temperature,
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


# Backend 2: Qwen-VL via Ollama (runs locally on your Mac)
def extract_ollama(image_path: str, model: str, max_side: int = 1280) -> dict:
    import ollama

    img = Image.open(image_path)
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)

    start = time.perf_counter()
    resp = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": PROMPT, "images": [buf.getvalue()]}],
        format=ExtractedSlip.model_json_schema(),
        options={"temperature": 0},
    )
    latency = time.perf_counter() - start
    raw = ExtractedSlip.model_validate_json(resp.message.content).model_dump()
    return {
        "raw": raw,
        "latency_s": round(latency, 2),
        "input_tokens": resp.prompt_eval_count,
        "output_tokens": resp.eval_count,
        "thinking_tokens": None,
    }


def with_retries(fn, attempts: int = 5):
    """Retry temporary errors (rate limits, server errors). Fail fast on permanent ones."""
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:
            code = getattr(e, "code", None)
            temporary = code == 429 or (isinstance(code, int) and code >= 500)
            if not temporary or i == attempts - 1:
                raise
            wait = 5 * 2 ** i
            print(f"  {e.__class__.__name__} {code}: retrying in {wait}s")
            time.sleep(wait)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["gemini", "ollama"], default="gemini")
    parser.add_argument("--model", default=None, help="defaults depend on backend")
    parser.add_argument("--manifest", default="data/generated/manifest.jsonl")
    parser.add_argument("--out", default="data/results")
    parser.add_argument("--limit", type=int, default=None, help="only process the first N slips")
    parser.add_argument("--delay", type=float, default=None, help="seconds between calls")
    parser.add_argument("--temperature", type=float, default=0.0, help="Gemini only")
    parser.add_argument("--perturb", action="store_true", help="Gemini only: send a slightly altered image")
    args = parser.parse_args()

    model = args.model or DEFAULT_MODELS[args.backend]
    delay = args.delay if args.delay is not None else (6.0 if args.backend == "gemini" else 0.0)

    if args.backend == "gemini":
        load_dotenv()
        from google import genai
        client = genai.Client()
        call = lambda path: extract_gemini(client, path, model, args.temperature, args.perturb)
    else:
        call = lambda path: extract_ollama(path, model)

    out_dir = Path(args.out) / model.replace(":", "-")
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.manifest) as f:
        entries = [json.loads(line) for line in f][: args.limit]

    done = skipped = 0
    for entry in entries:
        out_path = out_dir / f"{entry['slip_id']}.json"
        if out_path.exists():
            skipped += 1
            continue

        try:
            result = with_retries(lambda: call(entry["image"]))
            result["extraction_error"] = None
        except ValueError as e:
            result = {"raw": None, "latency_s": None, "input_tokens": None,
                      "output_tokens": None, "thinking_tokens": None,
                      "extraction_error": str(e)[:300]}

        if result["raw"] is None:
            result["parsed_ok"], result["parse_error"] = False, "no output"
        else:
            try:
                to_delivery_slip(result["raw"])
                result["parsed_ok"], result["parse_error"] = True, None
            except ValueError as e:
                result["parsed_ok"], result["parse_error"] = False, str(e)

        result.update({"slip_id": entry["slip_id"], "model": model,
                       "difficulty": entry["difficulty"],
                       "temperature": args.temperature, "perturbed": args.perturb})
        out_path.write_text(json.dumps(result, indent=2))
        done += 1
        print(f"{entry['slip_id']} ({entry['difficulty']}): "
              f"{result['latency_s']}s, parsed_ok={result['parsed_ok']}")
        time.sleep(delay)

    print(f"Done: {done} new, {skipped} cached, results in {out_dir}")


if __name__ == "__main__":
    main()
