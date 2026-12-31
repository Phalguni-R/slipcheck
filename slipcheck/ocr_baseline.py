"""Baseline: the 2024 approach. Tesseract reads the whole page as plain text."""
import argparse
import json
import time
from pathlib import Path

import pytesseract
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/generated/manifest.jsonl")
    parser.add_argument("--out", default="data/results/tesseract")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.manifest) as f:
        entries = [json.loads(line) for line in f][: args.limit]

    for entry in entries:
        out_path = out_dir / f"{entry['slip_id']}.json"
        if out_path.exists():
            continue
        start = time.perf_counter()
        text = pytesseract.image_to_string(Image.open(entry["image"]))
        result = {"slip_id": entry["slip_id"], "model": "tesseract",
                  "difficulty": entry["difficulty"], "text": text,
                  "latency_s": round(time.perf_counter() - start, 2)}
        out_path.write_text(json.dumps(result, indent=2))
        print(f"{entry['slip_id']} ({entry['difficulty']}): {result['latency_s']}s")


if __name__ == "__main__":
    main()
