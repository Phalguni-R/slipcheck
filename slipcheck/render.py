"""Render ground-truth records as photographed handwritten delivery slips."""
import argparse
import json
import random
from collections import Counter
from datetime import date
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from slipcheck.photo import LEVELS, photo_effects

W, H = 1240, 1754                                   # A4 page at 150 dpi
INKS = [(20, 30, 90), (15, 15, 20), (30, 40, 120)]  # dark blue, black, ballpoint blue
DIFFICULTIES = ["clean", "medium", "hard"]
COLS = {"description": 80, "quantity": 590, "unit": 690, "unit_price": 820, "line_total": 1000}
MAX_W = {"description": 480, "quantity": 80, "unit": 110, "unit_price": 160, "line_total": 170}
HEADERS = {"description": "Item", "quantity": "Qty", "unit": "Unit",
           "unit_price": "Price", "line_total": "Total"}
ROW_TOP, ROW_H, N_ROWS = 470, 90, 8
LINE = (150, 150, 150)


def printed(draw, xy, text, size=30):
    """Printed form text (same on every slip)."""
    draw.text(xy, text, font=ImageFont.load_default(size=size), fill=(60, 60, 60))


def handwrite(canvas, baseline_xy, text, font_path, rng, ink, size=50, max_w=None):
    """Handwritten text whose baseline sits at baseline_xy, with random size, tilt and offset."""
    size = int(size * rng.uniform(0.9, 1.1))
    font = ImageFont.truetype(font_path, size)
    while max_w and font.getlength(text) > max_w and size > 20:
        size -= 2
        font = ImageFont.truetype(font_path, size)

    w, h = int(font.getlength(text)) + 20, int(size * 2)
    base = int(size * 1.4)                      # baseline position inside the sticker
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(layer).text((10, base), text, font=font, fill=ink + (255,), anchor="ls")

    rotated = layer.rotate(rng.uniform(-2.0, 2.0), resample=Image.Resampling.BICUBIC, expand=True)
    dx, dy = (rotated.width - w) // 2, (rotated.height - h) // 2  # rotating grows the sticker

    x = int(baseline_xy[0] + rng.uniform(-4, 4)) - 10 - dx
    y = int(baseline_xy[1] + rng.uniform(-3, 3)) - base - dy
    canvas.alpha_composite(rotated, (max(x, 0), max(y, 0)))


def draw_slip(slip: dict, font_path: str, rng: random.Random) -> Image.Image:
    paper = tuple(rng.randint(236, 250) for _ in range(3))  # slightly off-white
    canvas = Image.new("RGBA", (W, H), paper + (255,))
    d = ImageDraw.Draw(canvas)
    ink = rng.choice(INKS)

    def hw(baseline_xy, text, **kw):
        handwrite(canvas, baseline_xy, text, font_path, rng, ink, **kw)

    # Header fields: label, line, value sitting just above the line
    printed(d, (80, 60), "DELIVERY SLIP", size=56)
    header_values = [
        (170, "Slip #", slip["slip_number"]),
        (250, "Supplier", slip["supplier"]),
        (330, "Date", date.fromisoformat(slip["delivery_date"]).strftime("%m/%d/%Y")),
    ]
    for y, label, value in header_values:
        printed(d, (80, y), label)
        d.line([(260, y + 40), (1160, y + 40)], fill=LINE, width=2)
        hw((280, y + 34), value, max_w=860)

    # Item table: each value sits just above the line below its row
    for key, x in COLS.items():
        printed(d, (x, ROW_TOP - 50), HEADERS[key])
    for r in range(N_ROWS + 1):
        y = ROW_TOP + r * ROW_H
        d.line([(70, y), (1180, y)], fill=LINE, width=2)
    for r, item in enumerate(slip["items"]):
        baseline = ROW_TOP + (r + 1) * ROW_H - 10
        for key, x in COLS.items():
            hw((x, baseline), str(item[key] or ""), max_w=MAX_W[key])

    # Grand total
    ty = ROW_TOP + N_ROWS * ROW_H + 40
    printed(d, (760, ty + 10), "Grand Total")
    d.line([(950, ty + 50), (1180, ty + 50)], fill=LINE, width=2)
    hw((960, ty + 44), slip["grand_total"], max_w=210)

    # Signature
    ry = ty + 140
    printed(d, (80, ry + 10), "Received by")
    d.line([(300, ry + 50), (900, ry + 50)], fill=LINE, width=2)
    if slip["received_by"]:
        hw((320, ry + 44), slip["received_by"], max_w=560)

    return canvas.convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--truth", default="data/generated/ground_truth.jsonl")
    parser.add_argument("--fonts", default="assets/fonts")
    parser.add_argument("--out", default="data/generated/images")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fonts = sorted(str(p) for p in Path(args.fonts).glob("*.ttf"))
    if not fonts:
        raise SystemExit(f"No .ttf fonts found in {args.fonts}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    with open(args.truth) as f:
        for line in f:
            rec = json.loads(line)
            rng = random.Random(f"{args.seed}-{rec['slip_id']}")  # own seed per slip
            font = rng.choice(fonts)
            difficulty = rng.choice(DIFFICULTIES)
            img = photo_effects(draw_slip(rec["slip"], font, rng), rng, difficulty)
            path = out_dir / f"{rec['slip_id']}.jpg"
            img.save(path, quality=LEVELS[difficulty]["jpeg_quality"])
            manifest.append({"slip_id": rec["slip_id"], "image": str(path),
                             "font": Path(font).stem, "difficulty": difficulty})

    manifest_path = out_dir.parent / "manifest.jsonl"
    with manifest_path.open("w") as f:
        for m in manifest:
            f.write(json.dumps(m) + "\n")

    print(f"Rendered {len(manifest)} images to {out_dir}")
    print("Difficulty:", dict(Counter(m["difficulty"] for m in manifest)))
    print("Fonts:", dict(Counter(m["font"] for m in manifest)))


if __name__ == "__main__":
    main()
