"""Render ground-truth records as photographed handwritten delivery slips."""
import argparse
import json
import random
from collections import Counter
from datetime import date
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from slipcheck.photo import LEVELS, photo_effects

W, H = 1240, 1754                                   # A4 page at 150 dpi
INKS = [(20, 30, 90), (15, 15, 20), (30, 40, 120)]  # dark blue, black, ballpoint blue
DIFFICULTIES = ["clean", "medium", "hard", "extreme"]
COLS = {"description": 80, "quantity": 590, "unit": 690, "unit_price": 820, "line_total": 1000}
MAX_W = {"description": 480, "quantity": 80, "unit": 110, "unit_price": 160, "line_total": 170}
HEADERS = {"description": "Item", "quantity": "Qty", "unit": "Unit",
           "unit_price": "Price", "line_total": "Total"}
ROW_TOP, ROW_H, N_ROWS = 470, 90, 8
LINE = (150, 150, 150)


@lru_cache(maxsize=None)
def load_font(path: str, size: int):
    """Loading a font is slow; remember each (font, size) after the first load."""
    return ImageFont.truetype(path, size)


def printed(draw, xy, text, size=30):
    """Printed form text (same on every slip)."""
    draw.text(xy, text, font=ImageFont.load_default(size=size), fill=(60, 60, 60))


def handwrite(canvas, baseline_xy, text, font_path, rng, ink, size=50, max_w=None, messiness=0.8):
    """Draw text one character at a time, each slightly different, like real handwriting.

    messiness: 0 = neat (plain font), ~1 = sloppy. The word's baseline lands at baseline_xy.
    """
    m = messiness
    size = int(size * rng.uniform(0.9, 1.1))
    while max_w and load_font(font_path, size).getlength(text) * (1 + 0.1 * m) > max_w and size > 20:
        size -= 2
    font = load_font(font_path, size)

    pad = int(size * 0.4)                 # room for letters drifting up/down
    gh, gbase = int(size * 2), int(size * 1.4)   # one-letter sticker height and its baseline
    w = int(font.getlength(text) * (1.2 + 0.1 * m)) + 60
    layer = Image.new("RGBA", (w, gh + 2 * pad), (0, 0, 0, 0))

    slant = rng.uniform(-4, 4) * m        # this word's overall lean
    x, drift = 20.0, 0.0
    for ch in text:
        if ch == " ":
            x += font.getlength(" ") * rng.uniform(0.8, 1.5)
            continue
        cfont = load_font(font_path, max(12, int(size * rng.uniform(1 - 0.12 * m, 1 + 0.12 * m))))
        alpha = int(255 * rng.uniform(1 - 0.35 * m, 1.0))          # uneven pen pressure
        glyph = Image.new("RGBA", (int(cfont.getlength(ch)) + 40, gh), (0, 0, 0, 0))
        ImageDraw.Draw(glyph).text(
            (20, gbase), ch, font=cfont, fill=ink + (alpha,), anchor="ls",
            stroke_width=1 if rng.random() < 0.3 * m else 0, stroke_fill=ink + (alpha,))
        glyph = glyph.rotate(slant + rng.uniform(-6, 6) * m,
                             resample=Image.Resampling.BICUBIC, center=(20, gbase))
        drift += rng.uniform(-1.5, 1.5) * m                         # baseline wanders
        dy = max(-pad, min(pad, int(drift + rng.uniform(-2, 2) * m)))
        layer.alpha_composite(glyph, (max(int(x) - 20, 0), pad + dy))
        x += cfont.getlength(ch) * rng.uniform(0.95, 1.08)          # uneven letter spacing

    word_base = pad + gbase
    rotated = layer.rotate(rng.uniform(-2.0, 2.0), resample=Image.Resampling.BICUBIC, expand=True)
    dx, dyr = (rotated.width - layer.width) // 2, (rotated.height - layer.height) // 2
    X = int(baseline_xy[0] + rng.uniform(-4, 4)) - 20 - dx
    Y = int(baseline_xy[1] + rng.uniform(-3, 3)) - word_base - dyr
    canvas.alpha_composite(rotated, (max(X, 0), max(Y, 0)))


def draw_slip(slip: dict, font_path: str, rng: random.Random, messiness: float = 0.8) -> Image.Image:
    paper = tuple(rng.randint(236, 250) for _ in range(3))  # slightly off-white
    canvas = Image.new("RGBA", (W, H), paper + (255,))
    d = ImageDraw.Draw(canvas)
    ink = rng.choice(INKS)

    def hw(baseline_xy, text, **kw):
        handwrite(canvas, baseline_xy, text, font_path, rng, ink, messiness=messiness, **kw)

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

    for key, x in COLS.items():
        printed(d, (x, ROW_TOP - 50), HEADERS[key])
    for r in range(N_ROWS + 1):
        y = ROW_TOP + r * ROW_H
        d.line([(70, y), (1180, y)], fill=LINE, width=2)
    for r, item in enumerate(slip["items"]):
        baseline = ROW_TOP + (r + 1) * ROW_H - 10
        for key, x in COLS.items():
            hw((x, baseline), str(item[key] or ""), max_w=MAX_W[key])

    ty = ROW_TOP + N_ROWS * ROW_H + 40
    printed(d, (760, ty + 10), "Grand Total")
    d.line([(950, ty + 50), (1180, ty + 50)], fill=LINE, width=2)
    hw((960, ty + 44), slip["grand_total"], max_w=210)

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
            rng = random.Random(f"{args.seed}-{rec['slip_id']}")
            font = rng.choice(fonts)
            difficulty = rng.choice(DIFFICULTIES)
            messiness = round(rng.uniform(0.4, 1.2), 2)          # how sloppy this "writer" is
            img = photo_effects(draw_slip(rec["slip"], font, rng, messiness), rng, difficulty)
            path = out_dir / f"{rec['slip_id']}.jpg"
            img.save(path, quality=LEVELS[difficulty]["jpeg_quality"])
            manifest.append({"slip_id": rec["slip_id"], "image": str(path), "font": Path(font).stem,
                             "difficulty": difficulty, "messiness": messiness})

    with (out_dir.parent / "manifest.jsonl").open("w") as f:
        for m in manifest:
            f.write(json.dumps(m) + "\n")

    print(f"Rendered {len(manifest)} images to {out_dir}")
    print("Difficulty:", dict(Counter(m["difficulty"] for m in manifest)))
    print("Fonts:", dict(Counter(m["font"] for m in manifest)))


if __name__ == "__main__":
    main()
