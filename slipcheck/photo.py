"""Make a clean slip image look like a phone photo of paper."""
import random

import numpy as np
from PIL import Image, ImageFilter, ImageOps

SURFACE = (70, 62, 55)  # desk colour visible around the paper
PAD = 0.10              # desk border on each side, as a fraction of page width

LEVELS = {
    "clean":   {"rotate": 0.5,  "warp": 0.00, "blur": (0.0, 0.3), "scale": 1.00, "contrast": 1.00,
                "shadow": 0.05, "glare": 0.00, "noise": 2,  "jpeg_quality": 92},
    "medium":  {"rotate": 3.0,  "warp": 0.03, "blur": (0.5, 1.0), "scale": 0.75, "contrast": 0.85,
                "shadow": 0.30, "glare": 0.15, "noise": 6,  "jpeg_quality": 70},
    "hard":    {"rotate": 7.0,  "warp": 0.06, "blur": (1.0, 1.8), "scale": 0.50, "contrast": 0.65,
                "shadow": 0.55, "glare": 0.35, "noise": 12, "jpeg_quality": 40},
    "extreme": {"rotate": 10.0, "warp": 0.08, "blur": (1.2, 1.9), "scale": 0.45, "contrast": 0.60,
                "shadow": 0.60, "glare": 0.25, "noise": 14, "jpeg_quality": 35},
}

def perspective_coeffs(src, dst):
    """Coefficients for PIL's PERSPECTIVE transform that move the src corners to dst.

    PIL maps each OUTPUT pixel back to an INPUT pixel, so we solve output(dst) -> input(src).
    """
    rows, rhs = [], []
    for (x, y), (u, v) in zip(dst, src):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); rhs.append(u)
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y]); rhs.append(v)
    return np.linalg.solve(np.array(rows, float), np.array(rhs, float)).tolist()


def photo_effects(img: Image.Image, rng: random.Random, level: str) -> Image.Image:
    p = LEVELS[level]
    np_rng = np.random.default_rng(rng.randrange(2**32))

    # 0. Lay the paper on a desk so tilting never cuts it off
    img = ImageOps.expand(img, border=int(PAD * img.width), fill=SURFACE)
    w, h = img.size

    # 1. Camera not square to the page: pull each corner inward by a random amount
    if p["warp"]:
        m = p["warp"]
        src = [(0, 0), (w, 0), (w, h), (0, h)]
        dst = [(rng.uniform(0, m) * w, rng.uniform(0, m) * h),
               (w - rng.uniform(0, m) * w, rng.uniform(0, m) * h),
               (w - rng.uniform(0, m) * w, h - rng.uniform(0, m) * h),
               (rng.uniform(0, m) * w, h - rng.uniform(0, m) * h)]
        img = img.transform((w, h), Image.Transform.PERSPECTIVE, perspective_coeffs(src, dst),
                            Image.Resampling.BICUBIC, fillcolor=SURFACE)

    # 2. Phone held at a slight angle
    img = img.rotate(rng.uniform(-p["rotate"], p["rotate"]),
                     resample=Image.Resampling.BICUBIC, fillcolor=SURFACE)

    # 3. Out of focus / hand shake
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(*p["blur"])))

    # 4. Low resolution (photo taken from far away, then zoomed in)
    if p["scale"] < 1:
        small = img.resize((int(w * p["scale"]), int(h * p["scale"])), Image.Resampling.BILINEAR)
        img = small.resize((w, h), Image.Resampling.BILINEAR)

    arr = np.asarray(img).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]

    # 5. Faded ink / washed-out photo: squeeze all colours toward grey
    mean = arr.mean()
    arr = mean + (arr - mean) * p["contrast"]

    # 6. Uneven lighting: a shadow fading in from a random direction
    angle = rng.uniform(0, 2 * np.pi)
    ramp = (xx / w) * np.cos(angle) + (yy / h) * np.sin(angle)
    ramp = (ramp - ramp.min()) / (ramp.max() - ramp.min())
    arr *= (1 - p["shadow"] * ramp)[..., None]

    # 7. Glare: a bright blob where light reflects off the paper
    if p["glare"]:
        cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
        sigma = 0.2 * min(w, h)
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        arr += p["glare"] * 255 * blob[..., None]

    # 8. Camera sensor noise
    arr += np_rng.normal(0, p["noise"], arr.shape)

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
