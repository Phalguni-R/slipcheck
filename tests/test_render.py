import random
from pathlib import Path

import numpy as np
import pytest

from slipcheck.generate import make_slip
from slipcheck.photo import PAD, perspective_coeffs, photo_effects
from slipcheck.render import H, W, draw_slip

FONTS = sorted((Path(__file__).parent.parent / "assets" / "fonts").glob("*.ttf"))


def apply(coeffs, x, y):
    a, b, c, d, e, f, g, h = coeffs
    den = g * x + h * y + 1
    return ((a * x + b * y + c) / den, (d * x + e * y + f) / den)


def test_perspective_maps_corners():
    src = [(0, 0), (100, 0), (100, 200), (0, 200)]
    dst = [(5, 3), (96, 8), (90, 195), (2, 190)]
    coeffs = perspective_coeffs(src, dst)
    for (u, v), (x, y) in zip(src, dst):
        assert apply(coeffs, x, y) == pytest.approx((u, v), abs=1e-6)


@pytest.mark.skipif(not FONTS, reason="no fonts in assets/fonts")
def test_render_is_deterministic_and_right_size():
    slip = make_slip(random.Random(0), 0)["slip"]

    def render():
        rng = random.Random("seed")
        return np.asarray(photo_effects(draw_slip(slip, str(FONTS[0]), rng), rng, "hard"))

    a, b = render(), render()
    pad = int(PAD * W)
    assert a.shape == (H + 2 * pad, W + 2 * pad, 3)
    assert np.array_equal(a, b)
