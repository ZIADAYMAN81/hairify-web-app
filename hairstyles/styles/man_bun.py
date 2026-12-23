"""man_bun.py — Hair pulled up tight into a knot."""

import numpy as np

from hairstyles.base_style import HairstyleBase
from hairstyles.strands import bun, combed_hair, hairline, undercoat


class ManBun(HairstyleBase):
    name = "Man Bun"
    description = "Swept-back hair tied in a top knot"
    gender = "male"
    length = "long"
    default_color = (76, 52, 38)
    thumb_bg = (24, 14, 26)
    seed = 6

    def draw(self, canvas, rng):
        undercoat(canvas, 0.24)
        # Everything is pulled up from the hairline to the crown
        n = 6000
        u = rng.uniform(-1, 1, n)
        x = 1.03 * u
        low = np.where(np.abs(u) < 0.80, hairline(x), hairline(0.80) + (np.abs(u) - 0.80) / 0.20 * 1.15)
        y = np.maximum(low - np.abs(rng.normal(0, 0.22, n)), -0.22 - 1.40 * np.sqrt(np.clip(1 - (x / 1.08) ** 2, 0, 1)))
        tip = np.stack([0.14 * u + rng.normal(0, 0.04, n), np.full(n, -1.70)], axis=1)
        middle = np.stack([0.86 * x, -1.45 + 0.25 * np.abs(u)], axis=1)
        combed_hair(canvas, rng, np.stack([x, y], axis=1), middle, tip, shine_at=0.52)
        bun(canvas, rng, 0.0, -2.02, 0.40, 0.35)
