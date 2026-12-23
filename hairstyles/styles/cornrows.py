"""cornrows.py — Braids along the scalp that hang down behind."""

import numpy as np

from hairstyles.base_style import HairstyleBase
from hairstyles.strands import braid, curve, hairline, stubble, undercoat


class Cornrows(HairstyleBase):
    name = "Cornrows"
    description = "Tight rows of braids with long ends"
    gender = "unisex"
    length = "long"
    default_color = (60, 44, 36)
    thumb_bg = (16, 10, 20)
    seed = 3

    def draw(self, canvas, rng):
        stubble(canvas, rng, 6000, length=0.04, tone=0.8)
        undercoat(canvas, 0.22, where=lambda x, y: (np.abs(x) > 0.62) | (y < -1.5))        # hair at the sides and on the crown
        # Long ends, hanging behind the face
        for side in (-1, 1):
            for i, x in enumerate((0.80, 0.94, 1.08, 1.22)):
                path = [(1.02 + 0.03 * i, -0.25), (x + 0.14, 0.7), (x + 0.10, 1.6), (x + 0.02, 2.95 - 0.17 * i + rng.uniform(-0.1, 0.1))]
                braid(canvas, rng, curve(path, 260) * (side, 1), 0.066, 14, depth=-1 - 0.2 * i, tone=0.85, hide_behind_face=True)
        # Rows from the hairline to the crown
        for x in np.linspace(-0.94, 0.94, 11):
            start = float(hairline(np.array(min(abs(x), 0.86)))) + 0.01
            path = curve([(x, start), (0.97 * x, (start - 1.62) / 2 - 0.06), (0.72 * x, -1.67 + 0.10 * x * x)], 120)
            light = 0.62 + 0.65 * np.clip(-0.34 * path[:, 0] - 0.40 * (path[:, 1] + 0.22) + 0.25, 0, 1)
            braid(canvas, rng, path, 0.074 * (1 - 0.25 * np.linspace(0, 1, 120)), 5.5, depth=1.0, tone=light)
