"""mohawk.py — A raised strip of hair with clipped sides."""

import numpy as np

from hairstyles.base_style import HairstyleBase
from hairstyles.strands import short_hair, stubble


class Mohawk(HairstyleBase):
    name = "Mohawk"
    description = "Central raised ridge with shaved sides"
    gender = "unisex"
    length = "medium"
    default_color = (62, 45, 36)
    thumb_bg = (18, 10, 28)
    seed = 6

    def draw(self, canvas, rng):
        stubble(canvas, rng, 13000, density=lambda x, y: 0.30 + 0.45 * np.clip((-0.2 - y) / 0.8, 0, 1))
        n = 5200
        x, y = rng.normal(0, 0.135, n).clip(-0.30, 0.30), rng.uniform(-1.66, -1.0, n)
        short_hair(canvas, rng, x, y, dx=1.5 * x + rng.normal(0, 0.10, n), dy=np.full(n, -1.0),
                   length=(0.78 + 0.26 * (y + 1.0)) * rng.uniform(0.70, 1.08, n), bend=0.16, depth=0.5, gloss=0.8)
