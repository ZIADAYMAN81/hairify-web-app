"""pixie_cut.py — Short hair swept across the forehead."""

import numpy as np

from hairstyles.base_style import HairstyleBase
from hairstyles.strands import scalp, short_hair, undercoat


class PixieCut(HairstyleBase):
    name = "Pixie Cut"
    description = "Short, side-swept layers"
    gender = "female"
    length = "short"
    default_color = (134, 93, 60)
    thumb_bg = (25, 18, 38)
    seed = 2

    def draw(self, canvas, rng):
        undercoat(canvas, 0.30)
        x, y = scalp(rng, 9000, sides=0.30)
        right = x > -0.42 + rng.normal(0, 0.05, x.size)          # an uneven parting on one side
        side = np.abs(x) > 0.86
        short_hair(canvas, rng, x, y,
                   dx=np.where(right, 1.0, -0.9) * (1 - 0.55 * side),
                   dy=np.where(side, 1.5, 0.30 + 0.75 * np.clip((y + 1.7) / 0.7, 0, 1)),
                   length=np.where(side, 0.42, np.where(right, 0.85, 0.55)) * rng.uniform(0.65, 1.2, x.size),
                   lift=0.16, curl=np.where(right, 0.55, -0.5), bend=0.22, gloss=0.75)
