"""undercut.py — Clipped sides under longer hair brushed up and over."""

import numpy as np

from hairstyles.base_style import HairstyleBase
from hairstyles.strands import combed_hair, hairline, stubble, undercoat


class Undercut(HairstyleBase):
    name = "Undercut"
    description = "Faded sides with long hair brushed back on top"
    gender = "male"
    length = "short"
    default_color = (66, 47, 37)
    thumb_bg = (20, 14, 28)
    seed = 6

    def draw(self, canvas, rng):
        stubble(canvas, rng, 13000, density=lambda x, y: np.where(
            (np.abs(x) > 0.74) | (y > -0.75), 0.25 + 0.75 * np.clip((-0.1 - y) / 0.8, 0, 1), 1))
        undercoat(canvas, 0.18, where=lambda x, y: (np.abs(x) < 0.82) & (y < -0.85))
        # The top is brushed up from the forehead and over to one side; rows further back stand behind
        n = 7600
        u, back = rng.uniform(-1, 1, n), rng.uniform(0, 1, n) ** 1.4
        x = 0.82 * u
        y = hairline(x) - 0.60 * back * (1 - 0.35 * np.abs(u))
        tip = np.stack([0.90 * x + 0.17 + rng.normal(0, 0.06, n),
                        -1.93 + 0.40 * (0.90 * x + 0.05) ** 2 - 0.05 * back + rng.normal(0, 0.05, n)], axis=1)
        middle = np.stack([x + 0.10 * u - 0.06, (y + tip[:, 1]) / 2 - 0.26], axis=1)
        combed_hair(canvas, rng, np.stack([x, y], axis=1), middle, tip, shine_at=0.42, depth=1.0 - 0.7 * back)
