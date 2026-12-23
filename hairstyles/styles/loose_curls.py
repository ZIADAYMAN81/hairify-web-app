"""loose_curls.py — Big, springy curls down to the shoulders."""

from hairstyles.base_style import HairstyleBase
from hairstyles.strands import back_hair, curls


class LooseCurls(HairstyleBase):
    name = "Loose Curls"
    description = "Springy curls with plenty of volume"
    gender = "unisex"
    length = "medium"
    default_color = (74, 46, 31)
    thumb_bg = (30, 16, 24)
    seed = 8

    def draw(self, canvas, rng):
        for side in (-1, 1):
            back_hair(canvas, rng, side, bottom=1.8, outer=1.4, wave=0.1)
            curls(canvas, rng, side,
                  inner=[(0, -1.12), (0.40, -1.08), (0.86, -0.70), (1.06, -0.1), (1.10, 0.6), (1.08, 1.4), (1.02, 2.25)],
                  outer=[(-0.12, -2.05), (0.60, -2.11), (1.30, -1.72), (1.80, -0.95), (1.98, 0.0), (1.88, 0.95), (1.45, 1.75)])
