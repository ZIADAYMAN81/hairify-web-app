"""bob_cut.py — Straight hair cut at the jaw."""

from hairstyles.base_style import HairstyleBase
from hairstyles.strands import back_hair, long_hair


class BobCut(HairstyleBase):
    name = "Bob Cut"
    description = "Classic chin-length bob"
    gender = "female"
    length = "medium"
    default_color = (54, 38, 31)
    thumb_bg = (30, 20, 40)
    seed = 9

    def draw(self, canvas, rng):
        for side in (-1, 1):
            back_hair(canvas, rng, side, bottom=1.45, outer=1.1)
            long_hair(canvas, rng, side, wave=0.018, waves=1.2, frizz=0.014, ends=(0.965, 1.0),
                      inner=[(0, -1.10), (0.34, -1.07), (0.76, -0.68), (0.98, 0), (1.03, 0.7), (0.94, 1.30), (0.82, 1.62)],
                      outer=[(-0.10, -1.88), (0.52, -1.93), (1.08, -1.54), (1.42, -0.75), (1.55, 0.2), (1.46, 1.05), (1.16, 1.66)])
