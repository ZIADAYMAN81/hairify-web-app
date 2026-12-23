"""long_straight.py — Long straight hair with a centre parting."""

from hairstyles.base_style import HairstyleBase
from hairstyles.strands import back_hair, long_hair


class LongStraight(HairstyleBase):
    name = "Long Straight"
    description = "Sleek hair past the shoulders"
    gender = "female"
    length = "long"
    default_color = (62, 42, 31)
    thumb_bg = (22, 14, 32)
    seed = 3

    def draw(self, canvas, rng):
        for side in (-1, 1):
            back_hair(canvas, rng, side, bottom=3.0)
            long_hair(canvas, rng, side, wave=0.022, waves=1.4, frizz=0.018,
                      inner=[(0, -1.10), (0.34, -1.07), (0.76, -0.68), (0.98, 0), (1.02, 0.8), (0.97, 1.6), (0.96, 2.4), (0.92, 3.2)],
                      outer=[(-0.10, -1.86), (0.50, -1.90), (1.04, -1.52), (1.36, -0.75), (1.47, 0.3), (1.52, 1.3), (1.50, 2.3), (1.30, 3.3)])
