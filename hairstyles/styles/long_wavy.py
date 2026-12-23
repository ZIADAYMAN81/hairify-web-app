"""long_wavy.py — Long hair with loose waves."""

from hairstyles.base_style import HairstyleBase
from hairstyles.strands import back_hair, long_hair


class LongWavy(HairstyleBase):
    name = "Long Wavy"
    description = "Flowing waves past the shoulders"
    gender = "female"
    length = "long"
    default_color = (104, 68, 43)
    thumb_bg = (28, 15, 35)
    seed = 5

    def draw(self, canvas, rng):
        for side in (-1, 1):
            back_hair(canvas, rng, side, bottom=2.8, outer=1.4, wave=0.06)
            long_hair(canvas, rng, side, locks=80, per_lock=38, wave=0.115, waves=3.1, frizz=0.022, lock_width=0.085,
                      inner=[(0, -1.10), (0.34, -1.07), (0.78, -0.68), (1.0, 0), (1.06, 0.8), (1.02, 1.6), (1.04, 2.4), (0.98, 3.1)],
                      outer=[(-0.10, -1.91), (0.55, -1.96), (1.14, -1.56), (1.52, -0.75), (1.70, 0.3), (1.80, 1.3), (1.80, 2.3), (1.55, 3.2)])
