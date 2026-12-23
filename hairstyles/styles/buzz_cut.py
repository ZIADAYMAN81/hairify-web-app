"""buzz_cut.py — Hair clipped close to the scalp."""

from hairstyles.base_style import HairstyleBase
from hairstyles.strands import stubble


class BuzzCut(HairstyleBase):
    name = "Buzz Cut"
    description = "Even, close-clipped hair"
    gender = "unisex"
    length = "short"
    default_color = (58, 43, 36)
    thumb_bg = (24, 18, 30)
    seed = 2

    def draw(self, canvas, rng):
        stubble(canvas, rng, 17000)
