"""curly_afro.py — A round afro of tight coils."""

from hairstyles.base_style import HairstyleBase
from hairstyles.strands import coils


class CurlyAfro(HairstyleBase):
    name = "Curly Afro"
    description = "Voluminous natural coils"
    gender = "unisex"
    length = "medium"
    default_color = (60, 43, 36)
    thumb_bg = (20, 12, 25)
    seed = 4

    def draw(self, canvas, rng):
        coils(canvas, rng)
