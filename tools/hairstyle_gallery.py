"""Draw every hairstyle on a mannequin and save them as one picture. Run from the project root:

    python tools/hairstyle_gallery.py            # writes docs/hairstyles.jpg
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]

from core.hair_renderer import render_hair
from core.landmark_finder import LandmarkResult
from hairstyles.style_catalog import CATALOG
from mannequin import EYES, UNIT, mannequin

# Hairstyle, hair colour, skin colour
LOOKS = [
    ("Long Straight", (56, 44, 38), (226, 184, 156)), ("Long Wavy", (132, 86, 52), (238, 204, 182)),
    ("Loose Curls", (72, 45, 31), (182, 128, 96)), ("Curly Afro", (54, 41, 35), (112, 76, 57)),
    ("Bob Cut", (150, 62, 38), (240, 208, 188)), ("Pixie Cut", (214, 172, 112), (232, 196, 172)),
    ("Man Bun", (92, 62, 42), (214, 170, 142)), ("Undercut", (48, 40, 37), (196, 148, 116)),
    ("Mohawk", (58, 44, 37), (206, 160, 130)), ("Cornrows", (50, 39, 34), (126, 86, 64)),
    ("Buzz Cut", (52, 41, 36), (150, 104, 78)), ("Long Wavy", (206, 198, 188), (222, 180, 154)),
]
COLUMNS, CELL_W, CELL_H, LABEL = 4, 400, 452, 40


def look(style: str, color, skin) -> Image.Image:
    person = np.array(Image.fromarray(mannequin(skin=skin)).convert("RGBA"))
    hair = CATALOG[style].generate_overlay(640, 832, color=color)
    done = Image.fromarray(render_hair(person, hair, LandmarkResult(EYES, UNIT))).convert("RGB")
    return done.crop((0, 10, 640, 10 + int(640 * CELL_H / CELL_W))).resize((CELL_W, CELL_H), Image.LANCZOS)


def main() -> None:
    rows = -(-len(LOOKS) // COLUMNS)
    sheet = Image.new("RGB", (COLUMNS * (CELL_W + 12) - 12, rows * (CELL_H + LABEL + 8) - 8), "white")
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(size=22)
    for i, (style, color, skin) in enumerate(LOOKS):
        x, y = (i % COLUMNS) * (CELL_W + 12), (i // COLUMNS) * (CELL_H + LABEL + 8)
        sheet.paste(look(style, color, skin), (x, y))
        name = style if style not in [l[0] for l in LOOKS[:i]] else f"{style}, silver"
        draw.text((x + CELL_W / 2, y + CELL_H + LABEL / 2), name, font=font, fill=(40, 48, 64), anchor="mm")
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    path = os.path.join(ROOT, "docs", "hairstyles.jpg")
    sheet.save(path, quality=88, optimize=True)
    print(f"wrote {os.path.normpath(path)} {sheet.size}")


if __name__ == "__main__":
    main()
