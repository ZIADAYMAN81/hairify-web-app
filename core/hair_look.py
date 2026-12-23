"""hair_look.py — The colour and light of hair: read it from a photo, name it, and give it to new hair."""

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

_STEPS = (5, 10, 25, 40, 50, 65, 75, 90, 95)     # percentiles, from the darkest hair to the brightest


@dataclass
class HairLook:
    """How light and how coloured the hair is, from its shadows to its highlights."""
    levels: np.ndarray                  # (9, 3) CIE Lab values, one row per step
    words: str                          # for the image model
    rgb: Tuple[int, int, int]           # for the drawing
    is_own: bool = False


def _chosen(words, rgb, shadow, middle, highlight) -> HairLook:
    known = np.array([shadow, middle, highlight], float)
    return HairLook(np.stack([np.interp(_STEPS, (10, 50, 90), known[:, c]) for c in range(3)], axis=1), words, rgb)


# The colours to choose from. The Lab values describe shadows, middle tones and highlights.
COLOURS = {
    "Black": _chosen("jet black", (34, 30, 29), (8, 0.5, 0), (17, 1, 0.8), (33, 1, 1)),
    "Dark brown": _chosen("dark brown", (70, 48, 36), (11, 4, 5), (23, 7, 10), (42, 9, 16)),
    "Chestnut": _chosen("chestnut brown", (112, 66, 42), (13, 8, 9), (30, 15, 20), (52, 17, 29)),
    "Light brown": _chosen("light brown", (150, 108, 74), (20, 7, 13), (43, 10, 23), (66, 9, 29)),
    "Blonde": _chosen("golden blonde", (206, 168, 112), (34, 7, 21), (62, 6, 29), (84, 3, 29)),
    "Ginger": _chosen("natural ginger red", (176, 88, 42), (20, 16, 21), (42, 25, 36), (64, 22, 42)),
    "Silver": _chosen("silver grey", (168, 166, 164), (26, 0, 0), (55, 0, 1), (82, 0, 2)),
}


def to_lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def to_rgb(lab: np.ndarray) -> np.ndarray:
    return np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB) * 255, 0, 255)


def _by_lightness(lab: np.ndarray, steps) -> np.ndarray:
    """The colour at every step from the darkest pixels to the brightest: the middle of the pixels that are about as light."""
    lab = lab[np.argsort(lab[:, 0])]
    reach = max(5, len(lab) // 20)
    places = (np.array(steps) / 100 * (len(lab) - 1)).astype(int)
    return np.stack([np.median(lab[max(0, place - reach):place + reach + 1], axis=0) for place in places])


def read_look(photo: np.ndarray, hair: np.ndarray) -> Optional[HairLook]:
    """The look of the hair at the marked pixels, or nothing when there is too little hair to tell."""
    if hair.sum() < 150:
        return None
    levels = _by_lightness(to_lab(photo)[hair], _STEPS)
    rgb = np.clip(np.median(photo[hair], axis=0) + 6, 18, 235)
    return HairLook(levels, _name(levels), tuple(int(v) for v in rgb), is_own=True)


def _name(levels: np.ndarray) -> str:
    """The highlights say most about a hair colour: in the shadows, all hair is nearly black."""
    middle = levels[_STEPS.index(50)]
    if middle[0] > 70 and middle[2] >= 9:
        return "platinum blonde"
    if middle[0] > 82:
        return "snow white"
    light, a, b = levels[_STEPS.index(90)]
    strength, hue = np.hypot(a, b), np.degrees(np.arctan2(b, a))
    if strength < 7 and light > 40 and middle[0] > 22:
        return "silver grey" if light > 62 else "dark grey"
    if light < 22 or (strength < 12 and light < 45):
        return "jet black"
    if strength < 11:
        return "silver grey" if light > 62 else "grey"
    if hue < 54 and a > 17:
        return "natural ginger red" if light > 45 else "dark auburn red"
    if b > 23 and light > 60:
        return "golden blonde"
    return "dark brown" if light < 36 else "brown" if light < 52 else "light brown"


def distance(picture: np.ndarray, hair: np.ndarray, look: HairLook) -> float:
    """How far painted hair is from a look, as a distance between their middle colours in CIE Lab."""
    return float(np.linalg.norm(np.median(to_lab(picture)[hair], axis=0) - look.levels[_STEPS.index(50)]))


def give_look(picture: np.ndarray, hair: np.ndarray, matte: np.ndarray, look: HairLook, grain: float) -> np.ndarray:
    """
    Move the light and colour of painted hair towards a look, as float RGB.

    hair  : bool, pixels that are surely hair, used to measure what is there now
    matte : 0 to 1, how much each pixel is hair, used to blend
    grain : size in pixels of the finest detail, which keeps its own contrast

    The person's own colour is followed closely. A chosen colour is mostly left to the image model, which
    already has it from the description, because a strong correction makes hair look painted.
    """
    lab = to_lab(picture)
    light = lab[..., 0]
    now = _by_lightness(lab[hair], (5, 25, 50, 75, 95))
    want = lambda step: np.interp(step, _STEPS, look.levels[:, 0])
    pale = np.clip((want(50) - 15) / 20, 0, 1)                      # 0 for black hair, 1 for blonde or grey
    if look.is_own:
        neutral = np.clip((8 - np.hypot(*look.levels[_STEPS.index(50), 1:])) / 6, 0, 1)
        amounts = np.array((0.70, 0.85 + 0.12 * neutral, 0.85 + 0.12 * neutral))
    else:
        amounts = np.array((0.15, 0.25, 0.25))

    # Tone curve, from what the light is now to what it should be. In dark hair the deepest shadows may stay darker
    # than in short hair, and because new hair is smoother than real hair, it needs to be a little darker to look the same.
    bit = 6 * (1 - pale)
    darkest = want(5) - (1 - 0.7 * pale) * max(0, want(5) - now[0, 0])
    middle, brightest = want(50 - bit), want(95) + 0.3 * np.clip(now[4, 0] - want(95), 0, 10)
    halfway = (darkest + middle) / 2
    goal = np.maximum.accumulate([darkest, (1 - pale) * halfway + pale * (want(25) + halfway) / 2, middle, want(75 - bit), brightest])
    before = np.maximum.accumulate(np.r_[0, now[:, 0], 100] + np.arange(7) * 1e-3)
    after = np.maximum.accumulate(np.r_[max(0, goal[0] - now[0, 0]), goal, min(100, goal[-1] + 0.5 * (100 - now[4, 0]))])

    # The curve moves the broad light and shade. The strands on top keep their own contrast, or they would look painted.
    weight = np.clip(matte, 0, 1).astype(np.float32) + 1e-4
    broad = cv2.GaussianBlur(light * weight, (0, 0), max(1.0, grain)) / cv2.GaussianBlur(weight, (0, 0), max(1.0, grain))
    contrast = np.clip((goal[3] - goal[1]) / max(now[3, 0] - now[1, 0], 1), 0.65, 1.1)
    aim = np.empty_like(lab)
    aim[..., 0] = np.clip(np.interp(broad, before, after) + contrast * (light - broad), 0, 98)

    # Each brightness gets the colour it has in the wanted hair, keeping some of the painted variation
    steps = np.maximum.accumulate(look.levels[:, 0] + np.arange(len(_STEPS)) * 1e-3)
    for c in (1, 2):
        usual = np.interp(light, now[:, 0] + np.arange(5) * 1e-3, now[:, c])
        aim[..., c] = 0.95 * np.interp(aim[..., 0], steps, look.levels[:, c]) + 0.3 * np.clip(lab[..., c] - usual, -8, 8)

    return to_rgb(lab + (aim - lab) * np.clip(1.6 * matte, 0, 1)[..., None] * amounts)
