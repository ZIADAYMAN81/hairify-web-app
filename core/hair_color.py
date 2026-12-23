"""hair_color.py — Read a person's own hair colour from the photo."""

from typing import Tuple

import numpy as np

from core.landmark_finder import LandmarkResult

DARK_BROWN = (62, 42, 31)   # used when there is no hair to read


def natural_hair_color(photo: np.ndarray, landmarks: LandmarkResult) -> Tuple[int, int, int]:
    """
    The colour of the hair just above the forehead, as (R, G, B) for a hairstyle drawing.

    Falls back to dark brown when that area is outside the photo, looks like skin (a shaved head), or
    has a colour hair does not have (a hat, or the wall behind the head).
    """
    hair = _sample(photo, landmarks, np.linspace(-0.55, 0.55, 23), np.linspace(-1.58, -1.24, 9))
    skin = _sample(photo, landmarks, np.linspace(-0.35, 0.35, 15), np.linspace(-0.80, -0.50, 7))
    if len(hair) < 100 or len(skin) < 50:
        return DARK_BROWN
    hair, skin = np.median(hair, axis=0), np.median(skin, axis=0)
    r, g, b = hair
    if hair.max() < 95:
        # Dark hair picks up a blue or green cast from the light around it. It can also be close to dark
        # skin, so it is not compared with the skin at all. Black hair is really a very dark brown.
        hair = np.minimum(hair, (r, 0.93 * r, 0.88 * r))
    elif not (r >= g - 8 and g >= b - 10 and r - b < 130) or np.abs(hair - skin).max() < 22:
        return DARK_BROWN
    # A drawing of light hair comes out darker than its colour, because of the shadows between the strands
    lighter = 1.0 + 0.35 * np.clip((hair.max() - 95) / 80, 0, 1)
    return tuple(int(v) for v in np.clip(hair * lighter + 6, 18, 235))


def _sample(photo: np.ndarray, landmarks: LandmarkResult, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Colours at a grid of points in head coordinates, leaving out those outside the photo."""
    H, W = photo.shape[:2]
    x, y = np.rint(landmarks.to_photo(*np.meshgrid(xs, ys))).astype(int)
    inside = (x >= 0) & (y >= 0) & (x < W) & (y < H)
    return photo[y[inside], x[inside], :3].astype(float)
