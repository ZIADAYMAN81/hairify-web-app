"""A drawn mannequin that the face detector accepts, so the app can be tested and shown without using anyone's photo."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hairstyles.strands import HEIGHT, LEFT, TOP, WIDTH

EYES, UNIT = (320, 346), 128      # where the point between the eyes is at width 640, and the eye-to-mouth distance


def mannequin(width: int = 640, skin=(214, 170, 142), wall=((233, 238, 244), (205, 214, 226))) -> np.ndarray:
    """Head and shoulders, (height, width, 3) uint8, drawn in the head coordinates of hairstyles/strands.py."""
    height = int(round(width * HEIGHT / WIDTH))
    y, x = np.mgrid[0:height, 0:width] * (WIDTH / width)
    x, y = x + LEFT, y + TOP
    skin = np.array(skin, dtype=float)
    down = ((y - TOP) / HEIGHT)[..., None]
    img = np.array(wall[0]) * (1 - down) + np.array(wall[1]) * down

    def spot(cx, cy, rx, ry):
        return np.exp(-((x - cx) / rx) ** 2 - ((y - cy) / ry) ** 2)

    def add(shape, light):
        soft = cv2.GaussianBlur(shape.astype(float), (0, 0), 0.9)[..., None]
        return img * (1 - soft) + np.clip(skin * np.clip(light, 0, 1.25)[..., None], 0, 255) * soft

    # Neck, shoulders and ears
    half = 0.50 + 0.10 * np.clip((y - 1.9) / 0.7, 0, 1) ** 2 + 1.75 * np.clip((y - 2.35) / 1.3, 0, 1) ** 0.62
    img = add((np.abs(x) < half) & (y > 0.9), 0.80 - 0.30 * (x / half) ** 2 - 0.10 * x / half - 0.26 * np.exp(-((y - 1.45) / 0.42) ** 2))
    for side in (-1, 1):
        img = add(((x - side * 1.05) / 0.13) ** 2 + ((y - 0.22) / 0.34) ** 2 < 1, np.full_like(x, 0.82 - 0.06 * side))

    # Head: round above, narrowing to the chin, lit from the upper left
    half = 1.05 * np.sqrt(np.clip(1 - (np.minimum(y, 0) / 1.70) ** 2, 0, 1)) * (1 - 0.50 * np.clip((y - 0.35) / 1.33, 0, 1) ** 2.3)
    half = half * np.sqrt(np.clip(1 - np.maximum(0, (y - 1.05) / 0.64) ** 2.4, 0, 1))
    across = np.where(half > 0, x / np.maximum(half, 1e-6), 2)
    light = 0.40 + 0.62 * np.sqrt(np.clip(1 - 0.92 * across ** 2, 0, 1)) - 0.13 * across - 0.10 * np.clip(y - 0.7, 0, 1)
    light = light - 0.24 * (spot(-0.52, -0.02, 0.27, 0.13) + spot(0.52, -0.02, 0.27, 0.13))                  # eye sockets
    light = light + 0.10 * spot(0, 0.32, 0.08, 0.38) - 0.15 * spot(0.15, 0.50, 0.08, 0.20) - 0.13 * spot(0, 0.66, 0.24, 0.05)  # nose
    light = light + 0.06 * (spot(-0.58, 0.42, 0.28, 0.22) + spot(0.58, 0.42, 0.28, 0.22)) - 0.10 * spot(0, 1.18, 0.28, 0.05)
    img = add(np.abs(across) < 1, light)

    # Lips, closed eyes and brows
    lips = 0.50 * np.clip(1 - np.abs(x / 0.50) ** 3, 0, 1) * np.exp(-((y - 1.0) / (0.09 - 0.05 * np.abs(x))) ** 2)
    img = img * (1 - lips[..., None]) + skin * (0.80, 0.60, 0.66) * lips[..., None]
    img = img * (1 - 0.25 * (np.clip(1 - np.abs(x / 0.46) ** 4, 0, 1) * np.exp(-((y - 1.0) / 0.016) ** 2))[..., None])
    for side in (-1, 1):
        u = (x - side * 0.52) / 0.24
        lid = (np.abs(u) < 1) & (np.abs(y - 0.02 - 0.06 * (1 - u ** 2)) < 0.02)
        img = img * (1 - 0.60 * cv2.GaussianBlur(lid.astype(float), (0, 0), 0.8))[..., None]
        u = (x - side * 0.54) / 0.30
        brow = np.clip(1 - np.abs(u) ** 3, 0, 1) * np.exp(-((y + 0.27 + 0.05 * (1 - u ** 2)) / 0.036) ** 2)
        img = img * (1 - 0.55 * brow)[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)
