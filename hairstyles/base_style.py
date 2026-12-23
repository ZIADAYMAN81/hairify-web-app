"""
base_style.py — Abstract base class for all hairstyles.

Each hairstyle subclass must implement:
  - draw(canvas, rng): put its strands on the canvas
  - A set of metadata class attributes
"""

from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Optional, Tuple

import cv2
import numpy as np

from hairstyles.strands import HEIGHT, WIDTH, StrandCanvas, paint


@lru_cache(maxsize=32)
def _drawing(style: type, width: int) -> Tuple[np.ndarray, np.ndarray]:
    """The hairstyle without its colour. Drawing takes a second or two, so each one is kept."""
    canvas = StrandCanvas(width)
    style().draw(canvas, np.random.default_rng(style.seed))
    return canvas.render()


class HairstyleBase(ABC):
    """Abstract base for all procedurally-generated hairstyle overlays."""

    # ---- Metadata (override in subclasses) ----
    name: str = "Unnamed"
    description: str = ""
    gender: str = "unisex"          # 'male', 'female', 'unisex'
    length: str = "medium"          # 'short', 'medium', 'long'
    # Default hair color (R, G, B)
    default_color: Tuple[int, int, int] = (62, 42, 31)
    # Thumbnail background color for the gallery (dark palette)
    thumb_bg: Tuple[int, int, int] = (30, 20, 40)
    # Fixed, so a hairstyle looks the same every time
    seed: int = 1

    # ---- Abstract interface ----

    @abstractmethod
    def draw(self, canvas: StrandCanvas, rng: np.random.Generator) -> None:
        """Put the strands of this hairstyle on the canvas (see strands.py)."""

    # ---- Shared helpers ----

    def generate_overlay(self, width: int, height: int,
                         color: Optional[Tuple[int, int, int]] = None) -> np.ndarray:
        """
        The hairstyle as a picture.

        Parameters
        ----------
        width, height : canvas dimensions in pixels
        color         : hair colour (R, G, B); the style's own colour if left out

        Returns
        -------
        (height, width, 4) RGBA uint8 array where the hair pixels have
        non-zero alpha and the transparent background has alpha = 0.
        """
        overlay = paint(*_drawing(type(self), width), color or self.default_color)
        if overlay.shape[0] != height:
            overlay = cv2.resize(overlay, (width, height), interpolation=cv2.INTER_AREA)
        return overlay

    def thumbnail(self, size: int = 120) -> np.ndarray:
        """Return a small square thumbnail for the gallery panel."""
        from core.hair_renderer import alpha_composite
        bg = np.zeros((size, size, 4), dtype=np.uint8)
        bg[:] = (*self.thumb_bg, 255)
        w = int(size * WIDTH / HEIGHT)
        hair = np.zeros_like(bg)
        left = (size - w) // 2
        hair[:, left:left + w] = cv2.resize(self.generate_overlay(320, 416), (w, size), interpolation=cv2.INTER_AREA)
        return alpha_composite(bg, hair)
