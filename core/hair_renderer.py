"""
hair_renderer.py — Composites a hairstyle onto a photo.

Steps:
  1. Scale, move and lean the hairstyle to fit the head
     (warp_affine with bilinear interpolation — from scratch)
  2. Soften the edges with a Gaussian blur on the alpha channel
  3. Optionally let the hair cast a soft shadow on the face and neck
  4. Alpha-composite the hair onto the photo
"""

import cv2
import numpy as np
from typing import Tuple

from utils.math_utils import gaussian_blur, make_scale_translate_matrix, warp_affine
from core.landmark_finder import LandmarkResult


# ---------------------------------------------------------------------------
# Main rendering functions
# ---------------------------------------------------------------------------

def render_hair(base: np.ndarray,
                overlay: np.ndarray,
                landmarks: LandmarkResult,
                offset_x: float = 0.0,
                offset_y: float = 0.0,
                scale: float = 1.0,
                feather_sigma: float = 0.6,
                shadow: bool = True) -> np.ndarray:
    """
    Put a hairstyle on the person in a photo.

    Parameters
    ----------
    base        : (H, W, 4) RGBA uint8 — the user's photo
    overlay     : (H, W, 4) RGBA uint8 — the hairstyle, from HairstyleBase.generate_overlay
    landmarks   : LandmarkResult from landmark_finder
    offset_x/y  : manual pixel nudge (for drag-to-reposition)
    scale       : additional scale factor applied on top of auto-fit
    feather_sigma: Gaussian sigma for edge softening
    shadow      : whether the hair darkens the skin next to it

    Returns
    -------
    (H, W, 4) RGBA uint8 composited image
    """
    hair = place_hair(overlay, landmarks, base.shape[1::-1], offset_x, offset_y, scale, feather_sigma)
    if shadow:
        base = cast_shadow(base, hair, landmarks)
    return alpha_composite(base, hair)


def place_hair(overlay: np.ndarray,
               landmarks: LandmarkResult,
               out_size: Tuple[int, int],
               offset_x: float = 0.0,
               offset_y: float = 0.0,
               scale: float = 1.0,
               feather_sigma: float = 0.6) -> np.ndarray:
    """The hairstyle alone, fitted to the head, on a transparent canvas of out_size (W, H)."""
    img_w, img_h = out_size
    placed = np.zeros((img_h, img_w, 4), dtype=np.uint8)

    # A drawing much larger than its place in the photo is averaged down first, to keep the strands smooth
    shrink = np.hypot(*landmarks.overlay_matrix(*overlay.shape[1::-1])[:2, 0]) * scale
    if shrink < 1 / 1.5:
        overlay = cv2.resize(overlay, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)

    # Fit to the head, then the manual adjustments: grow around the eyes, and nudge
    h, w = overlay.shape[:2]
    ex, ey = landmarks.eyes
    adjust = make_scale_translate_matrix(scale, scale, ex * (1 - scale) + offset_x, ey * (1 - scale) + offset_y)
    M = adjust @ landmarks.overlay_matrix(w, h)

    # Only the part of the photo under the hairstyle needs work
    corners = (M @ np.array([[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1]]))[:2]
    pad = int(3 * feather_sigma) + 1
    x0, y0 = np.maximum(corners.min(axis=1).astype(int) - pad, 0)
    x1, y1 = np.minimum(corners.max(axis=1).astype(int) + pad, (img_w, img_h))
    if x1 <= x0 or y1 <= y0:
        return placed
    M = make_scale_translate_matrix(1, 1, -x0, -y0) @ M
    part = warp_affine(overlay.astype(np.float64), M, (x1 - x0, y1 - y0))
    if feather_sigma > 0:
        part[:, :, 3:4] = gaussian_blur(part[:, :, 3:4], sigma=feather_sigma, radius=max(1, int(feather_sigma * 2)))
    placed[y0:y1, x0:x1] = np.clip(part, 0, 255).astype(np.uint8)
    return placed


def cast_shadow(photo: np.ndarray, hair: np.ndarray, landmarks: LandmarkResult, strength: float = 0.42) -> np.ndarray:
    """Darken the face, neck and shoulders next to the hair, so it looks like it is really there."""
    unit = landmarks.unit
    dark = np.roll(hair[:, :, 3] / 255.0, (int(0.07 * unit), int(0.03 * unit)), axis=(0, 1))
    dark = cv2.GaussianBlur(dark, (0, 0), max(0.11 * unit, 0.5))
    # Not the wall behind the person: inside the face oval, on the neck, or on the shoulders
    ys, xs = np.mgrid[0:photo.shape[0], 0:photo.shape[1]]
    x, y = landmarks.to_head(xs, ys)
    face = np.hypot(x / 1.05, (y - 0.25) / 1.50) < 1
    person = (face | ((np.abs(x) < 0.55) & (y > 1.0)) | (y > 2.6)).astype(float)
    dark = dark * cv2.GaussianBlur(person, (0, 0), max(0.08 * unit, 0.5))
    out = photo.copy()
    out[:, :, :3] = np.clip(photo[:, :, :3] * (1 - strength * dark)[:, :, None], 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# Alpha compositing (from scratch)
# ---------------------------------------------------------------------------

def alpha_composite(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    """
    Porter-Duff "over" composite: place src over dst.

    Both arrays must be (H, W, 4) RGBA uint8 with the same shape.
    Returns (H, W, 4) RGBA uint8.
    """
    assert dst.shape == src.shape, "dst and src must have the same shape"

    src_a = src[:, :, 3:4].astype(np.float64) / 255.0  # (H, W, 1)
    dst_a = dst[:, :, 3:4].astype(np.float64) / 255.0

    src_rgb = src[:, :, :3].astype(np.float64)
    dst_rgb = dst[:, :, :3].astype(np.float64)

    # out_rgb = src_rgb * src_a + dst_rgb * dst_a * (1 - src_a)
    out_a = src_a + dst_a * (1.0 - src_a)
    # Avoid divide-by-zero where out_a == 0
    safe_a = np.where(out_a > 0, out_a, 1.0)
    out_rgb = (src_rgb * src_a + dst_rgb * dst_a * (1.0 - src_a)) / safe_a

    out = np.zeros_like(dst)
    out[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    out[:, :, 3]  = np.clip(out_a[:, :, 0] * 255.0, 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# Utility: create a split-view (before|after) image
# ---------------------------------------------------------------------------

def make_split_view(base: np.ndarray, composited: np.ndarray,
                    split_ratio: float = 0.5) -> np.ndarray:
    """
    Return a side-by-side before/after view.

    split_ratio: where the vertical divider sits (0.5 = centre).
    """
    H, W = base.shape[:2]
    split_x = int(W * split_ratio)
    result = composited.copy()
    result[:, :split_x] = base[:, :split_x]
    # Draw divider line
    lw = 2
    result[:, max(0, split_x - lw):split_x + lw] = [255, 255, 255, 200]
    return result
