"""
face_detector.py — Find the face in a photo, its eyes, and its proportions.

OpenCV's frontal-face and eye detectors do the finding; the main Hairify project uses the same
face detector. The hand-written skin-tone mask is the fallback for photos where they see nothing.
"""

import threading
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from utils.math_utils import rgb_to_ycbcr


def _cascade(name: str) -> cv2.CascadeClassifier:
    return cv2.CascadeClassifier(f"{cv2.data.haarcascades}haarcascade_{name}.xml")


_face_finder = _cascade("frontalface_default")
_eye_finders = [_cascade("eye"), _cascade("eye_tree_eyeglasses")]
_even_out = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
_lock = threading.Lock()  # the finders are shared, and they are not safe to use from two requests at once

# How the photo is searched, one look after another: (longest side in pixels, turn in degrees). Upright
# first, then for leaning heads, then more closely for people who are further away.
_LOOKS = ((480, 0), (480, 15), (480, -15), (480, 30), (480, -30), (1100, 0))
_SMALLEST_FACE = 48  # in pixels at that size
# Where the eyes are in the face box when they cannot be found, as shares of its size (from about 170 photos)
_EYE_LINE, _EYE_GAP = 0.385, 0.40


@dataclass
class FaceResult:
    found: bool               # False when the position is only a guess
    # Face box
    x: int = 0
    y: int = 0
    w: int = 0
    h: int = 0
    # Point between the eyes, the distance from one eye to the other, and how far the head leans
    # clockwise, in degrees
    eye_x: float = 0.0
    eye_y: float = 0.0
    eye_gap: float = 0.0
    tilt: float = 0.0

    @classmethod
    def from_box(cls, found: bool, x: float, y: float, w: float, h: float) -> "FaceResult":
        """A face known only by its box; the eyes are where they usually are."""
        return cls(found, int(x), int(y), int(w), int(h),
                   eye_x=float(x + w / 2), eye_y=float(y + _EYE_LINE * h), eye_gap=float(max(_EYE_GAP * h, 1)))


def detect_face(image_rgba: np.ndarray) -> FaceResult:
    """
    The main face in the photo: the largest one with two eyes in it.

    A box without eyes may be a mistake, so the search goes on, and such a box is only used when
    nothing better turns up.
    """
    grey = cv2.cvtColor(image_rgba[:, :, :3], cv2.COLOR_RGB2GRAY)
    H, W = grey.shape
    without_eyes = None
    for side, turn in _LOOKS:
        if side > _LOOKS[0][0] >= max(H, W):
            continue                                            # a small photo has no more detail to show
        M = cv2.getRotationMatrix2D((W / 2, H / 2), turn, 1)
        view = cv2.warpAffine(grey, M, (W, H), borderMode=cv2.BORDER_REPLICATE) if turn else grey
        with _lock:
            boxes = _find_faces(view, side)
            pairs = [_find_eyes(view, box) for box in boxes]
        for box, pair in zip(boxes, pairs):
            if pair:
                return _face(box, pair, turn, cv2.invertAffineTransform(M))
        if boxes and without_eyes is None:
            without_eyes = _face(boxes[0], None, turn, cv2.invertAffineTransform(M))
    return without_eyes or _skin_tone_guess(image_rgba[:, :, :3])


def _face(box, pair, turn: float, back: np.ndarray) -> FaceResult:
    """A find in the turned photo, put back where it is in the photo itself."""
    x, y, w, h = box
    face = FaceResult.from_box(True, x, y, w, h)
    if pair:
        (lx, ly), (rx, ry) = pair
        face.eye_x, face.eye_y, face.eye_gap = (lx + rx) / 2, (ly + ry) / 2, float(np.hypot(rx - lx, ry - ly))
        face.tilt = float(np.degrees(np.arctan2(ry - ly, rx - lx)))
    if turn:
        cx, cy = back @ (x + w / 2, y + h / 2, 1)
        face.x, face.y = int(cx - w / 2), int(cy - h / 2)
        face.eye_x, face.eye_y = (float(v) for v in back @ (face.eye_x, face.eye_y, 1))
        face.tilt += turn
    return face


def _find_faces(grey: np.ndarray, side: int) -> List[Tuple[int, int, int, int]]:
    """Up to four things that look like a frontal face, as (x, y, w, h), largest first."""
    k = side / max(grey.shape)
    small = cv2.resize(grey, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    faces = ()
    for look in (lambda: small, lambda: _even_out.apply(small)):
        # Evening out the contrast matters for darker skin, which was missed more often without it
        faces = _face_finder.detectMultiScale(look(), 1.1, 5, minSize=(_SMALLEST_FACE, _SMALLEST_FACE))
        if len(faces):
            break
    return [tuple(int(round(v / k)) for v in f) for f in sorted(faces, key=lambda f: -f[2] * f[3])[:4]]


def _find_eyes(grey: np.ndarray, box: Tuple[int, int, int, int]) -> Optional[List[Tuple[float, float]]]:
    """The left and right eye inside a face box, or None when there is no believable pair."""
    x, y, w, h = box
    x0, y0 = max(0, x), max(0, y)
    top = grey[y0:y + int(0.62 * h), x0:x + w]
    if min(top.shape) < 8:
        return None
    size = 240                                                  # every face is looked at 240 pixels wide
    k = size / w
    top = cv2.equalizeHist(cv2.resize(top, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC))
    eyes = [((ex + 0.50 * ew) / size, (ey + 0.53 * eh) / size) for finder in _eye_finders
            for ex, ey, ew, eh in finder.detectMultiScale(top, 1.06, 3, minSize=(34, 34), maxSize=(96, 96))]

    best, best_score = None, np.inf
    for l in eyes:
        for r in eyes:
            gap, drop = r[0] - l[0], r[1] - l[1]
            mx, my = (l[0] + r[0]) / 2, (l[1] + r[1]) / 2
            if not (0.28 < gap < 0.60 and abs(drop) < 0.5 * gap and 0.32 < mx < 0.68 and 0.20 < my < 0.52):
                continue
            # How far the pair is from the usual place, in typical spreads
            score = ((gap - 0.41) / 0.06) ** 2 + ((my - 0.385) / 0.04) ** 2 + ((mx - 0.5) / 0.05) ** 2 + (drop / 0.08) ** 2
            if score < best_score:
                best, best_score = (l, r), score
    return best and [(x0 + px * w, y0 + py * w) for px, py in best]


def face_proportions(rgb: np.ndarray, face: FaceResult) -> Tuple[float, float]:
    """
    Rough width and height of the face itself, for the face-shape estimate.

    The width is where this person's own skin colour ends on each side at cheek level. The height
    follows from the detector's box, which always reaches from the forehead to the chin.
    """
    H, W = rgb.shape[:2]
    chroma = rgb_to_ycbcr(rgb)[:, :, 1:]
    cx = int(np.clip(face.x + face.w / 2, 0, W - 1))
    x0, x1 = max(0, int(face.x + 0.3 * face.w)), int(face.x + 0.7 * face.w)
    cheeks = chroma[max(0, int(face.y + 0.45 * face.h)):int(face.y + 0.68 * face.h), x0:x1].reshape(-1, 2)
    if cheeks.size == 0:
        return float(face.w), float(face.h)
    skin = (np.abs(chroma - np.median(cheeks, axis=0)) < 2.8 * np.maximum(cheeks.std(axis=0), 3)).all(axis=2)

    gap, reach = max(2, face.w // 60), int(0.7 * face.w)
    widths = []
    for share in np.linspace(0.42, 0.68, 14):
        row = skin[min(H - 1, int(face.y + share * face.h))]
        widths.append(_run(row[cx::-1][:reach], gap) + _run(row[cx:][:reach], gap))
    return float(np.clip(np.median(widths), 0.5 * face.w, 1.2 * face.w)), 1.1 * face.h


def _run(row: np.ndarray, gap: int) -> int:
    """How far the True values reach from the start, stepping over gaps of up to ``gap`` pixels."""
    hits = np.flatnonzero(row)
    breaks = np.flatnonzero(np.diff(hits, prepend=0) > gap)
    return int(hits[breaks[0] - 1] if len(breaks) and breaks[0] > 0 else 0 if len(breaks) or not len(hits) else hits[-1])


# ---------------------------------------------------------------------------
# Fallback: skin tones
# ---------------------------------------------------------------------------

def _skin_mask_ycbcr(rgb: np.ndarray) -> np.ndarray:
    """Boolean mask of skin-tone pixels using standard YCbCr thresholds."""
    ycbcr = rgb_to_ycbcr(rgb)
    Cb = ycbcr[:, :, 1]
    Cr = ycbcr[:, :, 2]
    return (Cb >= 77) & (Cb <= 127) & (Cr >= 133) & (Cr <= 173)


def _skin_tone_guess(rgb: np.ndarray) -> FaceResult:
    """Box around the skin-coloured area when it could be a face, otherwise a centred guess."""
    H, W = rgb.shape[:2]
    rows, cols = np.nonzero(_skin_mask_ycbcr(rgb))
    if rows.size >= 0.01 * W * H:
        x, y, w, h = cols.min(), rows.min(), np.ptp(cols), np.ptp(rows)
        if 0.5 <= w / max(h, 1) <= 1.5 and w < 0.7 * W:
            return FaceResult.from_box(False, x, y, w, h)
    return _fallback(W, H)


def _fallback(img_w: int, img_h: int) -> FaceResult:
    """Centred guess when nothing in the photo looks like a face."""
    side = int(0.4 * min(img_w, img_h))
    return FaceResult.from_box(False, (img_w - side) // 2, int(0.18 * img_h), side, side)
