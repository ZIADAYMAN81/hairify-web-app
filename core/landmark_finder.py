"""
landmark_finder.py — Work out where the hairstyle goes from the position of the eyes.

Hairstyles are drawn in head coordinates (see hairstyles/strands.py): the origin is between the eyes and
1 is the distance from the eyes to the mouth.
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from core.face_detector import FaceResult
from hairstyles.strands import HEIGHT, LEFT, TOP, WIDTH

# How big one head unit is, from the distance between the eyes and from the face box: averages over about
# 170 photos. The eyes say more, but the two together have fewer large mistakes than either alone.
_EYE_GAPS_PER_UNIT, _BOXES_PER_UNIT = 1.034, 1 / 0.385
_TRUST_IN_EYES = 0.7


@dataclass
class LandmarkResult:
    """Where the head is in the photo."""
    eyes: Tuple[float, float]   # point between the eyes
    unit: float                 # pixels in one head unit
    tilt: float = 0.0           # how far the head leans clockwise, in degrees

    @property
    def lean(self) -> np.ndarray:
        """Rotation matrix for the tilt."""
        c, s = np.cos(np.radians(self.tilt)), np.sin(np.radians(self.tilt))
        return np.array([[c, -s], [s, c]])

    def overlay_matrix(self, width: int, height: int) -> np.ndarray:
        """3x3 matrix that takes pixels of a (width, height) hairstyle drawing to pixels of the photo."""
        to_head = np.array([[WIDTH / width, 0, LEFT], [0, HEIGHT / height, TOP], [0, 0, 1]])
        to_photo = np.eye(3)
        to_photo[:2, :2] = self.lean * self.unit
        to_photo[:2, 2] = self.eyes
        return to_photo @ to_head

    def to_photo(self, x, y):
        """Head coordinates to pixels in the photo."""
        (a, b), (c, d) = self.lean * self.unit
        x, y = np.asarray(x), np.asarray(y)
        return self.eyes[0] + a * x + b * y, self.eyes[1] + c * x + d * y

    def to_head(self, px, py):
        """Pixels in the photo to head coordinates."""
        (a, b), (c, d) = self.lean.T / self.unit
        px, py = np.asarray(px) - self.eyes[0], np.asarray(py) - self.eyes[1]
        return a * px + b * py, c * px + d * py


def find_landmarks(face: FaceResult) -> LandmarkResult:
    """Head position from a detected face."""
    from_eyes = max(face.eye_gap, 1.0) / _EYE_GAPS_PER_UNIT
    from_box = max(face.h, 1.0) / _BOXES_PER_UNIT
    unit = from_eyes ** _TRUST_IN_EYES * from_box ** (1 - _TRUST_IN_EYES)
    return LandmarkResult(eyes=(face.eye_x, face.eye_y), unit=max(unit, 1.0), tilt=face.tilt)
