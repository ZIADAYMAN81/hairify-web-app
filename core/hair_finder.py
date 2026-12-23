"""
hair_finder.py — Tell hair, skin and clothes apart in a photo.

Uses Google's selfie segmenter (MediaPipe, Apache 2.0): a 16 MB network that gives every pixel a chance of
being background, hair, body skin, face skin, clothes or something else, such as glasses.
"""

import os

import cv2
import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "selfie_multiclass_256x256.tflite")
BACKGROUND, HAIR, BODY, FACE, CLOTHES, OTHER = range(6)


class HairFinder:
    """Call it with an (H, W, 3) RGB photo to get (H, W, 6) chances between 0 and 1."""

    def __init__(self, path: str = MODEL_PATH):
        from ai_edge_litert.interpreter import Interpreter
        self._net = Interpreter(model_path=path, num_threads=4)
        self._net.allocate_tensors()
        self._input = self._net.get_input_details()[0]["index"]
        self._output = self._net.get_output_details()[0]["index"]

    def __call__(self, photo: np.ndarray) -> np.ndarray:
        small = cv2.resize(photo, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 127.5 - 1
        self._net.set_tensor(self._input, small[None])
        self._net.invoke()
        scores = self._net.get_tensor(self._output)[0]
        chances = np.exp(scores - scores.max(axis=2, keepdims=True))
        chances /= chances.sum(axis=2, keepdims=True)
        return np.clip(cv2.resize(chances, photo.shape[1::-1], interpolation=cv2.INTER_CUBIC), 0, 1)
