"""Species identification. Uses a YOLO classification model when given."""
from __future__ import annotations

import numpy as np


class SpeciesClassifier:
    def __init__(self, weights: str | None = None):
        self.model = None
        if weights:
            from ultralytics import YOLO

            self.model = YOLO(weights)

    def predict(self, crop: np.ndarray) -> str:
        """Return a species name, or 'Unknown fish' without a model."""
        if self.model is None or crop is None or crop.size == 0:
            return "Unknown fish"
        res = self.model.predict(crop, verbose=False)[0]
        return res.names[int(res.probs.top1)]
