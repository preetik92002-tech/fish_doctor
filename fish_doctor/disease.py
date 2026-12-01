"""Trained disease detector (optional, most accurate path).

Train a YOLO detection model on a fish-disease dataset and point
FISH_DISEASE_MODEL at the weights. Each detected box is drawn as a circle.
See models/README.md for the class list and training steps.
"""
from __future__ import annotations

import numpy as np

# Diseases the project aims to cover. Class names in your dataset should match.
DISEASES = [
    "Ich (white spot)",
    "Velvet",
    "Fin rot",
    "Fungus (cotton wool)",
    "Columnaris",
    "Dropsy (swollen body)",
    "Popeye",
    "Cloudy eye",
    "Ulcer / open wound",
    "Gill disease",
    "Parasites / lice",
    "Bacterial infection",
]


class DiseaseModel:
    def __init__(self, weights: str | None = None, conf: float = 0.4):
        self.model = None
        self.conf = conf
        if weights:
            from ultralytics import YOLO

            self.model = YOLO(weights)

    def detect(self, crop: np.ndarray) -> list[tuple[str, float, tuple[int, int, int, int]]]:
        """Return [(disease_name, confidence, (x1, y1, x2, y2) in crop pixels)]."""
        if self.model is None or crop is None or crop.size == 0:
            return []
        res = self.model.predict(crop, conf=self.conf, verbose=False)[0]
        out = []
        for box, c, k in zip(res.boxes.xyxy.int().tolist(), res.boxes.conf.tolist(), res.boxes.cls.int().tolist()):
            out.append((res.names[k], float(c), tuple(box)))
        return out
