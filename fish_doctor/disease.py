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


# Short class codes used by the freshwater fish disease dataset -> readable names.
# None = healthy (not reported as a problem).
CLASS_NAMES = {
    "BDA": "Bacterial disease (Aeromoniasis)",
    "BGD": "Bacterial gill disease",
    "BRD": "Bacterial red disease",
    "FDS": "Fungal disease (Saprolegniasis)",
    "HF": None,
    "PD": "Parasitic disease",
    "WTD": "White tail disease",
}


# Class names of the merged crop classifier (training notebook, Part E). None = healthy.
CLASS_NAMES.update({"Healthy": None, "healthy": None})


class DiseaseModel:
    """Wraps either a YOLO *detector* (boxes on the crop) or a YOLO *classifier*
    (one label for the whole fish crop, Part E of the training notebook).
    Both return the same format, so the pipeline does not care which one it has."""

    def __init__(self, weights: str | None = None, conf: float = 0.4, imgsz: int = 256,
                 cls_conf: float = 0.6):
        self.model = None
        self.conf = conf
        self.cls_conf = cls_conf  # classifier: top class must be at least this sure
        self.imgsz = imgsz
        self.is_classifier = False
        if weights:
            from ultralytics import YOLO

            self.model = YOLO(weights)
            self.is_classifier = getattr(self.model, "task", "") == "classify"
            if self.is_classifier:
                self.imgsz = 224  # the size the classifier was trained at

    def _classify(self, crops):
        results = self.model.predict(crops, imgsz=self.imgsz, verbose=False)
        out = []
        for crop, res in zip(crops, results):
            k, p = int(res.probs.top1), float(res.probs.top1conf)
            name = CLASS_NAMES.get(res.names[k], res.names[k])
            h, w = crop.shape[:2]
            out.append([(name, p, (0, 0, w, h))] if name is not None and p >= self.cls_conf else [])
        return out

    def detect_batch(self, crops: list[np.ndarray]) -> list[list[tuple[str, float, tuple[int, int, int, int]]]]:
        """Screen many fish crops in ONE model call (much faster than one call per fish)."""
        if self.model is None or not crops:
            return [[] for _ in crops]
        if self.is_classifier:
            return self._classify(crops)
        results = self.model.predict(crops, conf=self.conf, imgsz=self.imgsz, verbose=False)
        out = []
        for res in results:
            found = []
            for box, c, k in zip(res.boxes.xyxy.int().tolist(), res.boxes.conf.tolist(),
                                 res.boxes.cls.int().tolist()):
                name = CLASS_NAMES.get(res.names[k], res.names[k])
                if name is not None:
                    found.append((name, float(c), tuple(box)))
            out.append(found)
        return out

    def detect(self, crop: np.ndarray) -> list[tuple[str, float, tuple[int, int, int, int]]]:
        """Return [(disease_name, confidence, (x1, y1, x2, y2) in crop pixels)]."""
        if self.model is None or crop is None or crop.size == 0:
            return []
        if self.is_classifier:
            return self._classify([crop])[0]
        # A fish crop is small: 320 px is enough and ~4x faster than the default 640.
        res = self.model.predict(crop, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        out = []
        for box, c, k in zip(res.boxes.xyxy.int().tolist(), res.boxes.conf.tolist(), res.boxes.cls.int().tolist()):
            name = CLASS_NAMES.get(res.names[k], res.names[k])
            if name is None:  # the "healthy fish" class is not a finding
                continue
            out.append((name, float(c), tuple(box)))
        return out
