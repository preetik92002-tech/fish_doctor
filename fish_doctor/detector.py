"""Fish detectors. Both return a list of (track_id, (x1, y1, x2, y2))."""
from __future__ import annotations

import cv2
import numpy as np


class MotionDetector:
    """Fallback detector for a fixed aquarium camera.

    Uses background subtraction to find moving blobs and a simple
    nearest-centroid tracker to keep ids stable. No weights needed,
    so the prototype runs on day one. Replace with YoloDetector for accuracy.
    """

    def __init__(self, min_area: int = 600, max_dist: int = 80):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32, detectShadows=False)
        self.min_area = min_area
        self.max_dist = max_dist
        self.tracks: dict[int, tuple[float, float]] = {}
        self.next_id = 1

    def detect(self, frame: np.ndarray):
        mask = self.bg.apply(frame)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            if cv2.contourArea(c) >= self.min_area:
                x, y, w, h = cv2.boundingRect(c)
                boxes.append((x, y, x + w, y + h))
        return self._assign(boxes)

    def _assign(self, boxes):
        """Match each box to the closest previous track, else open a new one."""
        out, used, new_tracks = [], set(), {}
        for b in boxes:
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            best, best_d = None, self.max_dist
            for tid, (px, py) in self.tracks.items():
                d = float(np.hypot(cx - px, cy - py))
                if tid not in used and d < best_d:
                    best, best_d = tid, d
            if best is None:
                best = self.next_id
                self.next_id += 1
            used.add(best)
            new_tracks[best] = (cx, cy)
            out.append((best, b))
        self.tracks = new_tracks
        return out


class YoloDetector:
    """YOLO detector + built-in tracker. Needs fish-trained weights (.pt)."""

    def __init__(self, weights: str, conf: float = 0.35):
        from ultralytics import YOLO  # imported lazily: heavy

        self.model = YOLO(weights)
        self.conf = conf

    def detect(self, frame: np.ndarray):
        res = self.model.track(frame, persist=True, conf=self.conf, verbose=False)[0]
        out = []
        if res.boxes is None or res.boxes.id is None:
            return out
        for tid, box in zip(res.boxes.id.int().tolist(), res.boxes.xyxy.int().tolist()):
            out.append((tid, tuple(box)))
        return out
