"""Fish detectors. Both return a list of (track_id, (x1, y1, x2, y2))."""
from __future__ import annotations

import os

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
        self.missed: dict[int, int] = {}  # frames since each track was last seen
        self.max_missed = 10
        self.next_id = 1
        self.seen = 0
        self.warmup = 40

    def detect(self, frame: np.ndarray):
        mask = self.bg.apply(frame)
        self.seen += 1
        if self.seen < self.warmup:  # background model is not ready yet
            return []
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
        # Keep unmatched tracks for a few frames so a fish hidden behind a plant keeps its id.
        for tid, pos in self.tracks.items():
            if tid not in new_tracks:
                self.missed[tid] = self.missed.get(tid, 0) + 1
                if self.missed[tid] <= self.max_missed:
                    new_tracks[tid] = pos
        for tid in used:
            self.missed[tid] = 0
        self.tracks = new_tracks
        return out


class OnnxFishDetector(MotionDetector):
    """Free pretrained YOLO11n fish detector run through OpenCV DNN.

    Weights: akridge/yolo11-fish-detector-grayscale (Hugging Face, AGPL-3.0).
    Needs no PyTorch, so it works on low-memory machines.
    The model was trained on grayscale images, so frames are converted to gray first.
    Reuses the centroid tracker from MotionDetector for stable ids.
    """

    def __init__(self, onnx_path: str, conf: float = 0.3, nms: float = 0.45, size: int = 640):
        super().__init__(max_dist=100)
        self.net = cv2.dnn.readNetFromONNX(onnx_path)
        self.conf, self.nms, self.size = conf, nms, size

    def detect(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        blob = cv2.dnn.blobFromImage(gray, 1 / 255.0, (self.size, self.size), swapRB=True)
        self.net.setInput(blob)
        pred = self.net.forward()[0].T  # (8400, 5): cx, cy, bw, bh, score
        pred = pred[pred[:, 4] > self.conf]
        sx, sy = w / self.size, h / self.size
        rects = [[int((cx - bw / 2) * sx), int((cy - bh / 2) * sy), int(bw * sx), int(bh * sy)]
                 for cx, cy, bw, bh, _ in pred]
        keep = cv2.dnn.NMSBoxes(rects, pred[:, 4].tolist(), self.conf, self.nms) if rects else []
        boxes = [(rects[i][0], rects[i][1], rects[i][0] + rects[i][2], rects[i][1] + rects[i][3])
                 for i in np.array(keep).flatten()]
        return self._assign(boxes)


class WorldDetector:
    """Free zero-shot detector (YOLO-World v2). Finds objects from text prompts.

    Works on aquarium video without any training. Prompts can be species names,
    so the detector also gives a first species guess per fish (self.labels).
    Weights download automatically on first run (~25 MB + ~340 MB CLIP text model).
    """

    def __init__(self, weights: str | None = None, prompts=None, conf: float = 0.12, imgsz: int = 640):

        if weights is None:  # keep the weights inside the project's models/ folder
            weights = os.path.join(os.path.dirname(__file__), "..", "models", "yolov8s-worldv2.pt")
        from ultralytics import YOLOWorld  # imported lazily: heavy

        self.model = YOLOWorld(weights)
        from .species_db import prompts as species_prompts

        # One prompt per known species (see species_db.py) plus a generic "fish".
        self.model.set_classes(prompts or species_prompts())
        self.conf = conf
        self.track_conf = 0.05  # low: the tracker itself filters with fish_tracker.yaml
        self.imgsz = imgsz      # smaller = faster on CPU (640 is ~2x faster than 960)
        self.tracker_cfg = os.path.join(os.path.dirname(__file__), "fish_tracker.yaml")
        self.labels: dict[int, str] = {}  # track id -> latest class name

    def reset(self) -> None:
        """Forget tracks so a new video starts with fresh ids (model stays loaded)."""
        self.model.predictor = None
        self.labels.clear()

    def detect_once(self, image: np.ndarray):
        """Detect without tracking (for single photos). Ids are 1, 2, 3, ..."""
        res = self.model.predict(image, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        out = []
        for i, (box, k) in enumerate(zip(res.boxes.xyxy.int().tolist(), res.boxes.cls.int().tolist()), 1):
            self.labels[i] = res.names[k]
            out.append((i, tuple(box)))
        return out

    def detect(self, frame: np.ndarray):
        res = self.model.track(frame, persist=True, conf=self.track_conf, imgsz=self.imgsz,
                               tracker=self.tracker_cfg, verbose=False)[0]
        out = []
        if res.boxes is None or res.boxes.id is None:
            return out
        for tid, box, k in zip(res.boxes.id.int().tolist(), res.boxes.xyxy.int().tolist(),
                               res.boxes.cls.int().tolist()):
            self.labels[tid] = res.names[k]
            out.append((tid, tuple(box)))
        return out


class YoloDetector:
    """Fish detector trained with training/fish_doctor_training.ipynb (fast on CPU)."""

    def __init__(self, weights: str, conf: float = 0.35, imgsz: int = 640):
        from ultralytics import YOLO  # imported lazily: heavy

        self.model = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz
        self.tracker_cfg = os.path.join(os.path.dirname(__file__), "fish_tracker.yaml")

    def warmup(self) -> None:
        """Build the predictor and tracker once (~2 s) so the first real video starts fast."""
        self.detect(np.zeros((360, 640, 3), np.uint8))
        self.reset()

    def reset(self) -> None:
        """Forget tracks so a new video starts with fresh ids, but keep the loaded predictor."""
        trackers = getattr(getattr(self.model, "predictor", None), "trackers", None)
        if trackers:
            for t in trackers:
                t.reset()
        else:
            self.model.predictor = None

    def detect(self, frame: np.ndarray):
        res = self.model.track(frame, persist=True, conf=self.conf, imgsz=self.imgsz, verbose=False,
                               tracker=self.tracker_cfg)[0]
        out = []
        if res.boxes is None or res.boxes.id is None:
            return out
        for tid, box in zip(res.boxes.id.int().tolist(), res.boxes.xyxy.int().tolist()):
            out.append((tid, tuple(box)))
        return out
