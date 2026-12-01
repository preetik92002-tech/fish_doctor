"""Next-movement prediction and behaviour checks per fish track.

A Kalman filter (constant velocity) predicts where each fish will be in the
next few frames. The same position history is used to flag odd behaviour,
which is often the first sign of illness or bad water.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

BEHAVIOUR = {
    "lethargic": "Barely moving (lethargic)",
    "erratic": "Erratic darting / flashing",
    "surface": "Stays at surface (gasping, low oxygen?)",
    "bottom": "Stuck at bottom (stress or illness?)",
}


class _Track:
    def __init__(self, x: float, y: float):
        kf = cv2.KalmanFilter(4, 2)  # state: x, y, vx, vy
        kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32
        )
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.0
        kf.statePost = np.array([[x], [y], [0], [0]], np.float32)
        self.kf = kf
        self.hist: deque[tuple[float, float]] = deque(maxlen=90)

    def update(self, x: float, y: float):
        self.kf.predict()
        self.kf.correct(np.array([[x], [y]], np.float32))
        self.hist.append((x, y))


class MotionPredictor:
    def __init__(self, horizon: int = 15):
        self.horizon = horizon  # how many frames ahead to look
        self.tracks: dict[int, _Track] = {}

    def update(self, track_id: int, center: tuple[float, float]) -> None:
        t = self.tracks.get(track_id)
        if t is None:
            t = self.tracks[track_id] = _Track(*center)
        t.update(*center)

    def predict(self, track_id: int) -> tuple[int, int] | None:
        """Predicted (x, y) position `horizon` frames from now."""
        t = self.tracks.get(track_id)
        if t is None:
            return None
        s = t.kf.statePost.flatten()
        return int(s[0] + s[2] * self.horizon), int(s[1] + s[3] * self.horizon)

    def behaviour(self, track_id: int, frame_h: int) -> dict[str, bool]:
        """Flag odd behaviour from the last ~3 seconds of positions."""
        flags = {k: False for k in BEHAVIOUR}
        t = self.tracks.get(track_id)
        if t is None or len(t.hist) < 45:
            return flags
        pts = np.array(t.hist, dtype=np.float32)
        steps = np.diff(pts, axis=0)
        speed = np.linalg.norm(steps, axis=1)
        if speed.mean() < 0.6:
            flags["lethargic"] = True
        # Erratic: big speed spikes plus many sharp direction changes.
        ang = np.arctan2(steps[:, 1], steps[:, 0])
        turns = np.abs(np.diff(np.unwrap(ang)))
        if speed.max() > 6 * (speed.mean() + 1e-3) and (turns > 1.5).mean() > 0.2:
            flags["erratic"] = True
        rel_y = pts[:, 1].mean() / max(frame_h, 1)
        if rel_y < 0.12:
            flags["surface"] = True
        if rel_y > 0.9 and speed.mean() < 1.5:
            flags["bottom"] = True
        return flags

    def forget(self, track_id: int) -> None:
        self.tracks.pop(track_id, None)
