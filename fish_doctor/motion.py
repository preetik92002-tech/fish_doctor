"""Next-movement prediction and behaviour checks per fish track.

A Kalman filter (constant velocity) predicts where each fish will be in the
next few frames. The same history (position + box shape) is used to flag
strange behaviour, which is often the first sign of parasites, poor vision,
swim bladder trouble or bad water.

All rules are heuristics on a 2D camera view. They are hints to look closer,
not a diagnosis. Thresholds are tuned for ~25 processed frames per second.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

# key -> text shown on screen. advice.BEHAVIOUR_GUIDE explains each one.
BEHAVIOUR = {
    "lethargic": "Barely moving (lethargic)",
    "erratic": "Erratic darting",
    "flashing": "Flashing / rubbing on objects (itchy, parasites?)",
    "whirling": "Spinning in circles (whirling)",
    "bumping": "Bumping into things (poor vision?)",
    "tilted": "Swimming tilted or head-down (swim bladder?)",
    "shimmying": "Shimmying in place",
    "glass_surfing": "Glass surfing (stress)",
    "surface": "Stays at surface (gasping, low oxygen?)",
    "bottom": "Stuck at bottom (stress or illness?)",
}

WINDOW = 90       # frames of history kept per fish (~3.5 s)
MIN_HISTORY = 45  # frames needed before judging behaviour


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
        self.hist: deque[tuple[float, float]] = deque(maxlen=WINDOW)
        self.shape: deque[tuple[float, float]] = deque(maxlen=WINDOW)  # box (w, h)

    def update(self, x: float, y: float, wh: tuple[float, float] | None):
        self.kf.predict()
        self.kf.correct(np.array([[x], [y]], np.float32))
        self.hist.append((x, y))
        if wh is not None:
            self.shape.append(wh)


class MotionPredictor:
    def __init__(self, horizon: int = 15):
        self.horizon = horizon  # how many frames ahead to look
        self.tracks: dict[int, _Track] = {}

    def update(self, track_id: int, center: tuple[float, float],
               wh: tuple[float, float] | None = None) -> None:
        t = self.tracks.get(track_id)
        if t is None:
            t = self.tracks[track_id] = _Track(*center)
        t.update(*center, wh)

    def predict(self, track_id: int) -> tuple[int, int] | None:
        """Predicted (x, y) position `horizon` frames from now."""
        t = self.tracks.get(track_id)
        if t is None:
            return None
        s = t.kf.statePost.flatten()
        return int(s[0] + s[2] * self.horizon), int(s[1] + s[3] * self.horizon)

    def behaviour(self, track_id: int, frame_h: int, frame_w: int | None = None) -> dict[str, bool]:
        """Flag strange behaviour from the last few seconds of history."""
        flags = {k: False for k in BEHAVIOUR}
        t = self.tracks.get(track_id)
        if t is None or len(t.hist) < MIN_HISTORY:
            return flags
        pts = np.array(t.hist, dtype=np.float32)
        steps = np.diff(pts, axis=0)
        speed = np.linalg.norm(steps, axis=1)
        mean_v = float(speed.mean()) + 1e-3
        size = float(np.median([max(w, h) for w, h in t.shape])) if t.shape else 50.0
        ang = np.unwrap(np.arctan2(steps[:, 1], steps[:, 0]))
        turns = np.abs(np.diff(ang))
        net = float(np.linalg.norm(pts[-1] - pts[0]))  # straight-line distance travelled
        path = float(speed.sum()) + 1e-3

        # Lethargic: hardly moves at all.
        if mean_v < 0.6:
            flags["lethargic"] = True

        # Erratic: big speed spikes and many sharp turns.
        if speed.max() > 8 * mean_v and (turns > 1.5).mean() > 0.3:  # stricter: healthy fish dart too
            flags["erratic"] = True

        # Whirling: keeps turning the same way, at least 2 full circles in the window.
        moving = speed[1:] > 1.0
        # (3 circles, not 2: normal turning around plants reached 2 on a healthy tank)
        if moving.sum() > 40 and abs(float(np.diff(ang)[moving].sum())) > 6 * np.pi:
            flags["whirling"] = True

        # Shimmying: wiggles in place, lots of direction changes but almost no net travel.
        if path > size and net < 0.3 * size and (turns > 2.0).mean() > 0.3:
            flags["shimmying"] = True

        # Bumping (poor vision): repeated sudden stops from full speed (hits glass / decor).
        stops = (speed[:-1] > 3 * mean_v) & (speed[1:] < 0.2 * mean_v)
        if stops.sum() >= 3:
            flags["bumping"] = True

        if len(t.shape) >= MIN_HISTORY:
            wh = np.array(t.shape, dtype=np.float32)
            aspect = wh[:, 0] / (wh[:, 1] + 1e-3)  # wide box = normal side view
            med = float(np.median(aspect))
            jumps = np.abs(np.diff(aspect)) / (med + 1e-3)
            # Flashing / rubbing: body suddenly flips on its side (box shape jumps)
            # together with a speed burst, several times.
            bursts = (jumps[1:] > 0.5) & (speed[1:] > 3 * mean_v)
            if bursts.sum() >= 2:
                flags["flashing"] = True
            # Tilted / head-standing: box mostly taller than wide while moving slowly.
            if (aspect < 0.8).mean() > 0.6 and mean_v < 2.0:
                flags["tilted"] = True

        rel_y = pts[:, 1].mean() / max(frame_h, 1)
        if rel_y < 0.12:
            flags["surface"] = True
        if rel_y > 0.9 and mean_v < 1.5:
            flags["bottom"] = True

        # Glass surfing: stays near a side wall and keeps going up and down.
        if frame_w:
            rel_x = pts[:, 0] / frame_w
            near_wall = ((rel_x < 0.08) | (rel_x > 0.92)).mean() > 0.7
            vertical = np.abs(steps[:, 1]).sum() > 2 * np.abs(steps[:, 0]).sum()
            if near_wall and vertical and path > 2 * size:
                flags["glass_surfing"] = True
        return flags

    def forget(self, track_id: int) -> None:
        self.tracks.pop(track_id, None)
