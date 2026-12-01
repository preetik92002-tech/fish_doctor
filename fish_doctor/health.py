"""Per-frame health checks on one fish crop (colour heuristics, prototype level).

Each check returns a score and optional problem points (x, y in crop pixels)
so the annotator can draw small circles on the exact spot.
Eye cloudiness, blinking and fin rot need a trained model: see models/README.md.
"""
from __future__ import annotations

import cv2
import numpy as np

CHECKS = {
    "white_spots": "White spots (possible Ich)",
    "red_patches": "Red patches (possible injury / ulcer)",
    "pale_color": "Pale or dull colour (possible stress)",
    "fungus_patch": "Large white-grey patch (possible fungus / columnaris)",
    "black_patches": "Dark patches (possible ammonia burn / black spot)",
}


def analyze(crop: np.ndarray) -> tuple[dict[str, bool], list[tuple[int, int]]]:
    """Return ({check: flagged}, problem_points) for one crop."""
    flags = {k: False for k in CHECKS}
    points: list[tuple[int, int]] = []
    if crop is None or crop.size == 0 or min(crop.shape[:2]) < 20:
        return flags, points

    scale = 128 / crop.shape[1]
    small = cv2.resize(crop, None, fx=scale, fy=scale)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # White spots: many tiny, very bright, low-saturation blobs.
    white = ((v > 225) & (s < 35)).astype(np.uint8) * 255
    n, _, stats, cent = cv2.connectedComponentsWithStats(white)
    spots = [i for i in range(1, n) if 2 <= stats[i, cv2.CC_STAT_AREA] <= 40]
    if len(spots) >= 5:
        flags["white_spots"] = True
        points += [(int(cent[i][0] / scale), int(cent[i][1] / scale)) for i in spots[:8]]

    # Red patches: strongly red area covering a noticeable share of the body.
    red = (((h < 8) | (h > 172)) & (s > 150) & (v > 100)).astype(np.uint8) * 255
    if red.mean() / 255 > 0.05:
        flags["red_patches"] = True
        m = cv2.moments(red, binaryImage=True)
        if m["m00"] > 0:
            points.append((int(m["m10"] / m["m00"] / scale), int(m["m01"] / m["m00"] / scale)))

    # Fungus: one big grey-white patch (not tiny dots).
    grey = ((v > 170) & (s < 50)).astype(np.uint8) * 255
    n2, _, st2, ce2 = cv2.connectedComponentsWithStats(grey)
    for i in range(1, n2):
        if st2[i, cv2.CC_STAT_AREA] > 0.04 * small.shape[0] * small.shape[1]:
            flags["fungus_patch"] = True
            points.append((int(ce2[i][0] / scale), int(ce2[i][1] / scale)))
            break

    # Dark patches: dark blobs covering part of the body.
    dark = (v < 45).astype(np.uint8) * 255
    if 0.03 < dark.mean() / 255 < 0.35:
        flags["black_patches"] = True

    # Pale colour: very low average saturation.
    if s.mean() < 35:
        flags["pale_color"] = True

    return flags, points
