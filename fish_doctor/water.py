"""Water quality check on the whole frame (simple, camera dependent)."""
from __future__ import annotations

import cv2
import numpy as np


def check_water(frame: np.ndarray) -> tuple[str, str]:
    """Return (status, reason). status is 'good', 'cloudy' or 'green'."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharp = cv2.Laplacian(gray, cv2.CV_32F).var()  # low = blurry / murky
    b, g, r = [float(c.mean()) for c in cv2.split(frame)]
    if g > r * 1.25 and g > b * 1.15:
        return "green", "Green tint: possible algae (ignore if the tank has many plants)"
    if sharp < 15:
        return "cloudy", "Low sharpness: water may be cloudy"
    return "good", "Water looks clear"
