"""Drawing helpers: circles, labels, tick mark, predicted path and info panel."""
from __future__ import annotations

import cv2
import numpy as np

GREEN, RED, YELLOW, WHITE = (60, 200, 60), (50, 50, 230), (0, 210, 255), (255, 255, 255)
ORANGE = (0, 140, 255)  # BGR: strange movement seen while still checking


def draw_label(img, text, org, color):
    """Text with a filled background so it stays readable on any water colour."""
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    x, y = org
    cv2.rectangle(img, (x, y - h - 6), (x + w + 6, y + 2), color, -1)
    cv2.putText(img, text, (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def draw_tick(img, org, color=GREEN):
    """Draw a check mark with two lines (OpenCV fonts have no tick glyph)."""
    x, y = org
    cv2.line(img, (x, y), (x + 7, y + 8), color, 3, cv2.LINE_AA)
    cv2.line(img, (x + 7, y + 8), (x + 20, y - 8), color, 3, cv2.LINE_AA)


def draw_fish(img, box, color, lines, checked, points=(), predicted=None):
    """Circle around the fish, small circles on problem spots, label lines, tick."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    radius = max(x2 - x1, y2 - y1) // 2 + 8
    cv2.circle(img, (cx, cy), radius, color, 2, cv2.LINE_AA)
    for px, py in points:  # problem spots, given in crop coordinates
        cv2.circle(img, (x1 + px, y1 + py), 8, RED, 2, cv2.LINE_AA)
    if predicted is not None:  # where the fish is expected to go next
        cv2.arrowedLine(img, (cx, cy), predicted, YELLOW, 2, cv2.LINE_AA, tipLength=0.3)
    # Labels go above the circle; if that is off-screen or under the info panel,
    # put them below the circle, always kept inside the image.
    img_h, img_w = img.shape[:2]
    n = len(lines)
    x = min(max(cx - radius, 0), max(img_w - 260, 0))
    y = cy - radius - 4
    if y - 18 * (n - 1) < 110:
        y = min(cy + radius + 18 * n, img_h - 4)
    y = max(y, 18 * n)
    for i, text in enumerate(lines):
        draw_label(img, text, (x, y - 18 * (n - 1 - i)), color)
    if checked:
        draw_tick(img, (max(x - 26, 0), y - 18 * (n - 1)))


def draw_panel(img, water, n_total, n_checked, n_sick):
    """Top-left summary box: water status and fish counters."""
    status, reason = water
    color = GREEN if status == "good" else RED
    rows = [f"Water: {reason}", f"Fish seen: {n_total}", f"Checked: {n_checked}", f"Needs attention: {n_sick}"]
    width = max(cv2.getTextSize(r, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] for r in rows) + 18
    cv2.rectangle(img, (6, 6), (max(330, width), 12 + 22 * len(rows)), (30, 30, 30), -1)
    for i, r in enumerate(rows):
        cv2.putText(img, r, (12, 26 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    color if i == 0 else WHITE, 1, cv2.LINE_AA)
