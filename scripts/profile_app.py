"""Mimic app.py's video path (same models, width 640, Balanced = 8 fps) without Streamlit.

Measures wall time, processed frames and peak process memory. Writes results/app_profile_local.json.
"""
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone

import psutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
proc = psutil.Process()
ram_free_start = psutil.virtual_memory().available
t_start = time.perf_counter()

import cv2  # noqa: E402

from fish_doctor import FishDoctor  # noqa: E402
from fish_doctor.detector import YoloDetector  # noqa: E402
from fish_doctor.disease import DiseaseModel  # noqa: E402
from fish_doctor.species import SpeciesClassifier  # noqa: E402

det = YoloDetector("models/fish_detector.pt")
det.warmup()
dis = DiseaseModel("models/fish_disease.pt")
t_loaded = time.perf_counter()
mem_after_load = proc.memory_info().rss

clip = "samples/demo.mp4"
cap = cv2.VideoCapture(clip)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
target = 8  # app.py SPEED["Balanced"]
step = max(int(round(fps / target)), 1)
if hasattr(det, "reset"):
    det.reset()
doc = FishDoctor(det, SpeciesClassifier(None), dis, max_width=640)

frame_times, pos, n, peak = [], 0, 0, mem_after_load
os.makedirs("output", exist_ok=True)  # git-ignored
writer = cv2.VideoWriter(os.path.join("output", "demo_profile.mp4"),
                         cv2.VideoWriter_fourcc(*"mp4v"), fps / step, (640, 360))
t0 = time.perf_counter()
while pos < total:
    for _ in range(step - 1):
        cap.grab()
    ok, frame = cap.read()
    pos += step
    if not ok:
        continue
    t = time.perf_counter()
    out, _ = doc.process(frame)
    frame_times.append(time.perf_counter() - t)
    writer.write(cv2.resize(out, (640, 360)))  # demo.mp4 is 16:9, so 640x360 keeps the shape
    n += 1
    peak = max(peak, proc.memory_info().rss)
writer.release()
cap.release()
t_end = time.perf_counter()

mi = proc.memory_info()
rows = doc.report()
ft = sorted(frame_times)
res = {
    "what": "app.py video path replica (no Streamlit UI), YoloDetector + fish_disease.pt, width 640, 8 fps sampling",
    "clip": clip,
    "clip_seconds": round(total / fps, 2),
    "clip_frames": total,
    "frame_step": step,
    "processed_frames": n,
    "model_load_s": round(t_loaded - t_start, 2),
    "processing_s": round(t_end - t0, 2),
    "frame_p50_ms": round(ft[len(ft) // 2] * 1000, 1) if ft else None,
    "frame_p95_ms": round(ft[int(len(ft) * 0.95) - 1] * 1000, 1) if ft else None,
    "rss_after_load_mb": round(mem_after_load / 1e6, 1),
    "rss_peak_sampled_mb": round(peak / 1e6, 1),
    "peak_working_set_mb_os": round(getattr(mi, "peak_wset", 0) / 1e6, 1) or None,
    # Working set shrinks when Windows is short of RAM (pages go to disk). Private bytes,
    # including peak pagefile use, count those pages too, so they are the safer number for sizing a host.
    "private_mb_end": round(getattr(mi, "private", 0) / 1e6, 1) or None,
    "peak_pagefile_mb_os": round(getattr(mi, "peak_pagefile", 0) / 1e6, 1) or None,
    "ram_free_gb_at_start": round(ram_free_start / 1e9, 2),
    "fish_rows": len(rows),
    "fish_checked": sum(r["checked"] for r in rows),
    "fish_flagged": sum(bool(r["issues"]) for r in rows),
    "reid_merges": doc.reid_merges,
    "ram_free_gb_at_end": round(psutil.virtual_memory().available / 1e9, 2),
    "cpu": platform.processor(),
    "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
os.makedirs("results", exist_ok=True)
with open("results/app_profile_local.json", "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))
