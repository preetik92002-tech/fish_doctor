"""Measure model size and CPU latency, PyTorch vs ONNX Runtime, for ONE model.

    python scripts/benchmark.py --name fish_detector --pt models/fish_detector.pt --onnx exports/fish_detector.onnx

Results are merged into results/benchmark.json (one entry per model name), together
with hardware details. Latency is the pure model forward pass on one fixed random
image tensor (no pre/post-processing, no NMS), batch size 1, CPU only.
Accuracy of the ONNX file is NOT MEASURED here: it needs a data.yaml.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def ram_gb() -> tuple[float | None, float | None]:
    """(total, free) physical RAM in GB, or (None, None) if it cannot be read."""
    try:
        if os.name == "nt":
            import ctypes

            class MemStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            s = MemStatus()
            s.dwLength = ctypes.sizeof(MemStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            total, free = s.ullTotalPhys, s.ullAvailPhys
        else:
            page = os.sysconf("SC_PAGE_SIZE")
            total = os.sysconf("SC_PHYS_PAGES") * page
            free = os.sysconf("SC_AVPHYS_PAGES") * page
        return round(total / 1e9, 2), round(free / 1e9, 2)
    except Exception:  # noqa: BLE001
        return None, None


def hardware() -> dict:
    import onnxruntime
    import torch

    cpu = platform.processor()
    try:  # friendlier CPU name on Windows
        import subprocess

        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        cpu = out or cpu
    except Exception:  # noqa: BLE001
        pass
    return {
        "cpu": cpu,
        "logical_cores": os.cpu_count(),
        "ram_total_gb": ram_gb()[0],
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "onnxruntime": onnxruntime.__version__,
        "ort_providers": ["CPUExecutionProvider"],
    }


def stats(times_s: list[float]) -> dict:
    ms = np.array(times_s) * 1000.0
    return {
        "p50_ms": round(float(np.percentile(ms, 50)), 2),
        "p95_ms": round(float(np.percentile(ms, 95)), 2),
        "mean_ms": round(float(ms.mean()), 2),
        "runs": int(len(ms)),
    }


def bench_torch(pt: str, imgsz: int, warmup: int, runs: int) -> dict:
    import torch
    from ultralytics import YOLO

    net = YOLO(pt).model.eval().float().cpu()
    x = torch.rand(1, 3, imgsz, imgsz)
    times = []
    with torch.inference_mode():
        for _ in range(warmup):
            net(x)
        for _ in range(runs):
            t = time.perf_counter()
            net(x)
            times.append(time.perf_counter() - t)
    return stats(times)


def bench_onnx(onnx_path: str, imgsz: int, warmup: int, runs: int) -> dict:
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    times = []
    for _ in range(warmup):
        sess.run(None, {name: x})
    for _ in range(runs):
        t = time.perf_counter()
        sess.run(None, {name: x})
        times.append(time.perf_counter() - t)
    return stats(times)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--pt", required=True)
    p.add_argument("--onnx", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--out", default="results/benchmark.json")
    args = p.parse_args()

    np.random.seed(0)
    entry = {
        "imgsz": args.imgsz,
        "batch": 1,
        # Free RAM is per run: a run that starts short of RAM swaps and reads slow.
        "ram_free_gb_at_start": ram_gb()[1],
        "warmup_runs": args.warmup,
        "timed_runs": args.runs,
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "size_mb": {
            "pytorch_pt": round(Path(args.pt).stat().st_size / 1e6, 2),
            "onnx_fp32": round(Path(args.onnx).stat().st_size / 1e6, 2),
        },
        "latency_cpu": {
            "pytorch": bench_torch(args.pt, args.imgsz, args.warmup, args.runs),
            "onnxruntime": bench_onnx(args.onnx, args.imgsz, args.warmup, args.runs),
        },
        "accuracy_onnx_vs_pytorch": "NOT MEASURED (needs data.yaml)",
        "int8": "NOT MEASURED (deferred)",
        "note": "forward pass only, random input, no pre/post-processing",
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"models": {}}
    doc["hardware"] = hardware()
    doc["models"][args.name] = entry
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(json.dumps({args.name: entry}, indent=2))


if __name__ == "__main__":
    main()
