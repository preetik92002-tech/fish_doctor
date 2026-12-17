"""Export one YOLO .pt model to ONNX (FP32). Run one model at a time (low RAM).

    python scripts/export_onnx.py --weights models/fish_detector.pt

Ultralytics writes the .onnx next to the .pt; it is then moved to exports/,
which is git-ignored.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--out-dir", default="exports")
    args = p.parse_args()

    from ultralytics import YOLO

    src = Path(args.weights)
    exported = Path(YOLO(str(src)).export(format="onnx", imgsz=args.imgsz, dynamic=False,
                                          simplify=True, half=False))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{src.stem}.onnx"
    shutil.move(str(exported), dest)
    print(f"saved {dest} ({dest.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
