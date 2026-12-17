"""Evaluate a YOLO model on a held-out split and save the numbers.

Run only when you have a data.yaml. Nothing here is tuned on the test split.

    python scripts/evaluate.py --weights models/fish_detector.pt --data path/to/data.yaml --split test

Output: results/eval_<weights-name>_<split>.json
For a detector, the scores are mAP against whatever labels data.yaml points to.
The fish detector was trained on YOLO-World pseudo-labels, so its scores measure
agreement with that teacher, not with human boxes.
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import yaml


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="path to a .pt file")
    p.add_argument("--data", required=True, help="path to data.yaml")
    p.add_argument("--split", default="test", choices=["val", "test"], help="never use train")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.001, help="low conf is standard for mAP")
    p.add_argument("--out-dir", default="results")
    args = p.parse_args()

    data_path = Path(args.data)
    if not data_path.is_file():
        raise SystemExit(f"data.yaml not found: {data_path}")
    cfg = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    if args.split not in cfg:
        raise SystemExit(f"data.yaml has no '{args.split}' key. Keys: {sorted(cfg)}")

    from ultralytics import YOLO  # imported late: heavy

    model = YOLO(args.weights)
    m = model.val(data=str(data_path), split=args.split, imgsz=args.imgsz, conf=args.conf,
                  plots=False, verbose=False)

    result: dict = {
        "weights": args.weights,
        "data": str(data_path),
        "split": args.split,
        "imgsz": args.imgsz,
        "task": model.task,
        "class_names": model.names,
        "num_images": getattr(m, "seen", None),
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
    }
    if model.task == "detect":
        result["precision"] = float(m.box.mp)
        result["recall"] = float(m.box.mr)
        result["mAP50"] = float(m.box.map50)
        result["mAP50_95"] = float(m.box.map)
        pairs = zip(m.box.ap_class_index, m.box.ap50, strict=True)
        result["per_class_mAP50"] = {model.names[int(c)]: float(v) for c, v in pairs}
    elif model.task == "classify":
        result["top1"] = float(m.top1)
        result["top5"] = float(m.top5)
    else:
        raise SystemExit(f"Unsupported task: {model.task}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"eval_{Path(args.weights).stem}_{args.split}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
