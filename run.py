"""Command line entry point.

Examples:
    python run.py --video samples/fish.mp4 --out output/result.mp4
    python run.py --camera 0
"""
from __future__ import annotations

import argparse
import os

import cv2

from fish_doctor import FishDoctor
from fish_doctor.detector import MotionDetector, OnnxFishDetector, WorldDetector, YoloDetector
from fish_doctor.disease import DiseaseModel
from fish_doctor.species import SpeciesClassifier

# Free pretrained fish detector, used automatically when present.
DEFAULT_ONNX = os.path.join(os.path.dirname(__file__), "models", "fish_yolo11n.onnx")
# Fish detector trained with training/fish_doctor_training.ipynb, used automatically when present.
TRAINED_PT = os.path.join(os.path.dirname(__file__), "models", "fish_detector.pt")
# The merged crop classifier (notebook Part E) wins over the older box detector when present.
_CLS = os.path.join(os.path.dirname(__file__), "models", "fish_disease_cls.pt")
TRAINED_DISEASE = _CLS if os.path.exists(_CLS) else os.path.join(os.path.dirname(__file__), "models", "fish_disease.pt")


def build(args) -> FishDoctor:
    """Create the pipeline from CLI args or environment variables."""
    trained = args.weights or os.getenv("FISH_MODEL") or (TRAINED_PT if os.path.exists(TRAINED_PT) else None)
    if args.detector == "auto":  # a trained fish model (Colab notebook) wins over zero-shot
        args.detector = "yolo" if trained else "world"
    if args.detector == "yolo":
        if not trained:
            raise SystemExit("No trained model: pass --weights or put models/fish_detector.pt in place.")
        detector = YoloDetector(trained)  # fast, trained on your own fish
        disease_w = args.disease_weights or os.getenv("FISH_DISEASE_MODEL") or (
            TRAINED_DISEASE if os.path.exists(TRAINED_DISEASE) else None)  # auto-use when present
        return FishDoctor(detector, SpeciesClassifier(args.species_weights or os.getenv("FISH_SPECIES_MODEL")),
                          DiseaseModel(disease_w))
    fish_w = args.weights or (DEFAULT_ONNX if os.path.exists(DEFAULT_ONNX) else None)
    if args.detector == "world":
        detector = WorldDetector()  # free zero-shot model, default
    elif args.detector == "motion" or not fish_w:
        detector = MotionDetector()
    elif fish_w.endswith(".onnx"):
        detector = OnnxFishDetector(fish_w)  # light: OpenCV only
    else:
        detector = YoloDetector(fish_w)  # needs ultralytics + PyTorch
    species = SpeciesClassifier(args.species_weights or os.getenv("FISH_SPECIES_MODEL"))
    disease = DiseaseModel(args.disease_weights or os.getenv("FISH_DISEASE_MODEL"))
    return FishDoctor(detector, species, disease)


def main():
    p = argparse.ArgumentParser(description="Fish Doctor")
    p.add_argument("--video", help="path to a video file")
    p.add_argument("--camera", type=int, help="camera index for live mode, e.g. 0")
    p.add_argument("--out", default="output/result.mp4", help="annotated video path (video mode)")
    p.add_argument("--weights", help="YOLO fish detector weights")
    p.add_argument("--species-weights", help="YOLO classification weights for species")
    p.add_argument("--disease-weights", help="YOLO detection weights for diseases")
    p.add_argument("--detector", choices=["auto", "yolo", "world", "onnx", "motion"], default="auto",
                   help="auto = trained model if found, else world; yolo = trained .pt (fastest); "
                        "world = free YOLO-World; onnx = light grayscale model; motion = no model")
    p.add_argument("--step", type=int, default=1, help="process every Nth frame (2 = half the frames)")
    p.add_argument("--max-frames", type=int, default=0, help="stop after this many processed frames (0 = all)")
    args = p.parse_args()
    if args.video is None and args.camera is None:
        p.error("give --video or --camera")

    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    doctor = build(args)
    writer = None
    live = args.video is None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not live else 0
    fails = 0
    while True:
        for _ in range(args.step - 1):  # skip frames to save time and memory
            cap.grab()
        ok, frame = cap.read()
        if not ok:
            # A single bad decode (e.g. low memory) should not end the whole video.
            fails += 1
            pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            if live or fails > 20 or (total and pos >= total - 1):
                break
            continue
        fails = 0
        if args.max_frames and doctor.frame_no >= args.max_frames:
            break
        out, _ = doctor.process(frame)
        if live:
            cv2.imshow("Fish Doctor (press q to quit)", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        else:
            if writer is None:
                os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
                h, w = out.shape[:2]
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                                         (cap.get(cv2.CAP_PROP_FPS) or 25) / args.step, (w, h))
            writer.write(out)
    cap.release()
    if writer:
        writer.release()
        print("Saved:", args.out)
    for row in doctor.report():
        print(row)


if __name__ == "__main__":
    main()
