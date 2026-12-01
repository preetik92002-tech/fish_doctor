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
from fish_doctor.detector import MotionDetector, YoloDetector
from fish_doctor.disease import DiseaseModel
from fish_doctor.species import SpeciesClassifier


def build(args) -> FishDoctor:
    """Create the pipeline from CLI args or environment variables."""
    fish_w = args.weights or os.getenv("FISH_MODEL")
    detector = YoloDetector(fish_w) if fish_w else MotionDetector()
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
    args = p.parse_args()
    if args.video is None and args.camera is None:
        p.error("give --video or --camera")

    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    doctor = build(args)
    writer = None
    live = args.video is None
    while True:
        ok, frame = cap.read()
        if not ok:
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
                                         cap.get(cv2.CAP_PROP_FPS) or 25, (w, h))
            writer.write(out)
    cap.release()
    if writer:
        writer.release()
        print("Saved:", args.out)
    for row in doctor.report():
        print(row)


if __name__ == "__main__":
    main()
