# models

Place trained YOLO weights (`.pt`) here. Nothing is committed by default.

## Free models (no training)

| File | Detector flag | Result on our aquarium video |
|---|---|---|
| `yolov8s-worldv2.pt` (YOLO-World v2, zero-shot) | `--detector world` (default) | Works. Finds most fish, conf 0.1 to 0.6. |
| `fish_yolo11n.onnx` (akridge, grayscale ocean fish) | `--detector onnx` | Fails. Max score 0.05, trained on dark ocean video. |
| `yolov8n-oiv7.pt` (Open Images, class Fish) | not wired | Fails. Saw only plants. |
| none | `--detector motion` | Fails. Moving plants become "fish". |

YOLO-World also downloads a CLIP text model (~340 MB) on first run.
Prompts live in `WorldDetector.PROMPTS` in `fish_doctor/detector.py`.

| Model | Type | Env variable | Used for |
|---|---|---|---|
| Fish detector | YOLO detect, class `fish` | `FISH_MODEL` | Finding and tracking fish |
| Species | YOLO classify | `FISH_SPECIES_MODEL` | Species name |
| Disease | YOLO detect | `FISH_DISEASE_MODEL` | Disease circles |

## Disease classes

Ich (white spot), Velvet, Fin rot, Fungus (cotton wool), Columnaris,
Dropsy (swollen body), Popeye, Cloudy eye, Ulcer / open wound, Gill disease,
Parasites / lice, Bacterial infection.

## Training steps

1. Collect labelled images (public fish-disease datasets on Roboflow or Kaggle, or your own photos).
2. Train: `yolo detect train data=data.yaml model=yolov8n.pt epochs=50 imgsz=640`
3. Copy `runs/detect/train/weights/best.pt` here.
4. Run: `python run.py --video samples/fish.mp4 --disease-weights models/disease.pt`

Check each dataset licence before use.
