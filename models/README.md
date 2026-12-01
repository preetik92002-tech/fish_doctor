# models

Place trained YOLO weights (`.pt`) here. Nothing is committed by default.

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
