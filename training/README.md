# training

`fish_doctor_training.ipynb` trains Fish Doctor's models on a **free Google Colab GPU**.
This laptop is too slow and short on memory to train.

## How to open it

1. Go to [colab.research.google.com](https://colab.research.google.com), then **File → Upload notebook** and pick `fish_doctor_training.ipynb`.
2. **Runtime → Change runtime type → T4 GPU**.
3. Upload your tank videos to Google Drive: `MyDrive/fish_doctor_training/videos/`.
4. Run the cells from top to bottom.

## What it trains

| Part | Model | Data | Time on T4 |
|---|---|---|---|
| A | Fish detector (YOLOv8n) | Frames from your videos, boxes drawn by YOLO-World (pseudo-labels) | ~30 min |
| B | Disease detector (YOLOv8n) | A labelled fish-disease dataset from Roboflow Universe | ~30-60 min |
| C | Species classifier (YOLOv8n-cls) | One folder of photos per species | ~10 min |

```mermaid
flowchart LR
    V[Your videos] --> F[Frames]
    F --> T[YOLO-World x teacher draws boxes]
    T --> H{Fix boxes in Roboflow?}
    H -- optional --> R[Corrected boxes]
    H -- skip --> S
    R --> S[Train YOLOv8n student]
    S --> M[fish_detector.pt]
    D[Roboflow disease dataset] --> DT[Train YOLOv8n] --> DM[fish_disease.pt]
    P[Species folders] --> PT[Train YOLOv8n-cls] --> PM[fish_species.pt]
```

## Concepts

- **Pseudo-labelling (teacher → student):** a big slow model labels the data, a small fast model learns from it.
- **Split by video:** validation frames come from videos the model never trained on, so the score is honest.
- **mAP50:** the detection score. Above ~0.8 is good for the fish detector.
- **Augmentation:** random colour shifts, flips and mosaics so the model works under different lights.

## After training

Copy the downloaded `.pt` files into `../models/`. `run.py` and `app.py` pick up
`models/fish_detector.pt` automatically. For the other two:

```bash
python run.py --video samples/fish.mp4 --disease-weights models/fish_disease.pt --species-weights models/fish_species.pt
```

The Roboflow API key is typed in when the cell runs and is never saved in the notebook.
Check each dataset's licence before using it in a public app.
