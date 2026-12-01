# fish_doctor (core package)

| File | Job |
|---|---|
| `detector.py` | Finds and tracks fish. `MotionDetector` needs no weights. `YoloDetector` needs fish weights. |
| `species.py` | Names the species (YOLO classification weights). |
| `species_db.py` | 36-species knowledge base: prompts, natural patterns, normal habits, ideal temp/pH, common diseases. |
| `health.py` | Colour checks: white spots, red patches, fungus patch, dark patches, pale colour. |
| `disease.py` | Optional trained disease detector (12 diseases). |
| `motion.py` | Kalman filter that predicts the next position, plus behaviour flags. |
| `water.py` | Green or cloudy water check on the whole frame. |
| `annotate.py` | Draws circles, labels, tick mark, arrows and the info panel. |
| `pipeline.py` | `FishDoctor` class that ties everything together. |

## Per-frame flow

```mermaid
flowchart TD
    F[Frame] --> D[detector.detect]
    D --> U[Find or create fish id]
    U --> S{Checked already?}
    S -- Yes --> N[Draw tick only]
    S -- No --> A[species + health + disease + behaviour]
    A --> B{Left and right side seen?}
    B -- Yes --> V[Save verdict, set checked]
    B -- No --> P[Show progress]
    V --> N
    P --> N
```

## Side detection

A fish swimming left shows its left side to the camera, and the same for right.
The direction of movement is counted per fish until both sides have enough frames.

## Re-identification

When a fish leaves and returns, a colour histogram is compared with checked fish.
A correlation above `0.9` re-uses the old id, so the tick stays.
