# 🐟 Fish Doctor

Fish Doctor watches an aquarium video (or a live camera) and, for every fish:

- finds and follows it,
- names the species,
- checks health (disease colours, optional trained disease model, odd behaviour),
- looks at **both sides** of the body before giving a verdict,
- draws a circle around the fish (red circles on problem spots),
- predicts where it will swim next (yellow arrow),
- puts a **tick** on fish already checked, so they are never re-checked,
- reports water problems (green or cloudy water).

## How it works

```mermaid
flowchart LR
    A[Video file or live camera] --> B[Detector + tracker]
    B --> C{Seen before?}
    C -- "Yes, already checked" --> T[Show tick + saved verdict]
    C -- No --> D[Species model]
    D --> E[Health checks]
    E --> F[Motion + behaviour]
    F --> G{Both sides seen?}
    G -- No --> E
    G -- Yes --> H[Final verdict + tick]
    B --> W[Water check]
    H --> O[Annotated video + report]
    T --> O
    W --> O
```

## Quick start

```bash
pip install -r requirements.txt
python run.py --video samples/fish.mp4 --out output/result.mp4   # video file
python run.py --camera 0                                         # live camera, press q to quit
streamlit run app.py                                             # web app
```

Without any trained weights the app still runs: a motion detector finds fish and
simple colour checks look for problems. For real species and disease accuracy,
add trained weights (see [models/README.md](models/README.md)).

## Project layout

| Path | Purpose |
|---|---|
| `app.py` | Streamlit web app (upload or live camera) |
| `run.py` | Command line tool |
| `fish_doctor/` | Core code, see its [README](fish_doctor/README.md) |
| `models/` | Put trained weights here, see its [README](models/README.md) |
| `samples/` | Put test videos here |
| `docs/` | Design notes and flowcharts, see its [README](docs/README.md) |

## Status and limits

Prototype. Colour checks give false alarms (for example orange goldfish may look
"red"). Cloudy eye, blinking and fin rot need a trained model. Do not use this as a
replacement for a vet or a water test kit.

## Roadmap

1. Train a fish detector, species model and disease model.
2. Add screenshots and a demo GIF to `docs/images/`.
3. Deploy (Docker + a cloud host).
