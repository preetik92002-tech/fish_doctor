<div align="center">

# 🐟 Fish Doctor

**An AI that watches an aquarium video, finds every fish, follows it, and flags signs of disease or strange behaviour.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8n-111F68)
![ByteTrack](https://img.shields.io/badge/Tracking-ByteTrack-1f9bd6)
![ONNX](https://img.shields.io/badge/Export-ONNX-005CED?logo=onnx&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-14%20tests-0A9EDC?logo=pytest&logoColor=white)
![Status](https://img.shields.io/badge/status-prototype-f5a524)

<img src="docs/images/10_demo_tracking.gif" alt="Fish Doctor tracking fish live in a community tank" width="720">

*Real output on `samples/demo.mp4`: each fish gets an ID, a circle, a both-sides counter
(`Left x/10  Right y/10`) and a yellow arrow for where it will swim next.*

</div>

> ⚠️ **Fish Doctor is a helper, not a vet.** It can miss problems and raise false alarms.
> It is not a substitute for a veterinary diagnosis.

---

## Contents

- [What it does](#-what-it-does)
- [Gallery](#-gallery)
- [Results](#-results)
- [How it works](#-how-it-works)
- [Quick start](#-quick-start)
- [Project layout](#-project-layout)
- [Engineering highlights](#-engineering-highlights)
- [Limitations](#-limitations)
- [Build story](#-build-story)

---

## ✨ What it does

| | Feature | How |
|---|---|---|
| 🔍 | **Finds every fish** | YOLOv8n detector trained on our own tank frames |
| 🧭 | **Follows each fish** | ByteTrack, tuned for fish hiding behind plants |
| 🪪 | **One fish, one patient file** | Re-identification by position + colour histogram |
| ↔️ | **Checks both sides** | Swimming direction tells which side faces the camera |
| 🩺 | **Disease model** | 7-class YOLOv8n detector (6 diseases + healthy) |
| 🎨 | **Colour rules** | White spots, red patches, grey patches, dark patches, pale colour |
| 🌀 | **10 behaviour rules** | Flashing, spinning, bumping, gasping, lethargy and more |
| 🐠 | **Species-aware** | Natural stripes or bottom-dwelling are not called disease |
| 💧 | **Water hints** | Green tint and cloudiness |
| 📋 | **Owner-friendly output** | Fish cards, care steps, annotated video and CSV report |

The web app has four tabs: **🎥 Video**, **🖼 Photo**, **📷 Camera** and **🩺 Symptom checker**.

---

## 📸 Gallery

All images are real Fish Doctor output. Nothing is drawn by hand.

<table>
<tr>
<td width="50%"><img src="docs/images/11_demo_frame.jpg" alt="Annotated frame with fish IDs and side counters"></td>
<td width="50%"><img src="docs/images/09_trained_model.jpg" alt="Trained detector finding angelfish and discus"></td>
</tr>
<tr>
<td><b>Live check.</b> Yellow = still checking, green = checked healthy. The top panel shows
fish seen, fish checked and the water hint.</td>
<td><b>Trained detector.</b> It finds the large angelfish and discus that the zero-shot
YOLO-World detector missed.</td>
</tr>
<tr>
<td><img src="docs/images/08_fin_rot_found.jpg" alt="Betta photo flagged for possible fin rot"></td>
<td><img src="docs/images/05_species_aware.jpg" alt="Species-aware check ignoring natural stripes"></td>
</tr>
<tr>
<td><b>Photo check.</b> A betta with fin rot flagged by the CLIP zero-shot screen
(YOLO-World mode). Photo: Dizzy Respect,
<a href="https://commons.wikimedia.org/wiki/File:Fin_Rot_on_Betta_Fish.jpg">Wikimedia Commons</a>, CC BY-SA 4.0.</td>
<td><b>Species-aware.</b> A discus's natural stripes are no longer called "dark patches".</td>
</tr>
</table>

---

## 📊 Results

All model scores are **validation** scores. Ultralytics saved them inside each checkpoint at the
end of training, and they were read back with `torch.load(...)["train_metrics"]`.
**No test-set evaluation exists yet.**

### Models

| Model | Task | Params | mAP@50 | mAP@50-95 | Precision | Recall | Source |
|---|---|---|---|---|---|---|---|
| Fish detector (YOLOv8n) | 1 class: fish | 3.14M | **0.845** | 0.536 | 0.881 | 0.786 | `models/fish_detector.pt` |
| Disease detector (YOLOv8n) | 7 classes | 3.14M | **0.589** | 0.395 | 0.785 | 0.523 | `models/fish_disease.pt` |
| Species classifier (YOLOv8n-cls) | 2 classes | 1.44M | top-1 accuracy **0.50** (chance level, not used) | | | | `models/fish_species.pt` |

> The fish detector was trained and validated on boxes drawn by YOLO-World (pseudo-labels).
> Its scores measure agreement with YOLO-World, not with human-drawn boxes.

### Disease classes

| Code | Meaning | Used as |
|---|---|---|
| `BDA` | Bacterial disease (Aeromoniasis) | Disease |
| `BGD` | Bacterial gill disease | Disease |
| `BRD` | Bacterial red disease | Disease |
| `FDS` | Fungal disease (Saprolegniasis) | Disease |
| `HF` | Healthy fish | **Healthy**, never reported as a finding |
| `PD` | Parasitic disease | Disease |
| `WTD` | White tail disease | Disease |

### Speed on a laptop CPU (preliminary)

Measured on an AMD Ryzen 5 5500U (6 cores, 12 threads), batch 1, model forward pass only,
100 timed runs after 10 warm-up runs. Source: `results/benchmark.json`.

| Model | Input | PyTorch p50 / p95 | ONNX Runtime p50 / p95 | Free RAM at start |
|---|---|---|---|---|
| Fish detector | 640 px | 408.33 / 1913.42 ms | 187.09 / 358.58 ms | 0.05 GB |
| Disease detector | 800 px | 271.46 / 570.34 ms | 164.61 / 305.07 ms | 0.75 GB |

> ⚠️ These runs had very little free RAM, so the numbers are noisy and slower than normal.
> They will be re-measured on a machine with free memory. The ONNX files are about twice as
> large (12.77 / 12.87 MB vs 6.48 / 6.54 MB) because the `.pt` checkpoints store fp16 weights
> and the ONNX export stores fp32.

### Not measured yet

Test-set scores, per-class precision/recall, F1, ROC-AUC, calibration, tracking scores
(MOTA, IDF1) and live-site speed. They need the labelled datasets, which are not in this repository.

---

## 🧠 How it works

```mermaid
flowchart LR
    A[Video / photo / camera] --> R[Resize long side to 640 px]
    R --> D[YOLOv8n fish detector]
    D --> T[ByteTrack]
    T --> I[Re-ID: one patient file per fish]
    I --> C{Already checked?}
    C -- yes --> K[Keep verdict + tick]
    C -- no --> H[Colour rules]
    C -- no --> B[Behaviour rules<br/>Kalman + track history]
    C -- no --> M[Disease model<br/>batched, capped]
    H --> V{Both sides seen?}
    B --> V
    M --> V
    V -- yes --> O[Verdict + care steps]
    V -- no --> P[Show progress]
    O --> U[Cards, video, CSV]
    K --> U
```

| Step | File | Detail |
|---|---|---|
| Detect | `fish_doctor/detector.py` | `YoloDetector`, conf 0.35, 640 px |
| Track | `fish_doctor/fish_tracker.yaml` | ByteTrack, keeps a lost fish 90 frames |
| Re-identify | `fish_doctor/pipeline.py` `_uid_for()` | Lost ≤ 75 frames, close by, colour correlation > 0.6 |
| Health rules | `fish_doctor/health.py` | HSV colour checks, flagged if seen in > 40% of frames |
| Behaviour | `fish_doctor/motion.py` | Kalman filter + 90-frame history, 10 rules |
| Disease | `fish_doctor/disease.py` | Every 5th frame, ≤ 6 per fish, ≤ 3 crops per frame, 2 hits needed |
| Verdict | `fish_doctor/pipeline.py` `_verdict()` | Drops what is normal for the species (`species_db.py`) |
| App | `app.py` | Streamlit, models cached once for all visitors |

---

## 🚀 Quick start

```bash
git clone https://github.com/preetik92002-tech/fish_doctor.git
cd fish_doctor
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Web app
streamlit run app.py

# Command line, on the 12 s sample clip
python run.py --video samples/demo.mp4 --out output/result.mp4
```

Developer tools:

```bash
pip install -r requirements-dev.txt
ruff check fish_doctor scripts tests
pytest -q

# Evaluate on a held-out split (needs a data.yaml)
python scripts/evaluate.py --weights models/fish_detector.pt --data path/to/data.yaml --split test

# Export to ONNX and benchmark CPU latency
python scripts/export_onnx.py --weights models/fish_detector.pt
python scripts/benchmark.py --name fish_detector --pt models/fish_detector.pt --onnx exports/fish_detector.onnx
```

`samples/demo.mp4` is a 12 s, 960×540, 2.56 MB clip cut from the original test video.

---

## 🗂 Project layout

| Path | Purpose |
|---|---|
| `app.py` | Streamlit web app (video, photo, camera, symptom checker) |
| `run.py` | Command line tool (video file or live camera) |
| `fish_doctor/pipeline.py` | `FishDoctor`: ties detection, tracking, re-ID and checks together |
| `fish_doctor/detector.py` | YOLO, YOLO-World, ONNX and motion detectors |
| `fish_doctor/disease.py` | Disease model wrapper (detector or crop classifier) |
| `fish_doctor/health.py` | HSV colour rules |
| `fish_doctor/motion.py` | Kalman prediction and behaviour rules |
| `fish_doctor/species_db.py` | What is normal per species, ideal water, common diseases |
| `fish_doctor/advice.py` | Plain-language care steps and disclaimer |
| `scripts/` | `evaluate.py`, `export_onnx.py`, `benchmark.py`, `profile_app.py` |
| `tests/` | pytest unit tests (no model weights needed) |
| `models/` | Trained weights, see [models/README.md](models/README.md) |
| `training/` | Colab training notebook, see [training/README.md](training/README.md) |
| `results/` | Measured numbers (`benchmark.json`, `app_profile_local.json`) |
| `docs/images/` | Screenshots used in this README |

---

## 🛠 Engineering highlights

- **Time-based frame sampling.** The app checks a set number of frames per second, and
  `cap.grab()` skips frames without decoding them.
- **Bounded model cost.** The disease model runs in one batched call, every 5th frame, at most
  6 times per fish and 3 crops per frame. Fish with a verdict are not analysed again.
- **Votes over time.** One frame can lie (glare, reflections). A colour flag needs > 40% of
  frames, short behaviours 15%, habits 50%.
- **Species-aware rules** cut false alarms from natural stripes and normal habits.
- **Re-identification** repairs tracker ID switches so the both-sides check can finish.
- **Reliability.** Models are cached and warmed up once, the tracker resets between videos,
  uploads are deleted after checking, and bad frame reads are retried.
- **Tooling.** ONNX export, a CPU latency benchmark that records hardware and free RAM,
  pinned requirements, ruff, pytest and a GitHub Actions workflow.

---

## ⚠️ Limitations

- **Pseudo-labels.** The detector's mAP is measured against YOLO-World boxes, not human labels.
- **Disease recall is 0.523** on validation: the model misses about half the sick fish it should find.
- **The species model is at chance level** (top-1 0.50 on 2 classes), so species often shows as "Unknown fish".
- **No test-set evaluation yet.** Every score above is a validation score.
- **Colour rules can be fooled** by natural patterns, glare and marks drawn on photos.
- **Speed numbers are preliminary** (low-RAM runs).
- **Not deployed yet.** The app runs locally; a public Streamlit Community Cloud deployment is planned.
- **Not a vet.** Always confirm with a water test kit and a fish health professional.

---

## 📖 Build story

The notes below tell how Fish Doctor was built: what was tried, what broke and how it was fixed.
They are the author's development log. Numbers in them come from one-off experiments and were
not re-measured for the Results section above.

### 1. The idea

Aquarium owners usually notice a sick fish too late. By the time white spots or
torn fins are obvious, the disease has often spread to the whole tank.

The goal of Fish Doctor:

| Goal | What the user sees |
|---|---|
| Find every fish | A circle around each fish |
| Name it | Species name above the circle |
| Check health | `HEALTHY` (green) or `NEEDS ATTENTION` (red) with the reason |
| Point at the problem | Small red circles on the exact spot (white spot, wound) |
| Look at both sides | A `Left x/10  Right y/10` counter while checking |
| Remember checked fish | A ✔ tick that stays, even if the fish swims away and returns |
| Watch the water | A warning when the water looks green or cloudy |
| Predict movement | A yellow arrow showing where the fish is going |

Two input modes were planned from day one:

- **Video mode:** upload a recorded video (used for prototyping).
- **Live mode:** a webcam or USB camera pointed at the tank.

---

### 2. The starting point: one 2-minute video

All testing used one real aquarium video: **1920×1080, 50 fps, 8925 frames (~3 min)**.

![Raw frame from the test video](docs/images/01_raw_frame.jpg)

*A raw frame: discus, angelfish, severums and small tetras, with tall plants swaying everywhere.*

This video is hard on purpose:

- **Tall plants move all the time.** Anything that "detects motion" will think the plants are fish.
- **Fish overlap** and hide behind wood and leaves.
- **Very different sizes:** big discus next to tiny tetras.
- **Natural stripes and dark bands** on discus and angelfish look a lot like disease patches to a simple colour check.

---

### 3. The big picture

Every frame goes through the same pipeline:

```mermaid
flowchart LR
    A[Video file or live camera] --> R[Resize to 960 px]
    R --> B[Detector: find fish]
    B --> T[Tracker: give each fish an id]
    T --> C{Already checked?}
    C -- Yes --> K[Show tick + saved verdict]
    C -- No --> S[Species guess]
    S --> H[Health checks]
    H --> M[Motion + behaviour]
    M --> G{Both sides seen?}
    G -- No --> P[Show progress]
    G -- Yes --> V[Save verdict + tick]
    R --> W[Water check]
    K --> O[Annotated frame]
    P --> O
    V --> O
    W --> O
```

Each box is one small Python file in `fish_doctor/`, so any part can be swapped
for a better model later without touching the rest.

---

### 4. Chapter 1: Finding the fish

**Concept: object detection.** A detector looks at an image and returns boxes
around the objects it knows, each with a confidence score from 0 to 1.

Finding a detector that actually sees fish in *this* video was the hardest part.
Four approaches were tried.

#### Attempt 1: Motion detection (no AI)

**Concept: background subtraction (MOG2).** The camera does not move, so the
algorithm learns what the "empty" tank looks like. Anything that differs from
that background is treated as a moving object.

**Problem:** the plants move too. In the first 7 frames it reported **75 "fish"**.
Most of them were leaves.

**Small fixes that helped but did not solve it:**

- Skip the first 40 frames so the background model can learn first (warm-up).
- Ignore tracks that live for fewer than 10 frames.

#### Attempt 2: A pretrained fish detector (YOLO11n, grayscale)

**Concept: transfer learning.** Use a model someone else already trained on fish.
We used the free `akridge/yolo11-fish-detector-grayscale` model from Hugging Face
and ran its ONNX file through OpenCV DNN, which needs no PyTorch.

**Problem:** **domain shift.** The model was trained on dark, grayscale *ocean*
camera footage. Our bright, colourful aquarium looks nothing like that.
Its best score on our frame was **0.05**, so it found nothing.

We also learned that YOLO expects **letterboxing**: the image is padded to a
square instead of stretched. Letterboxing raised the score a little (to 0.21),
but the model was still not usable.

#### Attempt 3: A general detector with a "Fish" class (YOLOv8n Open Images)

YOLOv8 trained on Google's Open Images dataset knows 601 classes, including
`Fish`, `Goldfish`, `Seahorse` and `Shark`.

![Open Images model sees no fish](docs/images/02_oiv7_no_fish.jpg)

*Open Images YOLOv8n: no fish boxes at all. Even at 5% confidence it only saw "Plant".*

**Problem:** the "Fish" photos in that dataset are mostly fish on plates, in
hands or from above. Side views of aquarium fish behind plants were too different.

#### Attempt 4: Zero-shot detection (YOLO-World) ✅

**Concept: open-vocabulary (zero-shot) detection.** YOLO-World is paired with a
**CLIP** text model, which links words and images. Instead of a fixed list of
classes, you type what you want to find, for example `"fish"`, `"angelfish"` or
`"discus"`. No training is needed.

![YOLO-World finds the fish](docs/images/03_yolo_world_detects.jpg)

*YOLO-World with the prompt "fish": 8 fish found in the same frame where the other models found none.*

This became the default detector. A bonus: because the prompts can be species
names, the detector also gives a **first species guess** for free.

| Detector | Needs training | Result on our video |
|---|---|---|
| Motion (MOG2) | No | ❌ Plants counted as fish |
| YOLO11n grayscale fish | No | ❌ Max score 0.05 |
| YOLOv8n Open Images | No | ❌ Only "Plant" |
| **YOLO-World v2** | **No** | ✅ **Finds most fish** |

---

### 5. Chapter 2: Following the fish (tracking)

**Concept: multi-object tracking.** A detector works on one frame at a time.
To say "this is fish #7, the same one as before", every detection must be
linked across frames.

- With YOLO-World we use Ultralytics' built-in tracker (`model.track(persist=True)`).
- For the motion and ONNX detectors we wrote a small **centroid tracker**: each
  new box is matched to the closest box from the last frame.

**Problem:** a fish that swims behind a plant disappears for a few frames and
then comes back with a *new* id.

**Fix:** keep a "lost" track alive for up to 10 frames (`max_missed`) before
forgetting it.

---

### 6. Chapter 3: Seeing both sides of the body

A disease can sit on only one side of a fish. A fair check must look at both sides.

**Concept: using motion direction as a cheap pose estimate.** A fish swimming
left shows its left side to the camera, and one swimming right shows its right
side. So we count frames per side from the direction of movement:

```mermaid
flowchart LR
    A[Position now] --> D{Moved left or right?}
    D -- Left --> L[Left side +1]
    D -- Right --> R[Right side +1]
    L --> Q{Left ≥ 10 and Right ≥ 10<br/>and ≥ 30 frames total?}
    R --> Q
    Q -- Yes --> V[Give the verdict]
    Q -- No --> C[Keep checking]
```

While checking, the label shows `Left 3/10  Right 7/10`, so the owner can see
the progress.

---

### 7. Chapter 4: The health check

Health is judged from three sources:

#### a) Colour checks (always on, no model)

**Concept: HSV colour space.** HSV splits a colour into *hue* (which colour),
*saturation* (how strong) and *value* (how bright). Disease signs are easier to
spot in HSV than in RGB.

| Check | Rule | Possible disease |
|---|---|---|
| White spots | ≥ 5 tiny, very bright, colourless dots | Ich (white spot disease) |
| Red patches | > 5% of the body strongly red | Injury, ulcer |
| Large grey-white patch | One big pale blob | Fungus, columnaris |
| Dark patches | 3–35% of the body very dark | Ammonia burn, black spot |
| Pale body | Very low average saturation | Stress |

**Concept: connected components.** To tell "many tiny dots" (Ich) apart from
"one big patch" (fungus), the mask is split into separate blobs and each blob
is measured.

**Concept: voting over time.** One frame can lie because of light or reflection.
A problem only counts if it shows up in **more than 40% of frames**.

#### b) Trained disease model (optional)

`disease.py` can load a YOLO model trained on a fish-disease dataset with
12 classes: Ich, Velvet, Fin rot, Fungus, Columnaris, Dropsy, Popeye,
Cloudy eye, Ulcer, Gill disease, Parasites and Bacterial infection.
Each finding is drawn as a red circle on the spot.

#### c) Behaviour (from movement)

Sick fish often *act* sick before they *look* sick:

| Behaviour | How it is measured | What it can mean |
|---|---|---|
| Lethargic | Very low average speed | Illness, cold water |
| Erratic / flashing | Speed spikes + many sharp turns | Parasites, irritation |
| Stays at surface | Average height in the top 12% | Low oxygen (gasping) |
| Stuck at bottom | Bottom 10% and slow | Stress, swim bladder |

**Problem we hit:** on the test video both checked fish were flagged
"Dark patches". They were a discus and an angelfish, and **their natural black
stripes look exactly like dark patches** to a colour rule. This is the clearest
lesson of the project: hand-made colour rules cannot tell pattern from disease.
A trained disease model can.

---

### 8. Chapter 5: Predicting the next movement

**Concept: the Kalman filter.** It keeps a guess of each fish's position *and*
speed. Every frame it:

1. **Predicts** where the fish should be now.
2. **Corrects** that guess with where the detector actually saw it.

```mermaid
flowchart LR
    P[Predict: position + speed] --> M[Measure: detector box centre]
    M --> C[Correct the estimate]
    C --> F[Look 15 frames ahead]
    F --> A[Draw yellow arrow]
    C --> P
```

We use a **constant velocity** model (state = x, y, vx, vy). Looking 15 frames
ahead gives the yellow arrow on screen. The same position history feeds the
behaviour checks above.

---

### 9. Chapter 6: Checking the water

Two quick checks run on the whole frame every 30 frames:

| Check | Concept | Warning |
|---|---|---|
| Green tint | Green channel much higher than red and blue | "Possible algae" |
| Cloudiness | **Laplacian variance**, a standard sharpness score. Murky water blurs edges, so the score drops. | "Water may be cloudy" |

**Problem:** our tank is full of green plants, so the green check fired even
though the water is clear. The fix for later is to measure only open water areas,
or to compare against a "clean tank" reference frame.

> A camera cannot measure ammonia, nitrite or pH. Fish Doctor only gives hints.
> Always confirm with a water test kit.

---

### 10. Chapter 7: The tick mark, checking a fish only once

Once a fish has a verdict, it should not be checked again every time it swims by.

**Concept: re-identification with a colour fingerprint.** When a fish is first
seen, we store a **colour histogram** (how much of each hue and saturation it has).
When a "new" fish appears, its histogram is compared with all checked fish.
If the **correlation is above 0.9**, it is treated as the same fish: it keeps
its old id, its verdict and its ✔ tick.

```mermaid
stateDiagram-v2
    [*] --> Checking: new fish
    Checking --> Healthy: both sides seen, no issues
    Checking --> NeedsAttention: both sides seen, issues found
    Healthy --> Healthy: swims away and returns, tick kept
    NeedsAttention --> NeedsAttention: returns, verdict kept
```

**Problem:** OpenCV fonts have no ✔ symbol. **Fix:** the tick is drawn with two lines.

---

### 11. Chapter 8: Running on a laptop with almost no memory

The development laptop had only **250–500 MB of free RAM** most of the day.
This caused a chain of failures:

| Symptom | Cause | Fix |
|---|---|---|
| `Unable to allocate 15.8 MiB` crash | A full 1080p frame as 64-bit floats | Resize every frame to 960 px wide; use 32-bit floats for the sharpness check |
| Output video had only 7 frames | The video decoder failed to get memory and returned "no frame" | A failed read no longer ends the video; it retries up to 20 times |
| Too slow | Running every frame of a 50 fps video | `--step N` processes every Nth frame |
| Python could not even start | Windows out of memory | Close other apps and retry |

---

### 11b. Chapter 9: Making it work for every species

The stripe false alarm showed a deeper truth: **"healthy" looks different for
every species.** Black bands are normal on an angelfish, red is normal on a
goldfish, and a corydoras *should* sit on the bottom.

**Concept: a knowledge base of what is normal.** `fish_doctor/species_db.py`
holds 36 species (cichlids, livebearers, tetras, barbs, gouramis, bettas,
catfish, loaches, goldfish, koi, shrimp and more). For each one it stores:

| Field | Example (Corydoras) | Used for |
|---|---|---|
| `prompt` | `"corydoras catfish"` | Text YOLO-World searches for |
| `natural` | `black_patches`, `pale_color` | Colour checks to **ignore** |
| `normal` | `bottom`, `erratic` | Behaviour flags to **ignore** |
| `temp_c` | 22–26 | Ideal temperature shown in the report |
| `ph` | 6.0–7.8 | Ideal pH shown in the report |
| `watch` | Barbel erosion, Ich | Diseases this species often gets |

```mermaid
flowchart LR
    D[YOLO-World with 36 species prompts] --> V[Species votes over frames]
    V --> K[Look up species_db]
    K --> F[Drop natural patterns + normal habits]
    F --> R[Verdict + ideal temp, pH, watch list]
```

**Concept: species voting.** The detector label can change frame to frame, so
every label is a vote and the most common one wins.

**Add your own species** in `species_custom.json` with the same fields. No code
change is needed. An example (Bala shark) is included.

![Species-aware check](docs/images/05_species_aware.jpg)

**Result on our video (300 processed frames):**

- A discus was named correctly and is now **Healthy** (its stripes are ignored).
- Before this change the same kind of fish was flagged "Dark patches".
- Some orange fish were wrongly named **Koi**. Zero-shot species naming is a first
  guess; a trained species classifier will fix this.
- Fish with no species match fall back to generic rules and can still give false alarms.

---

### 12. The result

![Fish Doctor output](docs/images/04_fish_doctor_output.jpg)

*Final output. Top-left panel: water status and counters. Yellow circle: a fish
being checked, with species label, side counter (`Left 0/10  Right 5/10`) and a
yellow arrow for the predicted movement.*

On 300 processed frames:

- Fish are circled and tracked.
- The side counter and movement arrow work.
- 2 fish completed their check and got a tick.
- Both were flagged "Needs attention": **a false alarm** caused by natural stripes (see Chapter 4).

**Honest status:** this is a working prototype. The pipeline is complete. The
accuracy now depends on better models, mainly a trained disease model.

---

### 13. Problems we faced (summary)

| # | Problem | Concept involved | Solution / status |
|---|---|---|---|
| 1 | Plants detected as fish | Background subtraction | Replaced with an AI detector ✅ |
| 2 | Fish model found nothing | Domain shift | Tried other models ✅ |
| 3 | Stretched input lowered scores | Letterboxing | Pad to square ✅ |
| 4 | General model only saw plants | Dataset bias | Switched to zero-shot ✅ |
| 5 | Fish lost behind plants | Tracking | Keep lost tracks 10 frames ✅ |
| 5b | One fish gets many ids | ID switches | Motion-gated colour re-ID: 39 → 13 files on the tetra video ✅ |
| 6 | Same fish checked twice | Re-identification | Colour histogram match ✅ |
| 7 | Stripes flagged as disease | Hand-made rules vs learned features | Needs trained disease model ⏳ |
| 8 | Green plants = "algae" | Whole-frame colour average | Check open water only ⏳ |
| 9 | Species "Unknown fish" | No species model | 36 species prompts + voting ✅ (some wrong names, e.g. Koi) |
| 11 | Same rules for every species | Domain knowledge | Species knowledge base `species_db.py` ✅ |
| 10 | Crashes from low RAM | Memory limits | Resize, 32-bit, retry reads, `--step` ✅ |

---

### 13b. Chapter 10: Making it ready for every fish owner

A tool is only useful if anyone can use it without reading code. The web app
(`app.py`) was rebuilt for fish owners:

| Feature | Why |
|---|---|
| 3 tabs: 🎥 Video, 🖼 Photo, 📷 Camera | Owners have different devices. A phone camera works in the browser. |
| Photo check (`FishDoctor.check_photo`) | Quick answer from one picture. It is marked as one-side only. |
| Plain-language advice for every finding (`fish_doctor/advice.py`) | "White spots" alone does not help. "Raise temperature, treat the whole tank" does. |
| Ideal temperature, pH and common diseases per species | Owners can compare with their own water test. |
| Progress bar, annotated video and CSV report downloads | Results can be saved and shared with a vet. |
| Tips for a good recording + legend in the sidebar | Better input gives better results. |
| Model loaded once for all visitors (`st.cache_resource`) | Faster for everyone after the first load. |
| Upload limit (200 MB) and 3-minute cap | Protects the server. |
| Uploaded videos deleted after checking | Privacy. |
| Disclaimer on every page | It is a helper, not a vet. |

**Fewer scary false alarms for the public:**

- For unknown species, the "dark patches" check is skipped, because dark bands are too common in normal fish patterns.
- The green-water warning now says "ignore if the tank has many plants".

```mermaid
flowchart LR
    U[Fish owner] --> W{Video, photo or camera?}
    W -- Video --> V[Full check, both sides, behaviour]
    W -- Photo / camera --> P[Quick check, one side]
    V --> R[Results: status, advice, care info]
    P --> R
    R --> D[Download video + CSV report]
```

---

### 13b-2. Chapter 11: Strange movement and "what should I do?"

Owners often notice *behaviour* first: a fish scratching on rocks, bumping into
glass, spinning or floating sideways. Fish Doctor now watches for these and,
for every finding, gives **likely causes and numbered steps**.

**Concept: behaviour from trajectories and box shape.** The tracker gives each
fish a path (position over time) and a box (width × height). A side-on fish
has a wide box. When it flips to scrape its side, the box shape jumps.

| Behaviour | Rule (last ~3.5 s) | Often means |
|---|---|---|
| Flashing / rubbing | Box shape jumps + speed burst, 2+ times | Ich, velvet, flukes, ammonia |
| Spinning (whirling) | Turns the same way 2+ full circles | Poisoning, nerve problem |
| Bumping (poor vision) | 3+ sudden stops from full speed | Cloudy eye, popeye, blindness |
| Tilted / head-down | Box taller than wide most of the time, slow | Swim bladder, dropsy |
| Shimmying | Wiggles a lot, almost no net travel | Cold or soft water |
| Glass surfing | Up and down along a side wall | Stress, crowding, reflections |
| Gasping at surface | Stays in top 12% | Low oxygen, ammonia |
| Lethargic / bottom / erratic | Speed and position rules | Water, illness, shock |

**Concept: short events vs habits.** A flash or a bump lasts a moment, so it
counts if seen in more than 15% of the check. Habits (surface, bottom, tilted)
need more than 50%.

Tall-bodied species (angelfish, discus, oscar, pleco and others) always look
"tall" in a box, so `tilted` is marked normal for them in `species_db.py`.

While a fish is still being checked, a strange movement turns its circle
**orange** with `Seen: Flashing` (or the behaviour name).

**🩺 Symptom checker tab.** Some signs a camera cannot see well yet: clamped
fins, fast gills, cloudy eyes, torn fins, stringy poop, cotton growth. The owner
ticks what they see and gets causes and step-by-step care. All 16 guides live in
`fish_doctor/advice.py` (`SYMPTOMS`).

**Tested on 3 new short phone videos:**

![Tetra tank](docs/images/06_tetra_tank.jpg)

*Lemon tetra tank: fish tracked and checked, no strange movement found.*

![Ich video, fish missed](docs/images/07_ich_video_missed.jpg)

*A molly with Ich that scratches itself: **missed**. The video is dark, blue and
blurry, so the detector did not find the fish often enough to judge movement.*

**Honest status:** the behaviour rules are written and run, but none fired on
these test videos. The limit is detection on dark, shaky phone videos with
captions. A detector fine-tuned on such footage is the next step.

---

### 13b-3. Chapter 12: Seeing diseases with words (CLIP zero-shot screen)

Colour rules can find white dots, but not *hole in the head*, *cloudy eyes*,
*columnaris* or *fin rot*. Training a model needs thousands of labelled photos,
which we did not have.

**Concept: zero-shot classification with CLIP.** CLIP turns an image and a
sentence into vectors in the same space. If the vectors are close, the sentence
describes the image. So each disease is written as sentences, for example
*"a fish with fin rot, ragged torn frayed fins and tail"*, and CLIP picks the
closest one, including several "healthy fish" sentences.

**Concept: model reuse.** YOLO-World already loads CLIP for its text prompts.
`ClipDiseaseScreen.from_detector()` reuses that same CLIP model, so the screen
adds almost no memory.

```mermaid
flowchart LR
    C[Fish crop] --> E[CLIP image encoder]
    T[Disease sentences] --> X[CLIP text encoder]
    E --> S[Similarity]
    X --> S
    S --> P{Best match}
    P -- Healthy --> OK[No issue]
    P -- Disease, prob ≥ 0.35 --> V[Vote]
    V --> R{Wins ≥ 40% of screens?}
    R -- Yes --> I[Possible X - AI screen + care steps]
```

**Diseases screened (12 classes in `fish_doctor/clip_disease.py`):**
Hole in the head, Fungus, Cloudy eye, Popeye, Columnaris, Fin / tail rot, Ich,
Velvet, Dropsy, Ulcer, Anchor worm / lice, plus Healthy.

Each one links to a step-by-step care guide in `fish_doctor/advice.py`.

**Concept: prompt engineering.** On the first try CLIP called a fin rot photo
"columnaris". Adding two more fin-rot sentences (*"a betta fish with torn ragged
damaged fins"*) changed the answer to **fin rot (65%)**. Healthy tank frames
stayed **healthy (94–97%)**.

![Fin rot found on a betta](docs/images/08_fin_rot_found.jpg)

*Photo check on a betta with fin rot: "Possible Fin / tail rot (AI screen)".
The photo already had a white circle and arrow drawn on it, and the colour rules
mistook them for white spots. Photo: "Fin Rot on Betta Fish" by Dizzy Respect,
[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Fin_Rot_on_Betta_Fish.jpg),
CC BY-SA 4.0, with Fish Doctor annotations added.*

**Other change:** close-up photos of a single fish were missed by the detector,
so a photo with no detections is now checked as one whole fish.

**Honest status:** the prompts were tuned on one diseased photo. Accuracy on
other photos is unknown. Use "AI screen" results as a reason to look closer.
A model trained on labelled disease photos is still the real fix.

---

### 13b-4. Chapter 13: Our own trained models

Zero-shot models hit their limit: slow (0.7–1.3 frames/s), low scores, broken
tracks. So we trained our own on a free Colab T4 GPU with
`training/fish_doctor_training.ipynb`.

| Model | Data | Score | Verdict |
|---|---|---|---|
| `fish_detector.pt` (YOLOv8n) | Our video frames, pseudo-labelled by YOLO-World x | mAP50 **0.845**, precision 0.88, recall 0.79 | ✅ Good, now the default |
| `fish_disease.pt` (YOLOv8n) | Freshwater fish disease dataset, 7 classes | mAP50 **0.589**, recall 0.52 | 🟡 Usable, misses about half |
| `fish_species.pt` (YOLOv8n-cls) | 2 species (Angelfish, Neon tetra) | top-1 **0.50** | ❌ Same as a coin flip, not used |

Disease classes are short codes in that dataset. `disease.py` turns them into names,
and each links to a care guide:

| Code | Name | Guide |
|---|---|---|
| BDA | Bacterial disease (Aeromoniasis) | Ulcers |
| BGD | Bacterial gill disease | Fast gills |
| BRD | Bacterial red disease | Ulcers |
| FDS | Fungal disease (Saprolegniasis) | Fungus |
| HF | Healthy fish | (not a problem) |
| PD | Parasitic disease | Parasites |
| WTD | White tail disease | Fin / tail rot |

![Trained detector](docs/images/09_trained_model.jpg)

*The trained detector now finds the big angelfish and discus that YOLO-World missed.*

**Speed problem and fix.** The first run was even slower (0.7 frames/s). Profiling showed why:

| Step | Time |
|---|---|
| Fish detector | ~100 ms per frame (9.8 fps) ✅ |
| Disease model on each crop | **182 ms per fish** ❌ (22 fish per frame) |
| Colour checks | 2 ms per fish ✅ |

**Fix:** run the disease model at 320 px instead of 640, and at most 6 times per fish.
**Result: 0.7 → 3.8 frames/s** on the same 300 frames, including video writing.

**Fewer false alarms.** On a healthy tank, the "spinning" and "erratic" rules fired.
They now need 3 full circles (was 2) and stronger speed spikes. Result: 3 → 1
"needs attention" on the healthy tank. The one left is a colour-rule false alarm.

**Still open:**
- One fish still gets several ids (62 ids for ~20 fish), so many never finish the both-sides check.
- Species needs a real dataset with many species and photos.

---

### 13b-5. Chapter 14: Repairing ID switches (one fish, one patient file)

**Problem.** ByteTrack gives a fish a *new* track id when it hides behind a plant or
crosses another fish. Every new id opened a new patient file, so the both-sides
check started again from zero and many fish were never finished.

**Concept: motion-gated appearance re-identification** (a light version of the
idea behind DeepSORT). Before opening a new file for a new track, Fish Doctor
looks for a fish that was **lost in the last 75 frames**, and checks two things:

| Check | Rule |
|---|---|
| Position | New box is within `1.5 × body length + 4 px × frames lost` of where the fish was last seen |
| Colours | HSV histogram correlation > 0.6 |
| Not double-counted | A fish already seen in this frame is never matched |

The best match (colour + closeness score) takes the new track. The colour
signature also adapts slowly (every 15 frames) to light and pose changes.

```mermaid
flowchart LR
    N[New track id] --> L{Fish lost in last 75 frames<br/>close by + similar colours?}
    L -- yes --> M[Re-link: same patient file,<br/>side counts kept]
    L -- no --> C{Checked fish with<br/>very similar colours?}
    C -- yes --> M
    C -- no --> F[New patient file]
```

**Result (same 200 frames, same models, A/B test):**

| Video | Patient files before | After | Fully checked before | After |
|---|---|---|---|---|
| Community tank | 36 | **27** | 4 | 4 |
| Lemon tetra phone video | 39 | **13** | 9 | **10** |

The tetra tank has about a dozen fish, so 13 files is now close to the truth.
Speed stayed the same (~4.5 frames/s).

---

### 13b-6. Chapter 15: One disease model from many datasets

The first disease model learned from one farm dataset (2,444 images) and missed
about half the sick fish. Most open datasets are small and use different labels
and formats, so none of them is enough alone.

**Concept: train a crop classifier, not a detector.** Fish Doctor already cuts
out every fish. The disease model only has to answer *"which disease is this
crop?"*. A classifier can learn from both kinds of dataset:

| Dataset kind | How it becomes training data |
|---|---|
| Boxes (YOLO format) | Each box is cut out at 2× size (spot + body around it) |
| Whole-photo labels | The folder name is the label |

**Concept: label harmonisation.** Every dataset names diseases its own way
(`BRD`, `Bacterial_Red_Disease`, `Red disease`). A keyword map turns them all
into one shared list: Healthy, Ich, Fin rot, Fungus, Columnaris, Popeye, Cloudy
eye, Dropsy, Velvet, Hole in the head, Ulcer, Red disease, Gill disease,
Parasites, White tail. Exact duplicate images across datasets are removed, big
classes are capped at 1,500, and classes with fewer than 40 images are skipped.

```mermaid
flowchart LR
    A[Freshwater 7-class<br/>boxes] --> C[Crop boxes 2x]
    B[STAFDD<br/>boxes, CC BY 4.0] --> C
    D[MatsyaDx-BD<br/>photos, CC BY 4.0] --> P[Label from folder]
    E[SalmonScan<br/>photos] --> P
    F[Roboflow aquarium sets<br/>Ich, fin rot...] --> C
    C --> M[Keyword map -> shared names]
    P --> M
    M --> X[Remove duplicates, balance]
    X --> T[YOLOv8s-cls, 224 px]
    T --> O[fish_disease_cls.pt]
```

Notebook: `training/fish_doctor_training.ipynb`, **Part E** (cells E1–E6).
`DiseaseModel` detects whether the weights are a detector or a classifier and
returns the same format, so the pipeline did not change. `fish_disease_cls.pt`
is used automatically when it is in `models/`; a classifier finding needs 60 %
confidence and 2 hits per fish.

---

<div align="center">

**Fish Doctor is a helper, not a vet.** Use its warnings as a reason to look closer.

</div>
