# 🐟 Fish Doctor

> An AI that watches an aquarium, names every fish, checks if it is healthy,
> warns about bad water, predicts where each fish will swim next, and
> remembers which fish it has already checked.

This README tells the story of how Fish Doctor was built in one day: the idea,
the concepts behind each part, what broke, and how each problem was solved.

---

## Table of contents

1. [The idea](#1-the-idea)
2. [The starting point: one 2-minute video](#2-the-starting-point-one-2-minute-video)
3. [The big picture](#3-the-big-picture)
4. [Chapter 1: Finding the fish](#4-chapter-1-finding-the-fish)
5. [Chapter 2: Following the fish (tracking)](#5-chapter-2-following-the-fish-tracking)
6. [Chapter 3: Seeing both sides of the body](#6-chapter-3-seeing-both-sides-of-the-body)
7. [Chapter 4: The health check](#7-chapter-4-the-health-check)
8. [Chapter 5: Predicting the next movement](#8-chapter-5-predicting-the-next-movement)
9. [Chapter 6: Checking the water](#9-chapter-6-checking-the-water)
10. [Chapter 7: The tick mark, checking a fish only once](#10-chapter-7-the-tick-mark-checking-a-fish-only-once)
11. [Chapter 8: Running on a laptop with almost no memory](#11-chapter-8-running-on-a-laptop-with-almost-no-memory)
12. [The result](#12-the-result)
13. [Problems we faced (summary)](#13-problems-we-faced-summary)
14. [How to run it](#14-how-to-run-it)
15. [Project layout](#15-project-layout)
16. [What is next](#16-what-is-next)

---

## 1. The idea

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

## 2. The starting point: one 2-minute video

All testing used one real aquarium video: **1920×1080, 50 fps, 8925 frames (~3 min)**.

![Raw frame from the test video](docs/images/01_raw_frame.jpg)

*A raw frame: discus, angelfish, severums and small tetras, with tall plants swaying everywhere.*

This video is hard on purpose:

- **Tall plants move all the time.** Anything that "detects motion" will think the plants are fish.
- **Fish overlap** and hide behind wood and leaves.
- **Very different sizes:** big discus next to tiny tetras.
- **Natural stripes and dark bands** on discus and angelfish look a lot like disease patches to a simple colour check.

---

## 3. The big picture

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

## 4. Chapter 1: Finding the fish

**Concept: object detection.** A detector looks at an image and returns boxes
around the objects it knows, each with a confidence score from 0 to 1.

Finding a detector that actually sees fish in *this* video was the hardest part.
Four approaches were tried.

### Attempt 1: Motion detection (no AI)

**Concept: background subtraction (MOG2).** The camera does not move, so the
algorithm learns what the "empty" tank looks like. Anything that differs from
that background is treated as a moving object.

**Problem:** the plants move too. In the first 7 frames it reported **75 "fish"**.
Most of them were leaves.

**Small fixes that helped but did not solve it:**

- Skip the first 40 frames so the background model can learn first (warm-up).
- Ignore tracks that live for fewer than 10 frames.

### Attempt 2: A pretrained fish detector (YOLO11n, grayscale)

**Concept: transfer learning.** Use a model someone else already trained on fish.
We used the free `akridge/yolo11-fish-detector-grayscale` model from Hugging Face
and ran its ONNX file through OpenCV DNN, which needs no PyTorch.

**Problem:** **domain shift.** The model was trained on dark, grayscale *ocean*
camera footage. Our bright, colourful aquarium looks nothing like that.
Its best score on our frame was **0.05**, so it found nothing.

We also learned that YOLO expects **letterboxing**: the image is padded to a
square instead of stretched. Letterboxing raised the score a little (to 0.21),
but the model was still not usable.

### Attempt 3: A general detector with a "Fish" class (YOLOv8n Open Images)

YOLOv8 trained on Google's Open Images dataset knows 601 classes, including
`Fish`, `Goldfish`, `Seahorse` and `Shark`.

![Open Images model sees no fish](docs/images/02_oiv7_no_fish.jpg)

*Open Images YOLOv8n: no fish boxes at all. Even at 5% confidence it only saw "Plant".*

**Problem:** the "Fish" photos in that dataset are mostly fish on plates, in
hands or from above. Side views of aquarium fish behind plants were too different.

### Attempt 4: Zero-shot detection (YOLO-World) ✅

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

## 5. Chapter 2: Following the fish (tracking)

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

## 6. Chapter 3: Seeing both sides of the body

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

## 7. Chapter 4: The health check

Health is judged from three sources:

### a) Colour checks (always on, no model)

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

### b) Trained disease model (optional)

`disease.py` can load a YOLO model trained on a fish-disease dataset with
12 classes: Ich, Velvet, Fin rot, Fungus, Columnaris, Dropsy, Popeye,
Cloudy eye, Ulcer, Gill disease, Parasites and Bacterial infection.
Each finding is drawn as a red circle on the spot.

### c) Behaviour (from movement)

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

## 8. Chapter 5: Predicting the next movement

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

## 9. Chapter 6: Checking the water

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

## 10. Chapter 7: The tick mark, checking a fish only once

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

## 11. Chapter 8: Running on a laptop with almost no memory

The development laptop had only **250–500 MB of free RAM** most of the day.
This caused a chain of failures:

| Symptom | Cause | Fix |
|---|---|---|
| `Unable to allocate 15.8 MiB` crash | A full 1080p frame as 64-bit floats | Resize every frame to 960 px wide; use 32-bit floats for the sharpness check |
| Output video had only 7 frames | The video decoder failed to get memory and returned "no frame" | A failed read no longer ends the video; it retries up to 20 times |
| Too slow | Running every frame of a 50 fps video | `--step N` processes every Nth frame |
| Python could not even start | Windows out of memory | Close other apps and retry |

---

## 11b. Chapter 9: Making it work for every species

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

## 12. The result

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

## 13. Problems we faced (summary)

| # | Problem | Concept involved | Solution / status |
|---|---|---|---|
| 1 | Plants detected as fish | Background subtraction | Replaced with an AI detector ✅ |
| 2 | Fish model found nothing | Domain shift | Tried other models ✅ |
| 3 | Stretched input lowered scores | Letterboxing | Pad to square ✅ |
| 4 | General model only saw plants | Dataset bias | Switched to zero-shot ✅ |
| 5 | Fish lost behind plants | Tracking | Keep lost tracks 10 frames ✅ |
| 6 | Same fish checked twice | Re-identification | Colour histogram match ✅ |
| 7 | Stripes flagged as disease | Hand-made rules vs learned features | Needs trained disease model ⏳ |
| 8 | Green plants = "algae" | Whole-frame colour average | Check open water only ⏳ |
| 9 | Species "Unknown fish" | No species model | 36 species prompts + voting ✅ (some wrong names, e.g. Koi) |
| 11 | Same rules for every species | Domain knowledge | Species knowledge base `species_db.py` ✅ |
| 10 | Crashes from low RAM | Memory limits | Resize, 32-bit, retry reads, `--step` ✅ |

---

## 14. How to run it

```bash
cd C:\Users\Preeti\Desktop\fish_doctor
pip install -r requirements.txt

# Video file (fast test on the first 300 processed frames)
python run.py --video samples\fish.mp4 --out output\result.mp4 --step 3 --max-frames 300

# Whole video
python run.py --video samples\fish.mp4 --out output\result.mp4 --step 3

# Live camera (press q to quit)
python run.py --camera 0

# Web app (upload or live camera)
streamlit run app.py
```

| Option | Meaning |
|---|---|
| `--detector world` | Free YOLO-World detector (default) |
| `--detector onnx` | Light grayscale fish model (OpenCV only) |
| `--detector motion` | No model, motion only |
| `--step N` | Process every Nth frame |
| `--max-frames N` | Stop after N processed frames |
| `--disease-weights path.pt` | Trained disease model |
| `--species-weights path.pt` | Trained species classifier |

The first run downloads a CLIP text model (~340 MB) for YOLO-World.

---

## 15. Project layout

| Path | Purpose |
|---|---|
| `run.py` | Command line tool (video or camera) |
| `app.py` | Streamlit web app |
| `fish_doctor/detector.py` | Motion, ONNX, YOLO-World and YOLO detectors + centroid tracker |
| `fish_doctor/species.py` | Species classifier |
| `fish_doctor/species_db.py` | 36-species knowledge base: what is normal, ideal water, common diseases |
| `species_custom.json` | Add your own species without editing code |
| `fish_doctor/health.py` | HSV colour checks |
| `fish_doctor/disease.py` | Optional trained disease detector |
| `fish_doctor/motion.py` | Kalman filter prediction + behaviour flags |
| `fish_doctor/water.py` | Green / cloudy water check |
| `fish_doctor/annotate.py` | Circles, labels, tick, arrow, info panel |
| `fish_doctor/pipeline.py` | `FishDoctor` class that ties it all together |
| `models/` | Model weights, see [models/README.md](models/README.md) |
| `samples/` | Test videos, see [samples/README.md](samples/README.md) |
| `docs/` | Flowcharts and images, see [docs/README.md](docs/README.md) |

---

## 16. What is next

1. **Train a disease model** on a labelled fish-disease dataset. This fixes the stripe false alarm.
2. **Train or fine-tune a species model** on aquarium species (discus, angelfish, tetra, severum, ...).
3. **Fine-tune the fish detector** on ~100 labelled frames from our own tank.
4. **Smarter water check** that ignores plants.
5. **Better re-identification** using deep appearance features instead of colour histograms.
6. **Deploy:** Docker image + cloud host, with browser camera support (WebRTC).

> Fish Doctor is a helper, not a vet. Use its warnings as a reason to look closer.
