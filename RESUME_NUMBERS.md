# RESUME_NUMBERS.md (Phase 0, verified only)

Every number below was read from a checkpoint file with `torch.load` on this machine
(the `train_metrics` stored inside the .pt by Ultralytics at the end of training).
They are **validation** scores from Colab training. **No test-set evaluation exists yet**
(NOT MEASURED: the datasets were on Colab/Google Drive and are not on this disk).

## Bullets

1. Trained a single-class YOLOv8n fish detector (3.14M parameters, 50 epochs, 640 px)
   reaching mAP@50 = 0.845 and mAP@50-95 = 0.536 (precision 0.881, recall 0.786) on a
   validation split.
   Source: `models/fish_detector.pt` -> `train_metrics`.
   Caveat: labels are pseudo-labels from YOLO-World, so this measures agreement
   with that teacher, not with human labels.

2. Trained a 7-class fish-disease detector (YOLOv8n, 3.14M parameters, 80 epochs, 800 px)
   reaching mAP@50 = 0.589 and recall 0.523 on a validation split, and documented
   its limits honestly.
   Source: `models/fish_disease.pt` -> `train_metrics`.

3. Built an end-to-end aquarium video pipeline (detect, track, re-identify, health check)
   and cut duplicate patient files on a phone video from 39 to 13 with
   motion-gated colour re-identification (200 frames, A/B).
   Source: `README.md` Chapter 14 table. Not yet re-run from code, so mark as
   "author-reported" until reproduced in Phase 3/5.

## Do NOT claim
- Species model: top-1 = 0.50 on 2 classes (`models/fish_species.pt`). Chance level.
- Any accuracy, F1, ROC-AUC, calibration or latency number. NOT MEASURED.
