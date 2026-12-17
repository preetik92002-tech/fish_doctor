## Results

All numbers are **validation** scores. Ultralytics saved them inside each checkpoint
at the end of training on Colab, and they were read back with `torch.load(...)["train_metrics"]`.
No test-set evaluation exists yet (see Limitations).

| Model | Task | Validation score | Source |
|---|---|---|---|
| Fish detector (YOLOv8n, 3.14M params) | Detect 1 class: fish | mAP@50 0.845, mAP@50-95 0.536, precision 0.881, recall 0.786 | `models/fish_detector.pt` |
| Disease detector (YOLOv8n, 3.14M params) | Detect 7 classes | mAP@50 0.589, mAP@50-95 0.395, precision 0.785, recall 0.523 | `models/fish_disease.pt` |
| Species classifier (YOLOv8n-cls, 1.44M params) | Classify 2 species | top-1 accuracy 0.50 | `models/fish_species.pt` |

The detector's scores are measured against YOLO-World pseudo-labels, not human labels.

Speed (model size, p50/p95 CPU latency for PyTorch vs ONNX): run
`scripts/export_onnx.py` and then `scripts/benchmark.py`. The results go to `results/benchmark.json`.
Until that file exists, speed is NOT MEASURED.

To evaluate on a held-out split once a `data.yaml` is available:

```bash
python scripts/evaluate.py --weights models/fish_detector.pt --data path/to/data.yaml --split test
```

Try it on the short sample clip:

```bash
python run.py --video samples/demo.mp4
```

`samples/demo.mp4` is a 12 s, 960x540, 2.56 MB clip cut from the original test video.

## Limitations

- **Pseudo-labels.** The fish detector was trained and validated on boxes that YOLO-World drew.
  Its mAP measures agreement with YOLO-World, not with human-drawn boxes.
- **Disease recall is 0.523** on validation, so the model misses about half of the sick fish it should find.
- **The species model is at chance level.** Top-1 accuracy is 0.50 on 2 classes, so it is not used.
- **No test-set evaluation yet.** The training datasets are not in this repository, so every score above comes from validation.
- **Not a vet.** Fish Doctor gives hints only. It is not a substitute for a veterinary diagnosis.
