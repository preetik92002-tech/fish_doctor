"""Zero-shot disease screen with CLIP.

CLIP links images and text. We describe each disease in words, then ask CLIP
which description matches a fish crop best. No disease training data needed.

The CLIP model is the one YOLO-World already loaded for its text prompts, so
this adds almost no memory.

Accuracy is limited: CLIP was not trained on fish diseases. Treat results as
"look closer" hints. A trained disease model (disease.py) is more accurate.
"""
from __future__ import annotations

import cv2
import numpy as np

# key -> (display name, several text descriptions; their embeddings are averaged)
DISEASES: dict[str, tuple[str, list[str]]] = {
    "healthy": ("Healthy", [
        "a photo of a healthy aquarium fish",
        "a healthy fish with smooth skin, clear eyes and full fins",
        "a colorful healthy tropical fish swimming",
    ]),
    "hole_in_head": ("Hole in the head (HITH)", [
        "a fish with hole in the head disease, small pits and holes on its head",
        "a cichlid with eroded lesions and holes around the eyes and head",
    ]),
    "fungus": ("Fungus (cotton wool)", [
        "a fish with white cotton-like fungus growing on its body",
        "a fish with fluffy white fungal tufts on its skin",
    ]),
    "cloudy_eye": ("Cloudy eye", [
        "a fish with cloudy white milky eyes",
        "a close up of a fish eye covered with a white cloudy film",
    ]),
    "popeye": ("Popeye (swollen eye)", [
        "a fish with a bulging swollen eye popping out of its head",
    ]),
    "columnaris": ("Columnaris", [
        "a fish with columnaris, a grey white saddle shaped patch on its back",
        "a fish with white fuzzy mouth rot, cotton mouth disease",
    ]),
    "fin_rot": ("Fin / tail rot", [
        "a fish with fin rot, ragged torn frayed fins and tail",
        "a fish with a rotting shredded tail fin with white edges",
        "a betta fish with torn ragged damaged fins",
        "a fish whose tail fin is split, frayed and falling apart",
    ]),
    "ich": ("Ich (white spot)", [
        "a fish covered in many tiny white spots like grains of salt, ich disease",
    ]),
    "velvet": ("Velvet", [
        "a fish with a gold rusty dust coating on its skin, velvet disease",
    ]),
    "dropsy": ("Dropsy", [
        "a swollen bloated fish with scales sticking out like a pine cone, dropsy",
    ]),
    "ulcer": ("Ulcer / open wound", [
        "a fish with a red open ulcer wound on its body",
        "a fish with bloody red sores and lesions on its side",
    ]),
    "parasites": ("Anchor worm / fish lice", [
        "a fish with anchor worms or lice parasites attached to its skin",
    ]),
}


class ClipDiseaseScreen:
    def __init__(self, clip_model, min_prob: float = 0.35, temperature: float = 100.0):
        """clip_model: ultralytics CLIP wrapper (has tokenize, encode_text, encode_image)."""
        import torch

        self.torch = torch
        self.clip = clip_model
        self.min_prob = min_prob
        self.temperature = temperature
        self.keys = list(DISEASES)
        feats = []
        for key in self.keys:
            f = self.clip.encode_text(self.clip.tokenize(DISEASES[key][1]))
            f = f.mean(0)
            feats.append(f / f.norm())
        self.text = torch.stack(feats)  # (n_classes, 512)

    @classmethod
    def from_detector(cls, detector):
        """Reuse the CLIP model inside a YOLO-World detector, or return None."""
        try:
            clip_model = detector.model.model.clip_model
        except AttributeError:
            return None
        return cls(clip_model) if clip_model is not None else None

    def screen(self, crop: np.ndarray) -> tuple[str, float] | None:
        """Return (disease_key, probability) if a disease beats 'healthy', else None."""
        if crop is None or crop.size == 0 or min(crop.shape[:2]) < 24:
            return None
        from PIL import Image

        img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        with self.torch.no_grad():
            f = self.clip.encode_image(img)  # already L2-normalised
            probs = (self.temperature * f @ self.text.T).softmax(-1)[0].cpu().numpy()
        best = int(probs.argmax())
        key = self.keys[best]
        if key == "healthy" or probs[best] < self.min_prob:
            return None
        return key, float(probs[best])

    @staticmethod
    def label(key: str) -> str:
        return DISEASES[key][0]
