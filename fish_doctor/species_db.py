"""Species knowledge base.

Each species lists what is NORMAL for it, so the health checks do not raise
false alarms (for example the black stripes of an angelfish are not disease).

Fields
------
prompt   : text given to YOLO-World / CLIP to find this species.
natural  : health-check keys that are normal looks for this species and are ignored.
           Keys come from health.CHECKS: white_spots, red_patches, pale_color,
           fungus_patch, black_patches.
normal   : behaviour keys that are normal for this species and are ignored.
           Keys come from motion.BEHAVIOUR: lethargic, erratic, surface, bottom.
temp_c   : healthy water temperature range (deg C).
ph       : healthy pH range.
watch    : diseases this species commonly gets (shown as advice).

Add your own species to species_custom.json (same fields) without editing code.
"""
from __future__ import annotations

import json
import os

GENERIC = {
    # Unknown species: dark bands are too common in fish patterns to judge, so ignore them.
    "prompt": "fish", "natural": ["black_patches"], "normal": [],
    "temp_c": [22, 28], "ph": [6.5, 7.8], "watch": ["Ich", "Fin rot", "Fungus"],
}

SPECIES: dict[str, dict] = {
    # ---------------- Cichlids ----------------
    "Angelfish": {"prompt": "angelfish", "natural": ["black_patches", "pale_color"], "normal": [],
                  "temp_c": [24, 30], "ph": [6.0, 7.5], "watch": ["Ich", "Hexamita", "Fin rot"]},
    "Discus": {"prompt": "discus fish", "natural": ["black_patches", "red_patches"], "normal": ["lethargic"],
               "temp_c": [28, 31], "ph": [5.5, 7.0], "watch": ["Hole in the head", "Gill flukes", "Ich"]},
    "Severum": {"prompt": "severum cichlid", "natural": ["red_patches", "black_patches"], "normal": [],
                "temp_c": [24, 29], "ph": [6.0, 7.5], "watch": ["Hole in the head", "Ich"]},
    "Oscar": {"prompt": "oscar fish", "natural": ["red_patches", "black_patches"], "normal": ["lethargic"],
              "temp_c": [23, 28], "ph": [6.0, 8.0], "watch": ["Hole in the head", "Popeye"]},
    "Ram cichlid": {"prompt": "german blue ram cichlid", "natural": ["black_patches", "red_patches"], "normal": [],
                    "temp_c": [27, 30], "ph": [5.0, 7.0], "watch": ["Ich", "Bacterial infection"]},
    "Jewel cichlid": {"prompt": "red jewel cichlid", "natural": ["red_patches"], "normal": [],
                      "temp_c": [23, 28], "ph": [6.5, 7.8], "watch": ["Ich", "Fin rot"]},
    "African cichlid": {"prompt": "african mbuna cichlid", "natural": ["black_patches"], "normal": ["erratic"],
                        "temp_c": [24, 28], "ph": [7.5, 8.6], "watch": ["Malawi bloat", "Ich"]},
    "Flowerhorn": {"prompt": "flowerhorn cichlid", "natural": ["red_patches", "black_patches"], "normal": ["lethargic"],
                   "temp_c": [26, 30], "ph": [7.0, 8.0], "watch": ["Hole in the head", "Ich"]},
    # ---------------- Livebearers ----------------
    "Guppy": {"prompt": "guppy fish", "natural": ["red_patches", "black_patches"], "normal": ["surface"],
              "temp_c": [22, 28], "ph": [7.0, 8.0], "watch": ["Fin rot", "Columnaris", "Ich"]},
    "Molly": {"prompt": "molly fish", "natural": ["black_patches", "pale_color"], "normal": ["surface"],
              "temp_c": [24, 28], "ph": [7.5, 8.5], "watch": ["Shimmies", "Ich", "Velvet"]},
    "Platy": {"prompt": "platy fish", "natural": ["red_patches", "black_patches"], "normal": [],
              "temp_c": [20, 26], "ph": [7.0, 8.0], "watch": ["Ich", "Fin rot"]},
    "Swordtail": {"prompt": "swordtail fish", "natural": ["red_patches"], "normal": [],
                  "temp_c": [22, 28], "ph": [7.0, 8.0], "watch": ["Ich", "Fin rot"]},
    # ---------------- Tetras, barbs, danios, rasboras ----------------
    "Neon tetra": {"prompt": "neon tetra", "natural": ["red_patches", "black_patches"], "normal": ["erratic"],
                   "temp_c": [21, 27], "ph": [5.0, 7.0], "watch": ["Neon tetra disease", "Ich"]},
    "Cardinal tetra": {"prompt": "cardinal tetra", "natural": ["red_patches", "black_patches"], "normal": ["erratic"],
                       "temp_c": [23, 29], "ph": [4.5, 7.0], "watch": ["Ich", "Velvet"]},
    "Rummy nose tetra": {"prompt": "rummy nose tetra", "natural": ["red_patches", "black_patches"], "normal": ["erratic"],
                         "temp_c": [24, 28], "ph": [5.5, 7.0], "watch": ["Ich"]},
    "Black skirt tetra": {"prompt": "black skirt tetra", "natural": ["black_patches", "pale_color"], "normal": [],
                          "temp_c": [20, 26], "ph": [6.0, 7.5], "watch": ["Ich", "Fin rot"]},
    "Tiger barb": {"prompt": "tiger barb", "natural": ["black_patches", "red_patches"], "normal": ["erratic"],
                   "temp_c": [22, 27], "ph": [6.0, 7.5], "watch": ["Ich", "Fin rot"]},
    "Cherry barb": {"prompt": "cherry barb", "natural": ["red_patches"], "normal": [],
                    "temp_c": [23, 27], "ph": [6.0, 7.5], "watch": ["Ich"]},
    "Zebra danio": {"prompt": "zebra danio", "natural": ["black_patches", "pale_color"], "normal": ["erratic", "surface"],
                    "temp_c": [18, 26], "ph": [6.5, 7.5], "watch": ["Mycobacteriosis", "Ich"]},
    "Harlequin rasbora": {"prompt": "harlequin rasbora", "natural": ["black_patches", "red_patches"], "normal": [],
                          "temp_c": [22, 28], "ph": [6.0, 7.5], "watch": ["Ich"]},
    # ---------------- Gouramis and bettas ----------------
    "Betta": {"prompt": "betta fish", "natural": ["red_patches", "black_patches"], "normal": ["surface", "lethargic"],
              "temp_c": [24, 30], "ph": [6.0, 8.0], "watch": ["Fin rot", "Velvet", "Dropsy", "Swim bladder"]},
    "Dwarf gourami": {"prompt": "dwarf gourami", "natural": ["red_patches"], "normal": ["surface"],
                      "temp_c": [22, 28], "ph": [6.0, 7.5], "watch": ["Dwarf gourami iridovirus", "Ich"]},
    "Pearl gourami": {"prompt": "pearl gourami", "natural": ["white_spots", "black_patches"], "normal": ["surface"],
                      "temp_c": [24, 28], "ph": [6.0, 8.0], "watch": ["Ich", "Fin rot"]},
    # ---------------- Bottom dwellers ----------------
    "Corydoras": {"prompt": "corydoras catfish", "natural": ["black_patches", "pale_color"], "normal": ["bottom", "erratic"],
                  "temp_c": [22, 26], "ph": [6.0, 7.8], "watch": ["Barbel erosion", "Ich"]},
    "Pleco": {"prompt": "pleco catfish", "natural": ["black_patches", "white_spots"], "normal": ["bottom", "lethargic"],
              "temp_c": [23, 29], "ph": [6.5, 7.8], "watch": ["Ich", "Fungus"]},
    "Kuhli loach": {"prompt": "kuhli loach", "natural": ["black_patches"], "normal": ["bottom", "lethargic"],
                    "temp_c": [24, 30], "ph": [5.5, 7.0], "watch": ["Ich"]},
    "Clown loach": {"prompt": "clown loach", "natural": ["black_patches"], "normal": ["bottom"],
                    "temp_c": [25, 30], "ph": [6.0, 7.5], "watch": ["Ich", "Skinny disease"]},
    "Otocinclus": {"prompt": "otocinclus catfish", "natural": ["black_patches", "pale_color"], "normal": ["bottom", "lethargic"],
                   "temp_c": [21, 27], "ph": [6.0, 7.5], "watch": ["Starvation", "Ich"]},
    # ---------------- Coldwater and others ----------------
    "Goldfish": {"prompt": "goldfish", "natural": ["red_patches", "white_spots", "pale_color"], "normal": [],
                 "temp_c": [18, 24], "ph": [7.0, 8.0], "watch": ["Swim bladder", "Ich", "Fin rot", "Dropsy"]},
    "Koi": {"prompt": "koi fish", "natural": ["red_patches", "black_patches", "pale_color"], "normal": ["surface"],
            "temp_c": [15, 25], "ph": [7.0, 8.5], "watch": ["Koi herpes virus", "Ulcer", "Parasites"]},
    "Arowana": {"prompt": "arowana fish", "natural": ["red_patches"], "normal": ["surface"],
                "temp_c": [24, 30], "ph": [6.0, 7.0], "watch": ["Drop eye", "Fin rot"]},
    "Killifish": {"prompt": "killifish", "natural": ["red_patches", "black_patches"], "normal": ["surface"],
                  "temp_c": [22, 26], "ph": [6.0, 7.0], "watch": ["Velvet"]},
    "Rainbowfish": {"prompt": "rainbowfish", "natural": ["red_patches"], "normal": ["erratic"],
                    "temp_c": [23, 27], "ph": [7.0, 8.0], "watch": ["Ich", "Fin rot"]},
    "Glass catfish": {"prompt": "glass catfish", "natural": ["pale_color"], "normal": [],
                      "temp_c": [24, 28], "ph": [6.5, 7.5], "watch": ["Ich"]},
    "Hatchetfish": {"prompt": "hatchetfish", "natural": ["pale_color"], "normal": ["surface"],
                    "temp_c": [24, 28], "ph": [6.0, 7.0], "watch": ["Ich"]},
    "Shrimp": {"prompt": "aquarium shrimp", "natural": ["red_patches", "pale_color"], "normal": ["bottom", "lethargic"],
               "temp_c": [20, 26], "ph": [6.5, 7.8], "watch": ["Failed molt", "Bacterial infection"]},
}


def _load_custom() -> None:
    """Merge species_custom.json (next to this file's parent folder) if it exists."""
    path = os.path.join(os.path.dirname(__file__), "..", "species_custom.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for name, info in json.load(f).items():
                SPECIES[name] = {**GENERIC, **info}


_load_custom()

# Prompt text -> species name, used to turn a detector label back into a species.
PROMPT_TO_NAME = {v["prompt"]: k for k, v in SPECIES.items()}


def prompts() -> list[str]:
    """All species prompts plus the generic 'fish' fallback (last)."""
    return [v["prompt"] for v in SPECIES.values()] + ["fish"]


# Tall or flat-bodied animals look "tilted" to the box-shape rule even when healthy.
TALL_BODIED = {"Angelfish", "Discus", "Severum", "Oscar", "Flowerhorn", "Pleco",
               "Otocinclus", "Hatchetfish", "Shrimp"}
for _name in TALL_BODIED:
    if _name in SPECIES and "tilted" not in SPECIES[_name]["normal"]:
        SPECIES[_name]["normal"] = SPECIES[_name]["normal"] + ["tilted"]


def info(name: str) -> dict:
    """Knowledge for one species, or GENERIC defaults when unknown."""
    return SPECIES.get(name, GENERIC)


def name_from_label(label: str | None) -> str | None:
    """Map a detector class label (a prompt) to a species name."""
    if not label or label == "fish":
        return None
    return PROMPT_TO_NAME.get(label, label.title())
