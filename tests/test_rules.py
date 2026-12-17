"""Fast unit tests for the rule-based parts. No model weights, no torch."""

import numpy as np

from fish_doctor import health, species_db
from fish_doctor.water import check_water


def test_health_tiny_crop_flags_nothing():
    flags, points = health.analyze(np.zeros((10, 10, 3), np.uint8))
    assert not any(flags.values())
    assert points == []


def test_health_white_spots_found():
    crop = np.full((128, 128, 3), (40, 90, 160), np.uint8)  # orange-ish BGR body
    for i in range(8):  # eight small bright white dots, well apart
        y, x = 15 + (i // 4) * 50, 15 + (i % 4) * 30
        crop[y:y + 3, x:x + 3] = 255
    flags, points = health.analyze(crop)
    assert flags["white_spots"]
    assert len(points) >= 5


def test_health_pale_crop_flagged_pale():
    flags, _ = health.analyze(np.full((64, 64, 3), 120, np.uint8))  # grey = no saturation
    assert flags["pale_color"]


def test_water_green_tint():
    frame = np.zeros((64, 64, 3), np.uint8)
    frame[..., 1] = 200  # BGR: strong green
    frame[..., 0] = frame[..., 2] = 50
    assert check_water(frame)[0] == "green"


def test_water_flat_frame_is_cloudy():
    assert check_water(np.full((64, 64, 3), 128, np.uint8))[0] == "cloudy"


def test_species_info_unknown_is_generic():
    assert species_db.info("Not a fish") is species_db.GENERIC


def test_species_prompts_end_with_generic_fish():
    p = species_db.prompts()
    assert p[-1] == "fish"
    assert len(p) == len(species_db.SPECIES) + 1


def test_tall_bodied_species_ignore_tilted():
    for name in species_db.TALL_BODIED & set(species_db.SPECIES):
        assert "tilted" in species_db.SPECIES[name]["normal"]


def test_name_from_label():
    assert species_db.name_from_label(None) is None
    assert species_db.name_from_label("fish") is None
    some = next(iter(species_db.SPECIES))
    assert species_db.name_from_label(species_db.SPECIES[some]["prompt"]) == some
