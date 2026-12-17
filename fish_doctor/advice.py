"""Plain-language advice shown to fish owners for each finding.

Keys match the issue text produced by health.CHECKS, motion.BEHAVIOUR and
water.check_water. This is general first-aid guidance, not veterinary advice.
"""
from __future__ import annotations

ADVICE = {
    "White spots": "Looks like Ich (white spot). Raise temperature slowly to 28-30 C if the species allows, "
                   "add an Ich treatment, and treat the whole tank, not one fish.",
    "Red patches": "Possible injury or ulcer. Test ammonia and nitrite, do a 25% water change, "
                   "and move the fish to a hospital tank if the patch grows.",
    "Pale or dull colour": "Often stress. Check temperature, pH and tank mates, and keep lights low for a day.",
    "Large white-grey patch": "Possible fungus or columnaris. Isolate the fish and use an antifungal "
                              "or antibacterial treatment.",
    "Dark patches": "Possible ammonia burn. Test ammonia now and do a water change if it is above 0.",
    "Barely moving": "Lethargy. Check temperature and oxygen. Watch if the fish still eats.",
    "Erratic darting": "Sudden darting can mean a water shock, parasites or a bully. Test water first.",
    "Flashing": "Itchy fish scratch on objects. Usually Ich, velvet, flukes or ammonia. Test water and look for spots.",
    "Spinning": "Spinning can mean poisoning or a nerve problem. Test water and isolate the fish.",
    "Bumping": "May not see well. Check the eyes for cloudiness or swelling. Keep the water very clean.",
    "Swimming tilted": "Swim bladder trouble is likely. Fast 2-3 days, then feed a skinned pea.",
    "Shimmying": "Often cold or soft water. Check heater, pH and hardness.",
    "Glass surfing": "A stress sign. Check tank size, hiding places, bullies and water.",
    "Stays at surface": "Gasping at the surface usually means low oxygen. Add an air stone and check the filter.",
    "Stuck at bottom": "Can mean stress, swim bladder trouble or illness. Check water and feeding.",
    "Possible": "The AI screen thinks it sees this disease. Look closely at the fish and follow the steps below.",
    "Model detected": "The disease model found a sign. Isolate the fish and confirm with a vet or fish expert.",
    "Green tint": "Algae. Reduce light hours, avoid overfeeding and clean the glass.",
    "Low sharpness": "Cloudy water. Often a bacterial bloom or overfeeding. Do a water change and check the filter.",
}

# ---------------------------------------------------------------------------
# Symptom guide: used for behaviours the camera detects AND for the manual
# symptom checker in the app (things an owner notices but a camera cannot).
# Each entry: what it looks like, likely causes, and what to do, in order.
# ---------------------------------------------------------------------------
SYMPTOMS: dict[str, dict] = {
    "flashing": {
        "title": "Flashing / scratching / rubbing on rocks, sand or glass",
        "looks_like": "Fish darts and turns on its side to scrape its body against objects.",
        "causes": ["Ich (white spot) or velvet parasites", "Gill or skin flukes",
                   "Ammonia or nitrite irritating the skin", "Sudden pH change"],
        "steps": ["Test ammonia, nitrite, nitrate and pH today.",
                  "Do a 25-30% water change with dechlorinated water at the same temperature.",
                  "Look closely for white dots (Ich) or gold dust (velvet) on fins and body.",
                  "If spots: treat the whole tank with an Ich/velvet medicine "
                  "(e.g. malachite green or methylene blue products) and follow the label.",
                  "If no spots but flashing continues 2-3 days: treat for flukes (praziquantel).",
                  "Remove carbon from the filter while medicating; keep good aeration."],
    },
    "whirling": {
        "title": "Spinning or swimming in circles",
        "looks_like": "Fish keeps turning in tight loops or corkscrews.",
        "causes": ["Ammonia or nitrite poisoning", "Nervous system infection (e.g. bacterial, whirling disease)",
                   "Swim bladder damage", "Injury from a fight or a fall"],
        "steps": ["Test water now; do a large (40-50%) water change if ammonia or nitrite is above 0.",
                  "Move the fish to a quiet hospital tank with low light.",
                  "Do not feed for 24 hours, then feed small amounts.",
                  "If it does not improve in 2-3 days, ask a fish vet; nerve problems are hard to treat."],
    },
    "bumping": {
        "title": "Bumping into glass or decor, missing food (poor vision / blindness)",
        "looks_like": "Fish swims into objects, misses food it should see, stays in one place.",
        "causes": ["Cloudy eye from poor water or bacteria", "Popeye (swollen eye)",
                   "Eye injury", "Old age or cataracts", "Eye flukes or parasites"],
        "steps": ["Look at the eyes: cloudy, white, swollen or bulging?",
                  "Test water and do a 25% water change; clean water alone often clears cloudy eye.",
                  "Cloudy eye: add aquarium salt if the species tolerates it (1 tsp per 5 L).",
                  "Popeye or injury: hospital tank and an antibacterial treatment.",
                  "A blind fish can live well: feed at the same spot every day, "
                  "do not move decor, and keep calm tank mates."],
    },
    "tilted": {
        "title": "Swimming tilted, upside down, head-down or floating",
        "looks_like": "Fish struggles to stay level, floats at top or sinks to bottom.",
        "causes": ["Swim bladder disorder (constipation, overfeeding, dry food swelling)",
                   "Bacterial infection", "Cold water", "Dropsy (swollen body, scales sticking out)"],
        "steps": ["Stop feeding for 2-3 days.",
                  "Then feed a skinned, cooked pea or soaked food in small amounts.",
                  "Lower the water level in a hospital tank so the fish can reach the surface.",
                  "Keep the temperature at the top of the species range.",
                  "If the body is swollen and scales stick out like a pine cone (dropsy): "
                  "isolate at once and use an antibacterial treatment; ask a vet."],
    },
    "shimmying": {
        "title": "Shimmying (wiggling in place without moving forward)",
        "looks_like": "Fish sways side to side like it is swimming, but stays in one spot.",
        "causes": ["Water too cold", "Low hardness or wrong pH (common in mollies)",
                   "Ammonia or nitrite", "Stress"],
        "steps": ["Check the temperature and heater.",
                  "Test pH, GH/KH, ammonia and nitrite.",
                  "Do a 25% water change; for livebearers add mineral salts if hardness is low.",
                  "Keep lights low and the tank quiet for a few days."],
    },
    "glass_surfing": {
        "title": "Glass surfing (swimming up and down along the glass)",
        "looks_like": "Fish keeps swimming up and down against one side of the tank.",
        "causes": ["Stress from a new tank", "Tank too small or crowded",
                   "Bullying by tank mates", "Poor water quality", "Seeing its own reflection"],
        "steps": ["Test water and do a water change if needed.",
                  "Check tank size and stocking for this species.",
                  "Add plants or decor for hiding places.",
                  "Watch for bullies and separate them.",
                  "Turn off bright room lights behind the tank to cut reflections."],
    },
    "surface": {
        "title": "Gasping at the surface",
        "looks_like": "Fish stay at the top with mouths opening fast.",
        "causes": ["Low oxygen (warm water, weak filter flow)", "Ammonia or nitrite poisoning",
                   "Gill parasites or gill damage"],
        "steps": ["Add an air stone or point the filter outlet at the surface right away.",
                  "Test ammonia and nitrite; do a 30-50% water change if above 0.",
                  "Lower the temperature a little if it is high (warm water holds less oxygen).",
                  "Clean the filter in old tank water (not tap water)."],
    },
    "bottom": {
        "title": "Sitting at the bottom, not moving",
        "looks_like": "A mid-water fish rests on the bottom for long times.",
        "causes": ["Poor water quality", "Cold water", "Illness or old age", "Stress"],
        "steps": ["Test water and check the temperature.",
                  "Look for other signs: spots, red streaks, clamped fins, bloating.",
                  "Do a 25% water change.",
                  "If the fish also stops eating, move it to a hospital tank."],
    },
    "lethargic": {
        "title": "Lethargic, hiding, not eating",
        "looks_like": "Fish hardly moves, hides, or ignores food.",
        "causes": ["Water quality problem", "Wrong temperature", "Internal parasites or infection", "Bullying"],
        "steps": ["Test water and temperature first.",
                  "Do a 25% water change.",
                  "Offer a favourite food (e.g. frozen bloodworm).",
                  "If thin and not eating for 3+ days, treat for internal parasites and ask a vet."],
    },
    "erratic": {
        "title": "Erratic, panicked darting",
        "looks_like": "Fish shoots around the tank suddenly, sometimes jumping.",
        "causes": ["Sudden water change (temperature, pH, chlorine)", "Parasites", "Being chased",
                   "Toxins (sprays, soap, metal)"],
        "steps": ["Check that new water was dechlorinated and at the same temperature.",
                  "Test water; do a water change if anything is off.",
                  "Check for bullies and cover the tank if fish jump.",
                  "Make sure no sprays, soap or perfume reached the tank."],
    },
    # ---- symptoms only an owner can see clearly (used by the symptom checker) ----
    "clamped_fins": {
        "title": "Clamped fins (fins held tight against the body)",
        "looks_like": "Fins are folded instead of spread out.",
        "causes": ["Stress or poor water", "Parasites", "Cold water"],
        "steps": ["Test water and do a 25% water change.", "Check temperature.",
                  "Look for spots or slime; treat if found."],
    },
    "fast_gills": {
        "title": "Breathing fast / red or swollen gills",
        "looks_like": "Gill covers move very fast, gills look red or stay open.",
        "causes": ["Ammonia or nitrite burn", "Low oxygen", "Gill flukes"],
        "steps": ["Add aeration now.", "Test ammonia and nitrite; large water change if above 0.",
                  "If it continues with clean water, treat for gill flukes (praziquantel)."],
    },
    "cloudy_eye": {
        "title": "Cloudy, white or bulging eyes",
        "looks_like": "Eye looks milky, or sticks out of the head (popeye).",
        "causes": ["Poor water quality", "Bacterial infection", "Injury"],
        "steps": ["Water change and keep water very clean for a week.",
                  "Hospital tank with antibacterial treatment if it gets worse.",
                  "Epsom salt bath can reduce swelling in popeye (ask a fish store for dosage)."],
    },
    "torn_fins": {
        "title": "Torn, ragged or shrinking fins",
        "looks_like": "Fin edges look frayed, white or are getting shorter.",
        "causes": ["Fin rot (bacteria) from poor water", "Fin nipping by tank mates"],
        "steps": ["Water change and test water.", "Separate fin nippers.",
                  "If edges are white or black and shrinking, use an antibacterial treatment."],
    },
    "stringy_poop": {
        "title": "Long white stringy poop, thin belly",
        "looks_like": "White or clear poop hanging from the fish; it gets thinner.",
        "causes": ["Internal parasites", "Bacterial infection", "Poor diet"],
        "steps": ["Feed a varied diet.", "Treat with an internal parasite medicine "
                  "(e.g. metronidazole or praziquantel food) if it continues.",
                  "Quarantine new fish in future."],
    },
    "white_cotton": {
        "title": "White cotton-like growth",
        "looks_like": "Fluffy white tufts on the body, mouth or fins.",
        "causes": ["Fungus", "Columnaris (mouth fungus, bacterial)"],
        "steps": ["Isolate the fish.", "Use an antifungal or antibacterial treatment as the label says.",
                  "Lower the temperature slightly for columnaris (it spreads faster in warm water)."],
    },
}

SYMPTOMS.update({
    "hole_in_head": {
        "title": "Hole in the head (HITH) / head pits",
        "looks_like": "Small pits or holes on the head and face, sometimes with white stringy discharge.",
        "causes": ["Hexamita parasite", "Poor water (high nitrate)", "Poor diet (low vitamins/minerals)",
                   "Activated carbon (suspected link)"],
        "steps": ["Test nitrate; keep it below 20 ppm with regular water changes.",
                  "Feed a varied, vitamin-rich diet; add soaked vitamin drops to food.",
                  "Treat with metronidazole (in food works best) for Hexamita.",
                  "Remove activated carbon from the filter.",
                  "Common in discus, oscars and other cichlids: act early, pits can scar."],
    },
    "columnaris": {
        "title": "Columnaris (cotton mouth / saddleback)",
        "looks_like": "Grey-white patches on mouth, fins or a saddle band on the back; spreads fast.",
        "causes": ["Flavobacterium columnare bacteria", "Stress and poor water", "Warm water speeds it up"],
        "steps": ["Isolate the fish at once; it is contagious.",
                  "Lower the temperature a little (to the low end of the species range).",
                  "Treat with an antibacterial for columnaris (e.g. kanamycin or furan-2), as the label says.",
                  "Add aquarium salt if the species tolerates it.",
                  "Water change in the main tank and watch the other fish closely."],
    },
    "fin_rot": {
        "title": "Fin rot / tail rot",
        "looks_like": "Fin or tail edges ragged, white or black, and getting shorter.",
        "causes": ["Bacteria from poor water", "Fin nipping that got infected", "Stress"],
        "steps": ["Test water and do a 25-30% water change; repeat every 2-3 days.",
                  "Remove fin-nipping tank mates.",
                  "Mild: clean water and aquarium salt are often enough.",
                  "If it reaches the body or gets red: antibacterial treatment in a hospital tank.",
                  "Healthy fins grow back as clear tissue in a few weeks."],
    },
    "popeye": {
        "title": "Popeye (bulging eye)",
        "looks_like": "One or both eyes swell and stick out of the head.",
        "causes": ["Bacterial infection from poor water", "Injury (one eye)", "Internal infection (both eyes)"],
        "steps": ["Water change and keep the water very clean.",
                  "Epsom salt in a hospital tank can reduce swelling (about 1 tbsp per 20 L).",
                  "Both eyes swollen: antibacterial treatment; it may be internal.",
                  "Remove sharp decor if it is one eye from an injury."],
    },
    "ich": {
        "title": "Ich / white spot",
        "looks_like": "Many tiny white dots like salt on body and fins; fish scratch on objects.",
        "causes": ["Ichthyophthirius parasite", "Brought in by new fish or plants", "Stress or temperature drop"],
        "steps": ["Treat the whole tank, not one fish.",
                  "Raise temperature slowly to 28-30 C if the species allows (speeds up the parasite cycle).",
                  "Use an Ich medicine (malachite green / formalin, or salt for tolerant species).",
                  "Keep treating 3 days after the last spot is gone.",
                  "Quarantine new fish for 2-4 weeks in future."],
    },
    "velvet": {
        "title": "Velvet (gold dust)",
        "looks_like": "A fine gold or rusty dust on the skin; best seen with a torch from the side.",
        "causes": ["Oodinium parasite", "Stress, poor water"],
        "steps": ["Turn lights off or cover the tank for a week (the parasite needs light).",
                  "Treat the whole tank with a copper-based velvet medicine (not with shrimp or snails).",
                  "Raise temperature slightly if the species allows.",
                  "Act fast; velvet can kill within days."],
    },
    "dropsy": {
        "title": "Dropsy (swollen body, pine-cone scales)",
        "looks_like": "Body bloated, scales stick out like a pine cone, eyes may bulge.",
        "causes": ["Kidney failure from bacterial infection", "Long-term poor water"],
        "steps": ["Isolate the fish at once.",
                  "Epsom salt bath (about 1 tbsp per 20 L) to draw out fluid.",
                  "Broad-spectrum antibacterial in food or water.",
                  "Sadly often fatal once scales stick out; check water for the other fish."],
    },
    "ulcer": {
        "title": "Ulcers / red sores",
        "looks_like": "Red open wounds or sores on the body.",
        "causes": ["Aeromonas or other bacteria", "Injury that got infected", "Poor water"],
        "steps": ["Hospital tank with clean water.",
                  "Antibacterial treatment as the label says.",
                  "Test water in the main tank and do a water change."],
    },
    "parasites": {
        "title": "Anchor worm / fish lice",
        "looks_like": "Thin worms sticking out of the skin, or flat round lice on the body.",
        "causes": ["External crustacean parasites, often from ponds or new fish"],
        "steps": ["Remove visible worms gently with tweezers at the base (ask a fish store for help).",
                  "Treat the tank with an anti-parasite product for crustaceans.",
                  "Quarantine new fish."],
    },
    "fungus": {
        "title": "Fungus (cotton wool)",
        "looks_like": "Fluffy white tufts on skin, fins or wounds.",
        "causes": ["Saprolegnia fungus on injured or stressed fish", "Poor water"],
        "steps": ["Isolate the fish.", "Antifungal treatment (e.g. methylene blue) as the label says.",
                  "Water change and check for injuries or fighting."],
    },
})

# CLIP disease keys -> symptom guide keys.
CLIP_GUIDE = {"hole_in_head": "hole_in_head", "fungus": "fungus", "cloudy_eye": "cloudy_eye",
              "popeye": "popeye", "columnaris": "columnaris", "fin_rot": "fin_rot", "ich": "ich",
              "velvet": "velvet", "dropsy": "dropsy", "ulcer": "ulcer", "parasites": "parasites"}

# Trained disease model class (disease.CLASS_NAMES) -> symptom guide key.
MODEL_GUIDE = {
    "Bacterial disease (Aeromoniasis)": "ulcer",
    "Bacterial gill disease": "fast_gills",
    "Bacterial red disease": "ulcer",
    "Fungal disease (Saprolegniasis)": "fungus",
    "Parasitic disease": "parasites",
    "White tail disease": "fin_rot",
    "Ich": "ich", "Fin rot": "fin_rot", "Fungus": "fungus", "Columnaris": "columnaris",
    "Popeye": "popeye", "Ulcer": "ulcer", "Hole in the head": "hole_in_head", "Dropsy": "dropsy",
    # merged crop classifier (training notebook, Part E)
    "Red disease": "ulcer", "Gill disease": "fast_gills", "Parasites": "parasites",
    "White tail": "fin_rot", "Velvet": "velvet", "Cloudy eye": "cloudy_eye",
}

# Colour-check issue text (health.CHECKS) -> symptom guide key.
HEALTH_GUIDE = {"White spots": "ich", "Large white-grey patch": "columnaris",
                "Red patches": "ulcer"}

# Maps behaviour keys from motion.BEHAVIOUR to their guide entry (same keys).
BEHAVIOUR_GUIDE = {k: SYMPTOMS[k] for k in
                   ["flashing", "whirling", "bumping", "tilted", "shimmying", "glass_surfing",
                    "surface", "bottom", "lethargic", "erratic"]}


def guide_for_issue(text: str) -> dict | None:
    """Find the symptom guide for an on-screen behaviour text, if any."""
    from .motion import BEHAVIOUR

    from .clip_disease import DISEASES

    for key, label in BEHAVIOUR.items():
        if text == label:
            return BEHAVIOUR_GUIDE.get(key)
    for name, key in MODEL_GUIDE.items():  # trained disease model findings
        if text == f"Model detected: {name}":
            return SYMPTOMS[key]
    for prefix, key in HEALTH_GUIDE.items():  # colour-check findings
        if text.startswith(prefix):
            return SYMPTOMS[key]
    for key, (name, _) in DISEASES.items():  # "Possible <name> (AI screen)"
        if key in CLIP_GUIDE and text.startswith(f"Possible {name}"):
            return SYMPTOMS[CLIP_GUIDE[key]]
    return None


DISCLAIMER = ("Fish Doctor is an AI helper, not a vet. It can miss problems and give false alarms. "
              "Always confirm with a water test kit and, for sick fish, a vet or fish expert.")


def for_issue(text: str) -> str:
    """Return advice for one issue string, or a general tip."""
    for key, tip in ADVICE.items():
        if text.startswith(key):
            return tip
    return "Watch this fish closely and test your water."
