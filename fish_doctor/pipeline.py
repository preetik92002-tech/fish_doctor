"""Main pipeline: detect -> identify -> health check -> annotate.

A fish is "checked" after we have seen BOTH of its sides for enough frames.
Checked fish keep their verdict and a tick mark. If a checked fish leaves and
comes back, a colour signature re-matches it, so it is not checked again.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import annotate, health, species_db
from .disease import DiseaseModel
from .motion import BEHAVIOUR, MotionPredictor
from .species import SpeciesClassifier
from .water import check_water


@dataclass
class FishState:
    uid: int
    sig: np.ndarray
    species_votes: Counter = field(default_factory=Counter)
    sides: Counter = field(default_factory=Counter)  # frames seen per side: L / R
    flag_counts: Counter = field(default_factory=Counter)
    behaviour_counts: Counter = field(default_factory=Counter)
    disease_counts: Counter = field(default_factory=Counter)
    frames: int = 0
    checked: bool = False
    issues: list[str] = field(default_factory=list)

    @property
    def species(self) -> str:
        return self.species_votes.most_common(1)[0][0] if self.species_votes else "Unknown fish"


def _signature(crop: np.ndarray) -> np.ndarray:
    """Colour histogram used to recognise the same fish after it re-appears."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten()


class FishDoctor:
    def __init__(self, detector, species: SpeciesClassifier | None = None,
                 disease: DiseaseModel | None = None, side_frames: int = 10,
                 min_frames: int = 30, match_threshold: float = 0.9, max_width: int = 960):
        self.max_width = max_width
        self.detector = detector
        self.species = species or SpeciesClassifier()
        self.disease = disease or DiseaseModel()
        self.motion = MotionPredictor()
        self.side_frames = side_frames  # frames needed per side
        self.min_frames = min_frames
        self.match_threshold = match_threshold
        self.fish: dict[int, FishState] = {}
        self.track_to_uid: dict[int, int] = {}
        self.frame_no = 0
        self.water = ("good", "Water not checked yet")

    # ------------------------------------------------------------ identity
    def _uid_for(self, track_id: int, crop: np.ndarray) -> int:
        if track_id in self.track_to_uid:
            return self.track_to_uid[track_id]
        sig = _signature(crop)
        for st in self.fish.values():  # re-match against already-checked fish
            if st.checked and cv2.compareHist(st.sig, sig, cv2.HISTCMP_CORREL) > self.match_threshold:
                self.track_to_uid[track_id] = st.uid
                return st.uid
        uid = len(self.fish) + 1
        self.fish[uid] = FishState(uid=uid, sig=sig)
        self.track_to_uid[track_id] = uid
        return uid

    # ------------------------------------------------------------- checking
    def _verdict(self, st: FishState) -> list[str]:
        """Turn the accumulated counts into a list of issues (empty = healthy)."""
        issues = []
        known = species_db.info(st.species)  # what is normal for this species
        for key, n in st.flag_counts.items():
            if key in known["natural"]:
                continue  # natural pattern (e.g. angelfish stripes), not disease
            if n / max(st.frames, 1) > 0.4:
                issues.append(health.CHECKS[key])
        for name, n in st.disease_counts.items():
            if n >= 3:
                issues.append(f"Model detected: {name}")
        for key, n in st.behaviour_counts.items():
            if key in known["normal"]:
                continue  # normal habit (e.g. corydoras live at the bottom)
            if n / max(st.frames, 1) > 0.5:
                issues.append(BEHAVIOUR[key])
        return issues

    def process(self, frame: np.ndarray):
        """Analyse one BGR frame. Returns (annotated_frame, summary_dict)."""
        self.frame_no += 1
        if frame.shape[1] > self.max_width:  # shrink big frames: faster, uses less memory
            scale = self.max_width / frame.shape[1]
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if self.frame_no % 30 == 1:
            self.water = check_water(frame)
        out = frame.copy()
        h_img = frame.shape[0]

        for tid, box in self.detector.detect(frame):
            x1, y1, x2, y2 = [max(int(v), 0) for v in box]
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            st = self.fish[self._uid_for(tid, crop)]
            center = ((x1 + x2) / 2, (y1 + y2) / 2)

            # Side of the body facing the camera: a fish moving left shows its left side.
            track = self.motion.tracks.get(tid)
            if track and track.hist:
                dx = center[0] - track.hist[-1][0]
                if abs(dx) > 2:
                    st.sides["L" if dx < 0 else "R"] += 1
            self.motion.update(tid, center)
            predicted = self.motion.predict(tid)

            points: list[tuple[int, int]] = []
            if not st.checked:  # checked fish are not analysed again
                st.frames += 1
                hint = species_db.name_from_label(getattr(self.detector, "labels", {}).get(tid))
                if hint:  # species guess from the YOLO-World prompt, every frame
                    st.species_votes[hint] += 1
                elif st.frames % 10 == 1 and self.species.model is not None:
                    st.species_votes[self.species.predict(crop)] += 1
                flags, points = health.analyze(crop)
                for k, v in flags.items():
                    st.flag_counts[k] += int(v)
                for k, v in self.motion.behaviour(tid, h_img).items():
                    st.behaviour_counts[k] += int(v)
                if st.frames % 5 == 0:
                    for name, _, b in self.disease.detect(crop):
                        st.disease_counts[name] += 1
                        points.append(((b[0] + b[2]) // 2, (b[1] + b[3]) // 2))
                if (st.sides["L"] >= self.side_frames and st.sides["R"] >= self.side_frames
                        and st.frames >= self.min_frames):
                    st.checked = True
                    st.issues = self._verdict(st)

            if st.checked:
                color = annotate.RED if st.issues else annotate.GREEN
                status = "NEEDS ATTENTION" if st.issues else "HEALTHY"
                lines = [f"#{st.uid} {st.species}", f"{status} - CHECKED"] + st.issues[:2]
                points = []
            else:
                color = annotate.YELLOW
                lines = [f"#{st.uid} {st.species}", "Checking...",
                         f"Left {min(st.sides['L'], self.side_frames)}/{self.side_frames}  "
                         f"Right {min(st.sides['R'], self.side_frames)}/{self.side_frames}"]
            annotate.draw_fish(out, (x1, y1, x2, y2), color, lines, st.checked, points, predicted)

        n_checked = sum(s.checked for s in self.fish.values())
        n_sick = sum(bool(s.issues) for s in self.fish.values())
        annotate.draw_panel(out, self.water, len(self.fish), n_checked, n_sick)
        return out, self.report()

    def report(self) -> list[dict]:
        """One row per fish, used by the web app and the CLI summary."""
        return [
            {"id": s.uid, "species": s.species, "checked": s.checked,
             "status": ("Needs attention" if s.issues else "Healthy") if s.checked else "Checking",
             "issues": "; ".join(s.issues),
             # Species care info so the owner can compare with their water test.
             "ideal_temp_c": "{}-{}".format(*species_db.info(s.species)["temp_c"]),
             "ideal_ph": "{}-{}".format(*species_db.info(s.species)["ph"]),
             "watch_for": ", ".join(species_db.info(s.species)["watch"])}
            for s in self.fish.values()
            if s.checked or s.frames >= 10  # hide short-lived noise tracks (e.g. moving plants)
        ]
