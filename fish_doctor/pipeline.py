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
from .clip_disease import ClipDiseaseScreen
from .disease import DiseaseModel
from .motion import BEHAVIOUR, MotionPredictor
from .species import SpeciesClassifier
from .water import check_water

# Behaviours that happen in short bursts rather than all the time.
EPISODIC = {"flashing", "whirling", "bumping", "erratic"}


@dataclass
class FishState:
    uid: int
    sig: np.ndarray
    species_votes: Counter = field(default_factory=Counter)
    sides: Counter = field(default_factory=Counter)  # frames seen per side: L / R
    flag_counts: Counter = field(default_factory=Counter)
    behaviour_counts: Counter = field(default_factory=Counter)
    disease_counts: Counter = field(default_factory=Counter)
    clip_counts: Counter = field(default_factory=Counter)  # CLIP screen hits per disease
    clip_runs: int = 0
    disease_runs: int = 0
    frames: int = 0
    checked: bool = False
    issues: list[str] = field(default_factory=list)
    last_seen: int = -10**9          # frame number when this fish was last in view
    last_center: tuple | None = None  # where it was last seen (for re-linking lost tracks)
    size: float = 50.0               # body length in px (box long side)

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
        self.disease_per_frame = 3  # cap on disease-model crops per frame (keeps latency flat)
        self.detector = detector
        self.species = species or SpeciesClassifier()
        self.disease = disease or DiseaseModel()
        # Zero-shot CLIP disease screen, reusing YOLO-World's CLIP (None for other detectors).
        self.clip_screen = ClipDiseaseScreen.from_detector(detector)
        self.motion = MotionPredictor()
        self.side_frames = side_frames  # frames needed per side
        self.min_frames = min_frames
        self.match_threshold = match_threshold
        self.reid_gap = 75     # frames a lost fish can still be re-linked (~3 s at 25 fps)
        self.reid_corr = 0.6   # colour similarity needed when position also agrees
        self.reid_merges = 0   # how many ID switches were repaired (for reports)
        self.fish: dict[int, FishState] = {}
        self.track_to_uid: dict[int, int] = {}
        self.frame_no = 0
        self.water = ("good", "Water not checked yet")

    # ------------------------------------------------------------ identity
    def _uid_for(self, track_id: int, crop: np.ndarray, center=None, size: float = 50.0) -> int:
        """Map a tracker id to a fish (patient) id.

        A tracker often gives one fish a NEW id after it hides behind a plant or crosses
        another fish (an "ID switch"). Before opening a new patient file we try to hand
        the new track to an existing fish:
          1. a recently lost fish (checked or not) near the same place with similar colours
             -> motion gating + appearance, a light version of DeepSORT-style re-ID;
          2. any checked fish with very similar colours (it swam away and came back).
        Fish already seen in this frame are never matched (two tracks can't be one fish).
        """
        if track_id in self.track_to_uid:
            return self.track_to_uid[track_id]
        sig = _signature(crop)
        best, best_score = None, 0.0
        for st in self.fish.values():
            if st.last_seen == self.frame_no:
                continue
            corr = cv2.compareHist(st.sig, sig, cv2.HISTCMP_CORREL)
            gap = self.frame_no - st.last_seen
            if center is not None and st.last_center is not None and 0 < gap <= self.reid_gap:
                dist = float(np.hypot(center[0] - st.last_center[0], center[1] - st.last_center[1]))
                reach = 1.5 * max(st.size, size) + 4.0 * gap  # how far a fish can swim in `gap` frames
                if dist < reach and corr > self.reid_corr:
                    score = corr + 0.5 * (1 - dist / reach)
                    if score > best_score:
                        best, best_score = st, score
                    continue
            if st.checked and corr > self.match_threshold and corr + 0.1 > best_score:
                best, best_score = st, corr + 0.1
        if best is not None:
            self.track_to_uid[track_id] = best.uid
            self.reid_merges += 1
            return best.uid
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
            if n >= 2:  # seen in 2 of up to 6 screens
                issues.append(f"Model detected: {name}")
        # CLIP screen: the disease must win in at least 40% of screens (min 2) to count.
        for key, n in st.clip_counts.items():
            if n >= max(2, 0.4 * st.clip_runs) or (st.clip_runs == 1 and n == 1):
                issues.append(f"Possible {ClipDiseaseScreen.label(key)} (AI screen)")
        # Model findings first: the label on screen only has room for two lines.
        issues.sort(key=lambda s: not s.startswith(("Model", "Possible")))
        for key, n in st.behaviour_counts.items():
            if key in known["normal"]:
                continue  # normal habit (e.g. corydoras live at the bottom)
            # Short events (a flash, a bump) count with less time; habits need most of it.
            limit = 0.15 if key in EPISODIC else 0.5
            if n / max(st.frames, 1) > limit:
                issues.append(BEHAVIOUR[key])
        return issues

    def check_photo(self, image: np.ndarray):
        """Analyse a single photo. Only one side is visible, so the verdict is marked
        as a quick check. Behaviour checks need video and are skipped.
        Returns (annotated_image, rows)."""
        if max(image.shape[:2]) > self.max_width:
            s = self.max_width / max(image.shape[:2])
            image = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        out, rows = image.copy(), []
        water = check_water(image)
        detect = getattr(self.detector, "detect_once", self.detector.detect)
        dets = detect(image)
        if not dets:
            # Close-up photos of one fish are often missed: treat the whole photo as the fish.
            h, w = image.shape[:2]
            dets = [(0, (0, 0, w, h))]
        for i, (tid, box) in enumerate(dets, start=1):
            x1, y1, x2, y2 = [max(int(v), 0) for v in box]
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            st = FishState(uid=i, sig=_signature(crop), frames=1)
            hint = species_db.name_from_label(getattr(self.detector, "labels", {}).get(tid))
            if hint:
                st.species_votes[hint] += 1
            elif self.species.model is not None:
                st.species_votes[self.species.predict(crop)] += 1
            flags, points = health.analyze(crop)
            for k, v in flags.items():
                st.flag_counts[k] += int(v)
            if self.clip_screen:
                st.clip_runs = 1
                hit = self.clip_screen.screen(crop)
                if hit:
                    st.clip_counts[hit[0]] += 1
            for name, _, b in self.disease.detect(crop):
                st.disease_counts[name] += 3  # one photo = one strong vote
                points.append(((b[0] + b[2]) // 2, (b[1] + b[3]) // 2))
            st.issues = self._verdict(st)
            color = annotate.RED if st.issues else annotate.GREEN
            status = "NEEDS ATTENTION" if st.issues else "LOOKS HEALTHY"
            annotate.draw_fish(out, (x1, y1, x2, y2), color,
                               [f"#{i} {st.species}", status] + st.issues[:2], False, points)
            st.checked = True
            rows.append(self._row(st))
        annotate.draw_panel(out, water, len(rows), len(rows), sum(bool(r["issues"]) for r in rows))
        self.water = water
        return out, rows

    def process(self, frame: np.ndarray):
        """Analyse one BGR frame. Returns (annotated_frame, summary_dict)."""
        self.frame_no += 1
        # Shrink big frames by their LONG side, so portrait phone videos are not left huge.
        if max(frame.shape[:2]) > self.max_width:
            scale = self.max_width / max(frame.shape[:2])
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if self.frame_no % 30 == 1:
            self.water = check_water(frame)
        out = frame.copy()
        h_img = frame.shape[0]
        pending: list[tuple[FishState, np.ndarray]] = []  # crops waiting for the disease model

        for tid, box in self.detector.detect(frame):
            x1, y1, x2, y2 = [max(int(v), 0) for v in box]
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            size = float(max(x2 - x1, y2 - y1))
            st = self.fish[self._uid_for(tid, crop, center, size)]
            st.last_seen, st.last_center = self.frame_no, center
            st.size = 0.8 * st.size + 0.2 * size if st.frames else size
            if st.frames % 15 == 0:  # slowly adapt the colour signature (light, pose changes)
                st.sig = (0.8 * st.sig + 0.2 * _signature(crop)).astype(np.float32)

            # Side of the body facing the camera: a fish moving left shows its left side.
            track = self.motion.tracks.get(tid)
            if track and track.hist:
                dx = center[0] - track.hist[-1][0]
                if abs(dx) > 2:
                    st.sides["L" if dx < 0 else "R"] += 1
            self.motion.update(tid, center, (x2 - x1, y2 - y1))  # box size -> body tilt / flips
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
                normal = species_db.info(st.species)["normal"]
                live = []  # strange movement seen right now, shown while checking
                for k, v in self.motion.behaviour(tid, h_img, frame.shape[1]).items():
                    st.behaviour_counts[k] += int(v)
                    if v and k not in normal:
                        live.append(BEHAVIOUR[k].split(" (")[0])
                # CLIP is slow on CPU: every 10th frame, at most 4 screens per fish.
                if self.clip_screen and st.frames % 10 == 3 and st.clip_runs < 4:
                    st.clip_runs += 1
                    hit = self.clip_screen.screen(crop)
                    if hit:
                        st.clip_counts[hit[0]] += 1
                # Disease model: every 5th frame, at most 6 times per fish (it is the slowest step).
                # Crops are collected and screened together after the loop (one batched call).
                if st.frames % 5 == 0 and st.disease_runs < 6 and self.disease.model is not None:
                    pending.append((st, crop))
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
                if live:
                    color = annotate.ORANGE
                    lines.append("Seen: " + live[0])
            annotate.draw_fish(out, (x1, y1, x2, y2), color, lines, st.checked, points, predicted)

        # One batched disease-model call for every fish due a screen in this frame.
        # At most `disease_per_frame` crops, least-screened fish first, so no frame stalls.
        pending = sorted(pending, key=lambda p: p[0].disease_runs)[: self.disease_per_frame]
        if pending:
            for st, _ in pending:
                st.disease_runs += 1
            for (st, _), found in zip(pending, self.disease.detect_batch([c for _, c in pending])):
                for name, _, _ in found:
                    st.disease_counts[name] += 1
                if st.checked:  # verdict was given this frame: include the new findings
                    st.issues = self._verdict(st)

        n_checked = sum(s.checked for s in self.fish.values())
        n_sick = sum(bool(s.issues) for s in self.fish.values())
        annotate.draw_panel(out, self.water, len(self.fish), n_checked, n_sick)
        return out, self.report()

    def report(self) -> list[dict]:
        """One row per fish, used by the web app and the CLI summary."""
        return [self._row(s) for s in self.fish.values()
                if s.checked or s.frames >= 10]  # hide short-lived noise tracks (e.g. moving plants)

    @staticmethod
    def _row(s: FishState) -> dict:
        known = species_db.info(s.species)
        return {
            "id": s.uid, "species": s.species, "checked": s.checked,
            "status": ("Needs attention" if s.issues else "Healthy") if s.checked else "Checking",
            "issues": "; ".join(s.issues),
            # Species care info so the owner can compare with their water test.
            "ideal_temp_c": "{}-{}".format(*known["temp_c"]),
            "ideal_ph": "{}-{}".format(*known["ph"]),
            "watch_for": ", ".join(known["watch"]),
        }
