"""Fish Doctor web app for fish owners.

Three ways to check fish:
  1. Upload a video of the tank (best: both sides of each fish are checked).
  2. Upload a photo (quick check, one side only).
  3. Take a photo with the phone / laptop camera.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import os
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from fish_doctor import FishDoctor, advice
from fish_doctor.detector import WorldDetector, YoloDetector
from fish_doctor.disease import DiseaseModel
from fish_doctor.species import SpeciesClassifier
from fish_doctor.species_db import SPECIES

MAX_MB = int(os.getenv("FISH_MAX_MB", "200"))      # upload limit per file
MAX_SECONDS = int(os.getenv("FISH_MAX_SECONDS", "180"))  # longest video we process

st.set_page_config(page_title="Fish Doctor", page_icon="🐟", layout="wide")


# ------------------------------------------------------------------ models
@st.cache_resource(show_spinner="Loading the fish model (first time can take a minute)...")
def load_detector():
    """Load the model once and share it between all users of the app.
    A fish detector trained with the Colab notebook is used when present (much faster)."""
    trained = os.getenv("FISH_MODEL") or os.path.join(os.path.dirname(__file__), "models", "fish_detector.pt")
    if os.path.exists(trained):
        return YoloDetector(trained)
    return WorldDetector()


@st.cache_resource
def load_extras():
    # The trained disease model is used automatically when present. The species model is
    # only used when set on purpose (our first one scored 50%, no better than guessing).
    disease_w = os.getenv("FISH_DISEASE_MODEL") or os.path.join(os.path.dirname(__file__), "models", "fish_disease.pt")
    return (SpeciesClassifier(os.getenv("FISH_SPECIES_MODEL") or None),
            DiseaseModel(disease_w if os.path.exists(disease_w) else None))


def new_doctor() -> FishDoctor:
    det = load_detector()
    if hasattr(det, "reset"):
        det.reset()
    species, disease = load_extras()
    return FishDoctor(det, species, disease)


# ---------------------------------------------------------------- results UI
def show_results(rows: list[dict], water: tuple[str, str]):
    """Friendly summary: water, per-fish cards with advice, and a CSV download."""
    status, reason = water
    if status == "good":
        st.success(f"💧 Water: {reason}")
    else:
        st.warning(f"💧 Water: {reason}\n\n{advice.for_issue(reason)}")

    checked = [r for r in rows if r["checked"]]
    if not rows:
        st.info("No fish found. Try a closer, brighter shot with the fish in full view.")
        return
    sick = [r for r in checked if r["issues"]]
    c1, c2, c3 = st.columns(3)
    c1.metric("Fish found", len(rows))
    c2.metric("Fully checked", len(checked))
    c3.metric("Need attention", len(sick))
    if len(checked) < len(rows):
        st.caption("Some fish were not checked fully: they did not show both sides long enough. "
                   "A longer video helps.")

    for r in sorted(rows, key=lambda r: (not r["issues"], not r["checked"])):
        icon = "🔴" if r["issues"] else ("🟢" if r["checked"] else "🟡")
        with st.expander(f"{icon} Fish #{r['id']} · {r['species']} · {r['status']}", expanded=bool(r["issues"])):
            if r["issues"]:
                for issue in r["issues"].split("; "):
                    st.markdown(f"**{issue}**  \n{advice.for_issue(issue)}")
                    guide = advice.guide_for_issue(issue)
                    if guide:  # strange movement: show causes and step-by-step care
                        show_guide(guide)
            elif r["checked"]:
                st.markdown("No problems seen. ✔")
            else:
                st.markdown("Not enough frames to judge this fish.")
            st.caption(f"Ideal temperature {r['ideal_temp_c']} °C · ideal pH {r['ideal_ph']} · "
                       f"watch for: {r['watch_for']}")

    st.download_button("⬇ Download report (CSV)", pd.DataFrame(rows).to_csv(index=False),
                       "fish_doctor_report.csv", "text/csv")


def show_guide(g: dict):
    """Likely causes and numbered steps for one symptom."""
    st.markdown("*Likely causes:* " + "; ".join(g["causes"]))
    st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(g["steps"], 1)))


def check_image(img: np.ndarray):
    doctor = new_doctor()
    with st.spinner("Checking your fish..."):
        out, rows = doctor.check_photo(img)
    st.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), use_container_width=True)
    st.caption("Photo check sees one side only. For a full check, upload a video.")
    show_results(rows, doctor.water)


def check_video(path: str, step: int):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total / fps > MAX_SECONDS:
        st.warning(f"Only the first {MAX_SECONDS} seconds will be checked.")
        total = int(MAX_SECONDS * fps)
    doctor = new_doctor()
    view, bar = st.empty(), st.progress(0.0, "Starting...")
    out_path = os.path.join(tempfile.gettempdir(), f"fish_doctor_{os.getpid()}.mp4")
    writer, pos = None, 0
    while pos < total:
        for _ in range(step - 1):
            cap.grab()
        ok, frame = cap.read()
        pos += step
        if not ok:
            continue
        out, _ = doctor.process(frame)
        if writer is None:
            h, w = out.shape[:2]
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps / step, (w, h))
        writer.write(out)
        if doctor.frame_no % 5 == 0:  # updating the image every frame is slow
            view.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), use_container_width=True)
            bar.progress(min(pos / max(total, 1), 1.0), f"Checking... {pos * 100 // max(total, 1)}%")
    cap.release()
    if writer:
        writer.release()
    bar.progress(1.0, "Done")
    show_results(doctor.report(), doctor.water)
    if writer and os.path.exists(out_path):
        with open(out_path, "rb") as f:
            st.download_button("⬇ Download annotated video", f, "fish_doctor_result.mp4", "video/mp4")


# --------------------------------------------------------------------- page
st.title("🐟 Fish Doctor")
st.markdown("Check your aquarium fish for common health problems in a minute. "
            "Upload a short video of your tank, a photo, or take a photo with your camera.")

with st.sidebar:
    st.header("How to get a good result")
    st.markdown(
        "- Hold the camera **still**, close to the glass\n"
        "- Turn the tank **light on**, room light off (fewer reflections)\n"
        "- **20 to 60 seconds** of video so fish turn both ways\n"
        "- Clean the front glass first"
    )
    st.header("Legend")
    st.markdown("🟢 Healthy &nbsp; 🔴 Needs attention &nbsp; 🟡 Still checking  \n"
                "✔ already checked · yellow arrow = where the fish swims next  \n"
                "small red circles = problem spots")
    with st.expander(f"Known species ({len(SPECIES)})"):
        st.write(", ".join(sorted(SPECIES)))
    speed = st.select_slider("Video speed vs detail", ["Detailed", "Balanced", "Fast"], "Balanced")
    st.caption(advice.DISCLAIMER)

step = {"Detailed": 1, "Balanced": 2, "Fast": 4}[speed]
tab_video, tab_photo, tab_cam, tab_sym = st.tabs(["🎥 Video", "🖼 Photo", "📷 Camera", "🩺 Symptom checker"])

with tab_sym:
    st.markdown("Seen something strange? Tick what your fish is doing. "
                "You get the likely causes and what to do, step by step.")
    picked = [k for k, g in advice.SYMPTOMS.items() if st.checkbox(g["title"], key=f"sym_{k}")]
    if picked:
        st.info("First step for almost every problem: **test your water** "
                "(ammonia, nitrite, nitrate, pH, temperature).")
        for k in picked:
            g = advice.SYMPTOMS[k]
            with st.expander(g["title"], expanded=True):
                st.caption(g["looks_like"])
                show_guide(g)
        # Several symptoms sharing a cause make that cause more likely.
        from collections import Counter
        common = Counter(c for k in picked for c in advice.SYMPTOMS[k]["causes"]).most_common(3)
        shared = [c for c, n in common if n > 1]
        if shared:
            st.warning("Your symptoms point most to: **" + "**, **".join(shared) + "**")
        st.caption(advice.DISCLAIMER)

with tab_video:
    up = st.file_uploader("Tank video", type=["mp4", "mov", "avi", "mkv", "webm"], key="video")
    if up is not None:
        if up.size > MAX_MB * 1024 * 1024:
            st.error(f"File is larger than {MAX_MB} MB. Please upload a shorter clip.")
        elif st.button("Check my fish", type="primary", key="go_video"):
            suffix = os.path.splitext(up.name)[1] or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(up.getbuffer())
            try:
                check_video(tmp.name, step)
            finally:
                os.remove(tmp.name)  # do not keep user videos

with tab_photo:
    up = st.file_uploader("Fish photo", type=["jpg", "jpeg", "png", "webp"], key="photo")
    if up is not None and st.button("Check my fish", type="primary", key="go_photo"):
        img = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            st.error("Could not read this image.")
        else:
            check_image(img)

with tab_cam:
    shot = st.camera_input("Point the camera at your tank and take a photo")
    if shot is not None:
        check_image(cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR))
