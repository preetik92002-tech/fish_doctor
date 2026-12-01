"""Streamlit web app: upload a video or use the live camera.

Run with:  streamlit run app.py
"""
import os
import tempfile

import cv2
import streamlit as st

from fish_doctor import FishDoctor
from fish_doctor.detector import WorldDetector, YoloDetector
from fish_doctor.disease import DiseaseModel
from fish_doctor.species import SpeciesClassifier

st.set_page_config(page_title="Fish Doctor", page_icon="🐟", layout="wide")
st.title("🐟 Fish Doctor")
st.caption("Identify fish, check their health, watch the water and predict movement.")

with st.sidebar:
    st.header("Models (optional)")
    fish_w = st.text_input("Fish detector weights", os.getenv("FISH_MODEL", ""))
    species_w = st.text_input("Species model weights", os.getenv("FISH_SPECIES_MODEL", ""))
    disease_w = st.text_input("Disease model weights", os.getenv("FISH_DISEASE_MODEL", ""))
    st.caption("Empty = free YOLO-World detector and colour checks.")


def make_doctor() -> FishDoctor:
    detector = YoloDetector(fish_w) if fish_w else WorldDetector()  # free zero-shot default
    return FishDoctor(detector, SpeciesClassifier(species_w or None), DiseaseModel(disease_w or None))


mode = st.radio("Input", ["Upload video", "Live camera"], horizontal=True)
view, table = st.empty(), st.empty()


def run(cap: cv2.VideoCapture):
    doctor = make_doctor()
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        out, report = doctor.process(frame)
        view.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
        if doctor.frame_no % 15 == 0:
            table.dataframe(report, use_container_width=True)
    cap.release()
    table.dataframe(doctor.report(), use_container_width=True)


if mode == "Upload video":
    up = st.file_uploader("Fish video", type=["mp4", "avi", "mov", "mkv"])
    if up and st.button("Start check"):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(up.read())
        tmp.close()
        run(cv2.VideoCapture(tmp.name))
else:
    cam = st.number_input("Camera index", 0, 10, 0)
    if st.button("Start live camera"):
        run(cv2.VideoCapture(int(cam)))
