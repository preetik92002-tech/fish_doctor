"""Fish Doctor web app for fish owners.

Four tabs:
  1. Video   - full check: both sides of each fish, behaviour, disease model.
  2. Photo   - quick check of one picture (one side only).
  3. Camera  - take a photo with the phone / laptop camera.
  4. Symptom checker - tick what you see, get causes and care steps.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import os
import tempfile
import time
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from fish_doctor import FishDoctor, advice
from fish_doctor.detector import WorldDetector, YoloDetector
from fish_doctor.disease import DiseaseModel
from fish_doctor.species import SpeciesClassifier
from fish_doctor.species_db import SPECIES

MAX_MB = int(os.getenv("FISH_MAX_MB", "200"))            # upload limit per file
MAX_SECONDS = int(os.getenv("FISH_MAX_SECONDS", "180"))  # longest video we process
APP_WIDTH = 640  # frames are analysed at this width: fast on CPU, enough detail for the models
HERE = os.path.dirname(os.path.abspath(__file__))

# Speed mode -> how many frames per second of video we analyse.
# Sampling by time (not "every Nth frame") keeps a 60 fps phone video as fast as a 25 fps one.
SPEED = {"⚡ Fast": 5, "⚖️ Balanced": 8, "🔬 Detailed": 12}

st.set_page_config(page_title="Fish Doctor", page_icon="🐟", layout="wide")

# ---------------------------------------------------------------- styling
# Colours use Streamlit's own theme variables, so light and dark mode both read well.
st.markdown("""
<style>
.block-container {padding-top: 1.5rem; max-width: 1200px;}
.fd-hero {
  background: linear-gradient(120deg, #0b6e99 0%, #1f9bd6 55%, #3cc6a8 100%);
  color: #fff; border-radius: 18px; padding: 1.4rem 1.8rem; margin-bottom: 1rem;
}
.fd-hero h1 {color: #fff; margin: 0; font-size: 2.1rem;}
.fd-hero p {color: #eaf7ff; margin: .35rem 0 .8rem 0; font-size: 1.02rem;}
.fd-chip {display: inline-block; background: rgba(255,255,255,.18); color: #fff;
  border-radius: 999px; padding: .2rem .75rem; margin: 0 .35rem .35rem 0; font-size: .85rem;}
.fd-card {border-radius: 14px; padding: .9rem 1rem; margin-bottom: .8rem;
  border: 1px solid rgba(128,128,128,.25); border-left-width: 6px;
  background: var(--secondary-background-color); color: var(--text-color);}
.fd-card.ok {border-left-color: #2fb36d;}
.fd-card.bad {border-left-color: #e5484d;}
.fd-card.wait {border-left-color: #f5a524;}
.fd-card h4 {margin: 0 0 .25rem 0; font-size: 1.02rem;}
.fd-card .fd-sub {opacity: .75; font-size: .85rem;}
.fd-tag {display: inline-block; border-radius: 6px; padding: .05rem .45rem; font-size: .78rem;
  margin: .3rem .3rem 0 0; background: rgba(229,72,77,.15); color: var(--text-color);}
.fd-banner {border-radius: 14px; padding: .9rem 1.1rem; margin: .5rem 0 1rem 0; font-weight: 600;
  color: var(--text-color);}
.fd-banner.ok {background: rgba(47,179,109,.15); border: 1px solid rgba(47,179,109,.45);}
.fd-banner.bad {background: rgba(229,72,77,.12); border: 1px solid rgba(229,72,77,.45);}
div[data-testid="stMetric"] {background: var(--secondary-background-color);
  border-radius: 12px; padding: .6rem .8rem;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ models
@st.cache_resource(show_spinner="Loading the fish models (first time only)...")
def load_models():
    """Load every model once and share it between all visitors.

    torch uses all CPU cores, and the detector is warmed up so the first video
    does not pay the ~2 s start-up cost.
    """
    import torch

    torch.set_num_threads(os.cpu_count() or 4)
    trained = os.getenv("FISH_MODEL") or os.path.join(HERE, "models", "fish_detector.pt")
    det = YoloDetector(trained) if os.path.exists(trained) else WorldDetector()
    if hasattr(det, "warmup"):
        det.warmup()
    # The trained disease model is used automatically when present. The species model is
    # only used when set on purpose (our first one scored 50%, no better than guessing).
    # The merged crop classifier (notebook Part E) wins over the older box detector when present.
    cls_w = os.path.join(HERE, "models", "fish_disease_cls.pt")
    disease_w = os.getenv("FISH_DISEASE_MODEL") or (
        cls_w if os.path.exists(cls_w) else os.path.join(HERE, "models", "fish_disease.pt"))
    disease = DiseaseModel(disease_w if os.path.exists(disease_w) else None)
    species = SpeciesClassifier(os.getenv("FISH_SPECIES_MODEL") or None)
    return det, species, disease


def new_doctor() -> FishDoctor:
    det, species, disease = load_models()
    if hasattr(det, "reset"):
        det.reset()
    return FishDoctor(det, species, disease, max_width=APP_WIDTH)


def rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- results UI
def show_guide(g: dict):
    """Likely causes and numbered steps for one symptom."""
    st.markdown("**Likely causes:** " + "; ".join(g["causes"]))
    st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(g["steps"], 1)))


def fish_card(r: dict):
    """One coloured card per fish, with care steps in an expander."""
    kind = "bad" if r["issues"] else ("ok" if r["checked"] else "wait")
    icon = {"bad": "🔴", "ok": "🟢", "wait": "🟡"}[kind]
    tags = "".join(f'<span class="fd-tag">{i}</span>' for i in r["issues"].split("; ") if i)
    st.markdown(
        f'<div class="fd-card {kind}"><h4>{icon} Fish #{r["id"]} · {r["species"]}</h4>'
        f'<div class="fd-sub">{r["status"]} · {r["ideal_temp_c"]} °C · pH {r["ideal_ph"]}</div>{tags}</div>',
        unsafe_allow_html=True)
    if r["issues"]:
        with st.expander("What should I do?"):
            for issue in r["issues"].split("; "):
                st.markdown(f"**{issue}**  \n{advice.for_issue(issue)}")
                guide = advice.guide_for_issue(issue)
                if guide:
                    show_guide(guide)
            st.caption(f"This species often gets: {r['watch_for']}")


def show_results(rows: list[dict], water: tuple[str, str], seconds: float | None = None):
    """Summary banner, numbers, water status and one card per fish."""
    # Short tracks that never got a verdict are mostly noise: show checked fish first.
    checked = [r for r in rows if r["checked"]]
    sick = [r for r in checked if r["issues"]]
    if not rows:
        st.info("No fish found. Try a closer, brighter shot with the fish in full view.")
        return

    if sick:
        st.markdown(f'<div class="fd-banner bad">⚠️ {len(sick)} fish need attention. '
                    'Open their cards below for what to do.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="fd-banner ok">✅ No problems found in the checked fish.</div>',
                    unsafe_allow_html=True)

    c = st.columns(4)
    c[0].metric("Fish found", len(rows))
    c[1].metric("Fully checked", len(checked))
    c[2].metric("Need attention", len(sick))
    c[3].metric("Time", f"{seconds:.0f} s" if seconds else "-")

    status, reason = water
    if status == "good":
        st.success(f"💧 Water: {reason}")
    else:
        st.warning(f"💧 Water: {reason}  \n{advice.for_issue(reason)}")

    show = sick + [r for r in checked if not r["issues"]]
    waiting = [r for r in rows if not r["checked"]]
    cols = st.columns(3)
    for i, r in enumerate(show):
        with cols[i % 3]:
            fish_card(r)
    if waiting:
        with st.expander(f"🟡 {len(waiting)} fish seen too briefly to judge"):
            st.caption("They did not show both sides long enough. A longer, steadier video helps.")
            st.write(", ".join(f"#{r['id']}" for r in waiting))

    st.download_button("⬇ Download report (CSV)", pd.DataFrame(rows).to_csv(index=False),
                       "fish_doctor_report.csv", "text/csv")


# ------------------------------------------------------------------ checks
def check_image(img: np.ndarray):
    doctor = new_doctor()
    t = time.time()
    with st.spinner("Checking your fish..."):
        out, rows = doctor.check_photo(img)
    left, right = st.columns([3, 2])
    left.image(rgb(out), use_container_width=True)
    with right:
        st.caption("A photo shows one side only. Upload a video for a full check.")
        show_results(rows, doctor.water, time.time() - t)


def check_video(path: str, target_fps: int):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total / fps > MAX_SECONDS:
        st.warning(f"Only the first {MAX_SECONDS} seconds will be checked.")
        total = int(MAX_SECONDS * fps)
    step = max(int(round(fps / target_fps)), 1)

    doctor = new_doctor()
    left, right = st.columns([3, 1])
    view = left.empty()
    with right:
        st.markdown("**Live**")
        m_found, m_checked, m_sick, m_eta = st.empty(), st.empty(), st.empty(), st.empty()
    bar = st.progress(0.0, "Starting...")

    out_path = os.path.join(tempfile.gettempdir(), f"fish_doctor_{os.getpid()}_{time.time_ns()}.mp4")
    writer, pos, n, t0 = None, 0, 0, time.time()
    highlights, last_sick, last_out = [], 0, None  # frames where a fish was found sick
    while pos < total:
        for _ in range(step - 1):  # grab() skips a frame without decoding it to an image: cheap
            cap.grab()
        ok, frame = cap.read()
        pos += step
        if not ok:
            continue
        out, _ = doctor.process(frame)
        n += 1
        last_out = out
        if writer is None:
            h, w = out.shape[:2]
            # mp4v encodes in ~10 ms per frame. Browser-playable VP8 took ~500 ms, 2x the analysis.
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps / step, (w, h))
        writer.write(out)
        sick_now = sum(bool(s.issues) for s in doctor.fish.values())
        if sick_now > last_sick and len(highlights) < 6:
            highlights.append(out)
        last_sick = sick_now
        if n % 3 == 0:  # redrawing the page every frame would cost more than the analysis
            done = min(pos / max(total, 1), 1.0)
            speed = n / (time.time() - t0)
            left_frames = max(total - pos, 0) / step
            view.image(rgb(out), use_container_width=True)
            fish = doctor.fish.values()
            m_found.metric("Fish seen", len(doctor.fish))
            m_checked.metric("Checked", sum(s.checked for s in fish))
            m_sick.metric("Need attention", sum(bool(s.issues) for s in fish))
            m_eta.metric("Time left", f"{left_frames / max(speed, 0.1):.0f} s", f"{speed:.1f} frames/s",
                         delta_color="off")
            bar.progress(done, f"Checking... {done:.0%}")
    cap.release()
    if writer:
        writer.release()
    bar.empty()
    view.empty()
    for m in (m_found, m_checked, m_sick, m_eta):
        m.empty()

    seconds = time.time() - t0
    if highlights:
        st.markdown("#### 📸 Moments a problem was found")
        cols = st.columns(min(len(highlights), 3))
        for i, img in enumerate(highlights):
            cols[i % len(cols)].image(rgb(img), use_container_width=True)
    elif last_out is not None:
        left.image(rgb(last_out), caption="Last checked frame", use_container_width=True)
    if writer and os.path.exists(out_path):
        with open(out_path, "rb") as f:
            data = f.read()
        os.remove(out_path)
        st.download_button("⬇ Download annotated video (MP4)", data, "fish_doctor_result.mp4", "video/mp4")
    show_results(doctor.report(), doctor.water, seconds)


# --------------------------------------------------------------------- page
st.markdown(
    '<div class="fd-hero"><h1>🐟 Fish Doctor</h1>'
    '<p>Check your aquarium fish for common health problems in about a minute.</p>'
    '<span class="fd-chip">🔍 Finds every fish</span>'
    '<span class="fd-chip">🩺 7 diseases</span>'
    '<span class="fd-chip">🌀 10 strange movements</span>'
    '<span class="fd-chip">💧 Water check</span>'
    f'<span class="fd-chip">🐠 {len(SPECIES)} species</span></div>',
    unsafe_allow_html=True)

with st.sidebar:
    st.subheader("🎬 Good video tips")
    st.markdown(
        "- Hold the camera **still**, close to the glass\n"
        "- Tank light **on**, room light off\n"
        "- **20–60 seconds**, so fish turn both ways\n"
        "- Clean the front glass first")
    st.subheader("🎨 What the colours mean")
    st.markdown("🟢 Healthy · 🔴 Needs attention · 🟡 Checking · 🟠 Strange movement  \n"
                "✔ already checked · ➜ where the fish swims next  \n"
                "small red circles = problem spots")
    with st.expander(f"🐠 Known species ({len(SPECIES)})"):
        st.write(", ".join(sorted(SPECIES)))
    st.divider()
    st.caption(advice.DISCLAIMER)

load_models()  # load at page start, not when the user presses the button

tab_video, tab_photo, tab_cam, tab_sym = st.tabs(["🎥 Video", "🖼 Photo", "📷 Camera", "🩺 Symptom checker"])

with tab_video:
    a, b = st.columns([2, 1])
    up = a.file_uploader("Upload a tank video", type=["mp4", "mov", "avi", "mkv", "webm"], key="video")
    mode = b.radio("Speed", list(SPEED), index=1, horizontal=False,
                   help="Fast checks fewer frames. Detailed catches short movements better.")
    if up is not None:
        if up.size > MAX_MB * 1024 * 1024:
            st.error(f"File is larger than {MAX_MB} MB. Please upload a shorter clip.")
        elif st.button("🔍 Check my fish", type="primary", key="go_video", use_container_width=True):
            suffix = os.path.splitext(up.name)[1] or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(up.getbuffer())
            try:
                check_video(tmp.name, SPEED[mode])
            finally:
                os.remove(tmp.name)  # do not keep user videos

with tab_photo:
    up = st.file_uploader("Upload a fish photo", type=["jpg", "jpeg", "png", "webp"], key="photo")
    if up is not None and st.button("🔍 Check my fish", type="primary", key="go_photo"):
        img = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            st.error("Could not read this image.")
        else:
            check_image(img)

with tab_cam:
    shot = st.camera_input("Point the camera at your tank and take a photo")
    if shot is not None:
        check_image(cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR))

with tab_sym:
    st.markdown("Seen something strange? Tick what your fish is doing. "
                "You get the likely causes and what to do, step by step.")
    keys = list(advice.SYMPTOMS)
    cols = st.columns(2)
    picked = [k for i, k in enumerate(keys)
              if cols[i % 2].checkbox(advice.SYMPTOMS[k]["title"], key=f"sym_{k}")]
    if picked:
        st.info("First step for almost every problem: **test your water** "
                "(ammonia, nitrite, nitrate, pH, temperature).")
        # Several symptoms sharing a cause make that cause more likely.
        common = Counter(c for k in picked for c in advice.SYMPTOMS[k]["causes"]).most_common(3)
        shared = [c for c, n in common if n > 1]
        if shared:
            st.warning("Your symptoms point most to: **" + "**, **".join(shared) + "**")
        for k in picked:
            g = advice.SYMPTOMS[k]
            with st.expander(g["title"], expanded=True):
                st.caption(g["looks_like"])
                show_guide(g)
