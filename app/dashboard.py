import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import cv2
import numpy as np
import streamlit as st
from PIL import Image
import tempfile

from detect import Detector
from density import calculate_density
from risk import classify_risk
from heatmap import generate_heatmap, overlay_heatmap
from utils import draw_boxes, draw_info, resize_frame

# ── Config ────────────────────────────────────────────────────────────────────
WEIGHTS = "weights/best.pt"
CONF    = 0.25
IOU     = 0.5
PPM     = 100.0          # pixels per meter — adjust per camera
FRAME_SKIP = 3           # process every Nth frame for video

st.set_page_config(page_title="R-Density", layout="wide", page_icon="👥")

# ── Load model (cached) ───────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return Detector(WEIGHTS, conf=CONF, iou=IOU)

detector = load_model()

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("👥 R-Density — Smart Crowd Monitoring")
st.caption("AI-powered crowd density & risk detection | American University of Phnom Penh")

mode = st.sidebar.radio("Mode", ["📷 Image", "🎬 Video"])
show_boxes    = st.sidebar.checkbox("Show bounding boxes", value=True)
show_heatmap  = st.sidebar.checkbox("Show heatmap", value=True)
heatmap_alpha = st.sidebar.slider("Heatmap opacity", 0.1, 0.9, 0.5)
ppm           = st.sidebar.slider("Pixels per meter (camera calibration)", 50, 300, int(PPM))

st.sidebar.markdown("---")
st.sidebar.markdown("**Risk Thresholds**")
st.sidebar.markdown("🟢 Low  : < 2 p/m²")
st.sidebar.markdown("🟡 Medium: 2–4 p/m²")
st.sidebar.markdown("🔴 High : > 4 p/m²")


def process_frame(frame, ppm):
    detections = detector.detect(frame)
    count = len(detections)
    centers = [d["center"] for d in detections]
    density = calculate_density(count, frame.shape[1], frame.shape[0], ppm)
    risk = classify_risk(density)

    output = frame.copy()
    if show_boxes:
        output = draw_boxes(output, detections)
    if show_heatmap and centers:
        hm = generate_heatmap(centers, frame.shape)
        output = overlay_heatmap(output, hm, heatmap_alpha)
    output = draw_info(output, count, density, risk)

    return output, count, density, risk


# ── Image Mode ────────────────────────────────────────────────────────────────
if mode == "📷 Image":
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        frame = np.array(img)
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        output_bgr, count, density, risk = process_frame(frame_bgr, ppm)
        output_rgb = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)

        col1, col2 = st.columns(2)
        with col1:
            st.image(frame, caption="Original", use_container_width=True)
        with col2:
            st.image(output_rgb, caption="Processed", use_container_width=True)

        st.markdown("---")
        m1, m2, m3 = st.columns(3)
        m1.metric("People Detected", count)
        m2.metric("Density (p/m²)", density)
        m3.markdown(f"### Risk Level")
        m3.markdown(f"<h2 style='color:{risk['color']}'>{risk['level']}</h2>", unsafe_allow_html=True)
        st.info(risk["message"])


# ── Video Mode ────────────────────────────────────────────────────────────────
elif mode == "🎬 Video":
    uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])

    if uploaded:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded.read())
        tfile.flush()

        cap = cv2.VideoCapture(tfile.name)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        st.info(f"Video: {total_frames} frames @ {fps:.1f} FPS")

        stframe     = st.empty()
        progress    = st.progress(0)
        col1, col2, col3 = st.columns(3)
        count_box   = col1.empty()
        density_box = col2.empty()
        risk_box    = col3.empty()

        density_history = []
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            progress.progress(min(frame_idx / total_frames, 1.0))

            if frame_idx % FRAME_SKIP != 0:
                continue

            frame = resize_frame(frame)
            output, count, density, risk = process_frame(frame, ppm)
            density_history.append(density)

            output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
            stframe.image(output_rgb, use_container_width=True)

            count_box.metric("People", count)
            density_box.metric("Density (p/m²)", density)
            risk_box.markdown(
                f"<h3 style='color:{risk['color']}'>{risk['level']}</h3>",
                unsafe_allow_html=True
            )

        cap.release()

        # Density timeline chart
        if density_history:
            st.markdown("---")
            st.subheader("Density Over Time")
            st.line_chart(density_history)
            st.metric("Peak Density", max(density_history))
            st.metric("Avg Density", round(sum(density_history) / len(density_history), 3))
