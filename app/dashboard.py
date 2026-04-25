import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import cv2
import numpy as np
import streamlit as st
from PIL import Image
import tempfile

from detect import Detector
from density import density_ppm, density_relative
from risk import classify_risk
from heatmap import generate_heatmap, detect_hot_zones, draw_hot_zones, overlay_heatmap
from utils import draw_boxes, draw_info, resize_frame

# ── Config ────────────────────────────────────────────────────────────────────
WEIGHTS    = "weights/best.pt"
CONF       = 0.25
IOU        = 0.5
FRAME_SKIP = 3

st.set_page_config(page_title="R-Density", layout="wide", page_icon="👥")

@st.cache_resource
def load_model():
    return Detector(WEIGHTS, conf=CONF, iou=IOU)

detector = load_model()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.title("👥 R-Density — Smart Crowd Monitoring")
st.caption("AI-powered crowd density & risk detection | American University of Phnom Penh")

mode = st.sidebar.radio("Mode", ["📷 Image", "🎬 Video"])

st.sidebar.markdown("---")
st.sidebar.markdown("### Density Method")
method = st.sidebar.radio(
    "Select method",
    ["Method 1 — PPM (Real-world m²)", "Method 2 — Relative Density"]
)
use_ppm = method.startswith("Method 1")

ppm = 100
if use_ppm:
    ppm = st.sidebar.slider(
        "Pixels per meter (camera calibration)",
        min_value=30,
        max_value=300,
        value=100,
        help="Adjust based on your camera. Higher = closer camera. Lower = wider scene."
    )
    st.sidebar.caption("Tip: measure a known object in frame to estimate PPM.")

st.sidebar.markdown("---")
st.sidebar.markdown("### Display Options")
show_boxes   = st.sidebar.checkbox("Show bounding boxes", value=True)
show_heatmap = st.sidebar.checkbox("Show heatmap", value=True)
show_zones   = st.sidebar.checkbox("Show auto hot zones", value=True)
heatmap_alpha = st.sidebar.slider("Heatmap opacity", 0.1, 0.9, 0.5)
zone_threshold = st.sidebar.slider("Hot zone sensitivity", 20, 150, 80,
    help="Lower = more sensitive, detects smaller dense areas")

st.sidebar.markdown("---")
if use_ppm:
    st.sidebar.markdown("**Risk Thresholds (p/m²)**")
    st.sidebar.markdown("🟢 Low    : < 2.0")
    st.sidebar.markdown("🟡 Medium : 2.0 – 4.0")
    st.sidebar.markdown("🔴 High   : > 4.0")
else:
    st.sidebar.markdown("**Risk Thresholds (relative score)**")
    st.sidebar.markdown("🟢 Low    : < 1.5")
    st.sidebar.markdown("🟡 Medium : 1.5 – 4.0")
    st.sidebar.markdown("🔴 High   : > 4.0")


# ── Core Processing ───────────────────────────────────────────────────────────
def process_frame(frame):
    detections = detector.detect(frame)
    count = len(detections)
    centers = [d["center"] for d in detections]
    h, w = frame.shape[:2]

    # Density
    if use_ppm:
        density = density_ppm(count, w, h, ppm)
        method_label = f"{density} p/m²"
    else:
        density = density_relative(count, w, h)
        method_label = f"{density} (rel.)"

    risk = classify_risk(density, "ppm" if use_ppm else "relative")

    output = frame.copy()

    # Heatmap + zones
    heatmap_canvas = None
    hot_zones = []
    if centers:
        heatmap_bgr, heatmap_canvas = generate_heatmap(centers, frame.shape)
        if show_heatmap:
            output = overlay_heatmap(output, heatmap_bgr, heatmap_alpha)
        if show_zones and heatmap_canvas is not None:
            hot_zones = detect_hot_zones(heatmap_canvas, frame.shape, zone_threshold)
            if hot_zones:
                output = draw_hot_zones(output, hot_zones)

    # Boxes
    if show_boxes:
        output = draw_boxes(output, detections)

    # Info bar
    output = draw_info(output, count, method_label, risk)

    return output, count, density, risk, len(hot_zones)


# ── Image Mode ────────────────────────────────────────────────────────────────
if mode == "📷 Image":
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        frame = np.array(img)
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        output_bgr, count, density, risk, zones = process_frame(frame_bgr)
        output_rgb = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)

        col1, col2 = st.columns(2)
        with col1:
            st.image(frame, caption="Original", use_container_width=True)
        with col2:
            st.image(output_rgb, caption="Processed", use_container_width=True)

        st.markdown("---")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("People Detected", count)
        m2.metric("Density", f"{density} {'p/m²' if use_ppm else 'rel.'}")
        m3.metric("Hot Zones", zones)
        m4.markdown("### Risk")
        m4.markdown(
            f"<h2 style='color:{risk['color']}'>{risk['level']}</h2>",
            unsafe_allow_html=True
        )
        st.info(risk["message"])

        # Method info
        with st.expander("ℹ️ About the density method used"):
            if use_ppm:
                st.write(f"**Method 1 — PPM-based.** Using {ppm} pixels/meter. "
                         f"Frame area ≈ {round((frame_bgr.shape[1]/ppm)*(frame_bgr.shape[0]/ppm), 1)} m². "
                         f"Density = {count} people ÷ area.")
            else:
                st.write("**Method 2 — Relative Density.** "
                         f"Score = (people / frame pixels) × 100,000. "
                         f"No camera calibration needed.")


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

        st.info(f"Video: {total_frames} frames @ {fps:.1f} FPS — processing every {FRAME_SKIP}rd frame")

        stframe      = st.empty()
        progress     = st.progress(0)
        col1, col2, col3, col4 = st.columns(4)
        count_box    = col1.empty()
        density_box  = col2.empty()
        zones_box    = col3.empty()
        risk_box     = col4.empty()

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
            output, count, density, risk, zones = process_frame(frame)
            density_history.append(density)

            output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
            stframe.image(output_rgb, use_container_width=True)

            count_box.metric("People", count)
            density_box.metric("Density", f"{density} {'p/m²' if use_ppm else 'rel.'}")
            zones_box.metric("Hot Zones", zones)
            risk_box.markdown(
                f"<h3 style='color:{risk['color']}'>{risk['level']}</h3>",
                unsafe_allow_html=True
            )

        cap.release()

        if density_history:
            st.markdown("---")
            st.subheader("Density Over Time")
            st.line_chart(density_history)
            c1, c2, c3 = st.columns(3)
            c1.metric("Peak Density", max(density_history))
            c2.metric("Avg Density", round(sum(density_history) / len(density_history), 3))
            c3.metric("Min Density", min(density_history))
