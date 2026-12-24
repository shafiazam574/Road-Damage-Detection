"""Streamlit application for RDD2022 road damage detection.

Run from the project folder:  streamlit run app/app.py
"""

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
METRICS_PATH = PROJECT_ROOT / "results" / "evaluation_reports" / "evaluation_metrics.json"
SAMPLE_DIR = Path(__file__).resolve().parent / "samples"
DAMAGE_NAMES = {0: "D00 Longitudinal Crack", 1: "D10 Transverse Crack", 2: "D20 Alligator Crack", 3: "D40 Pothole"}
DAMAGE_HELP = {
    0: "Crack running along the direction of travel",
    1: "Crack running across the road",
    2: "Network of connected cracks",
    3: "Hole in the road surface",
}

st.set_page_config(page_title="Road Damage Detection System", page_icon="🛣️", layout="wide")


@st.cache_resource(show_spinner="Loading the trained model...")
def load_model(model_path: str, modified: float) -> YOLO:
    """Load the weights once. `modified` makes the app reload them after retraining."""
    model = YOLO(model_path)
    model.model.names = DAMAGE_NAMES  # readable names on the drawn boxes
    return model


def decode_image(raw: bytes) -> np.ndarray:
    """Turn uploaded bytes into a BGR image, or raise a clear error."""
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR) if raw else None
    if image is None:
        raise ValueError("This file could not be read as an image. Please upload a valid JPG or PNG photo.")
    return image


# ---------- sidebar: settings and model information ----------
with st.sidebar:
    st.header("Settings")
    confidence = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05,
                           help="Lower values find more damage but also give more false alarms.")
    iou_threshold = st.slider("Overlap (NMS IoU) threshold", 0.10, 0.90, 0.50, 0.05,
                              help="When two boxes of the same type overlap more than this, only the most confident one is kept.")
    st.header("Damage types")
    for idx, name in DAMAGE_NAMES.items():
        st.markdown(f"**{name}**  \n{DAMAGE_HELP[idx]}")
    if METRICS_PATH.exists():
        scores = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        st.header("Model")
        st.markdown(f"YOLO11s, tested on {scores['images_evaluated']:,} unseen photos  \n"
                    f"mAP@50: **{scores['mAP50']:.1%}**  \nPrecision: **{scores['precision']:.1%}**  \n"
                    f"Recall: **{scores['recall']:.1%}**")

# ---------- heading ----------
st.title("Road Damage Detection System")
st.markdown("Upload a road photo to find cracks and potholes. The system marks each damaged area, names its type "
            "and shows how confident it is. It uses a YOLO11 deep learning model trained on road photos from six countries.")

if not MODEL_PATH.exists():
    st.error("Trained model weights (`models/best.pt`) were not found. Run `notebooks/02_YOLO_Model_Training.ipynb` "
             "to generate them, then restart this app.")
    st.info(f"Expected model path: `{MODEL_PATH}`")
    st.stop()
try:
    model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
except Exception as exc:  # noqa: BLE001 - show any loading problem to the user
    st.error(f"The model could not be loaded: {exc}")
    st.stop()

# ---------- image choice ----------
samples = {p.stem.replace("_", " "): p for p in sorted(SAMPLE_DIR.glob("*.jpg"))}
upload_col, sample_col = st.columns([3, 2])
with upload_col:
    uploaded = st.file_uploader("Upload a road photo", type=["jpg", "jpeg", "png"])
with sample_col:
    sample = st.selectbox("Or try a sample photo", list(samples), index=None, placeholder="Choose a sample",
                          disabled=uploaded is not None or not samples,
                          help="Test photos that the model did not see during training. Remove the upload to use one.")
clicked = st.button("Detect Damage", type="primary", width="stretch")

source_id = uploaded.file_id if uploaded else sample
# A button counts as clicked for one rerun only, so remember the analysed image. Moving a slider then
# updates the results instead of clearing them.
if clicked:
    st.session_state["analysed"] = source_id
if source_id is None:
    if clicked:
        st.warning("Please upload a road photo or choose a sample first.")
    else:
        st.info("Upload a photo or choose a sample, then press **Detect Damage**.")
    st.stop()
if st.session_state.get("analysed") != source_id:
    st.info("Photo ready. Press **Detect Damage** to analyse it.")
    st.stop()

# ---------- detection ----------
try:
    image = decode_image(uploaded.getvalue() if uploaded else samples[sample].read_bytes())
except ValueError as exc:
    st.error(str(exc))
    st.stop()
try:
    with st.spinner("Looking for damage..."):
        result = model.predict(image, conf=confidence, iou=iou_threshold, imgsz=640, verbose=False)[0]
except Exception as exc:  # noqa: BLE001
    st.error(f"Detection failed: {exc}")
    st.stop()

annotated = result.plot()
detections = pd.DataFrame(
    [{"Damage type": DAMAGE_NAMES[int(c)], "Confidence": 100 * float(p), "Box (x1, y1, x2, y2)": ", ".join(f"{v:.0f}" for v in xy)}
     for c, p, xy in zip(result.boxes.cls, result.boxes.conf, result.boxes.xyxy.tolist())],
    columns=["Damage type", "Confidence", "Box (x1, y1, x2, y2)"],
).sort_values("Confidence", ascending=False)
counts = Counter(detections["Damage type"])

# ---------- results ----------
st.subheader("Results")
for col, (label, value) in zip(st.columns([1, 1.4, 1.4, 1.4, 1.4]),
                               [("Total Detections", len(detections))] + [(n, counts[n]) for n in DAMAGE_NAMES.values()]):
    col.metric(label, value, border=True)

original_col, annotated_col = st.columns(2)
original_col.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Original photo", width="stretch")
annotated_col.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Detected damage", width="stretch")

if detections.empty:
    st.success("No road damage was detected at this confidence threshold. Faint or thin cracks can be missed, "
               "so try a lower threshold if you expected damage.")
else:
    st.dataframe(detections, width="stretch", hide_index=True, column_config={
        "Confidence": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)})
    st.download_button("Download marked photo", cv2.imencode(".jpg", annotated)[1].tobytes(),
                       file_name="road_damage_result.jpg", mime="image/jpeg")
