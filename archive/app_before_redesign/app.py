"""Streamlit application for RDD2022 road damage detection."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
DAMAGE_NAMES = {
    0: "D00 Longitudinal Crack",
    1: "D10 Transverse Crack",
    2: "D20 Alligator Crack",
    3: "D40 Pothole",
}

st.set_page_config(page_title="Road Damage Detection System", layout="wide")


@st.cache_resource(show_spinner="Loading trained YOLO model...")
def load_model(model_path: str):
    return YOLO(model_path)


def decode_image(uploaded_file) -> np.ndarray:
    raw = np.asarray(bytearray(uploaded_file.getvalue()), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode the uploaded image. Please upload a valid JPG or PNG file.")
    return bgr


st.title("Road Damage Detection System")
st.markdown(
    "**AI-powered assessment of road surface potholes and cracks for smart cities**  \n"
    "Upload a road image to detect and localise four damage categories using a fine-tuned "
    "YOLO11 model trained on the RDD2022 benchmark."
)
st.divider()

if not MODEL_PATH.exists():
    st.error(
        "Trained model weights (`models/best.pt`) were not found. "
        "Run `notebooks/02_YOLO_Model_Training.ipynb` to generate them, then restart this app."
    )
    st.info(f"Expected model path: `{MODEL_PATH}`")
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:  # noqa: BLE001
    st.error(f"Failed to load the YOLO model: {exc}")
    st.stop()

labels = DAMAGE_NAMES
model.model.names = labels  # show readable names on the drawn boxes
col_upload, col_settings = st.columns([2, 1])
with col_upload:
    uploaded_file = st.file_uploader(
        "Upload a road image", type=["jpg", "jpeg", "png"], help="Supported formats: JPG, JPEG, PNG"
    )
with col_settings:
    confidence = st.slider(
        "Confidence threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05,
        help="Lower values show more detections (and possibly more false positives).",
    )
    iou_threshold = st.slider(
        "NMS IoU threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05,
        help="Overlap threshold used by Non-Maximum Suppression.",
    )
    detect_clicked = st.button("Detect Damage", type="primary", width="stretch")

# A button is only "clicked" for one rerun, so remember which image was analysed. Moving a
# slider then refreshes the results instead of clearing them.
file_id = uploaded_file.file_id if uploaded_file else None
if detect_clicked:
    st.session_state["analysed"] = file_id
if not detect_clicked and (file_id is None or st.session_state.get("analysed") != file_id):
    st.info("Upload an image and press **Detect Damage** to begin.")
    st.caption(
        f"Model: `{MODEL_PATH.name}` | Classes: "
        + ", ".join(f"{i}={labels.get(i, '?')}" for i in sorted(labels))
    )
    st.stop()

if uploaded_file is None:
    st.warning("Please upload a road image first.")
    st.stop()

try:
    bgr = decode_image(uploaded_file)
except Exception as exc:  # noqa: BLE001
    st.error(str(exc))
    st.stop()

rgb_original = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
with st.spinner("Running YOLO inference..."):
    try:
        results = model.predict(
            bgr, conf=confidence, iou=iou_threshold, imgsz=640, verbose=False
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"Inference failed: {exc}")
        st.stop()

result = results[0]
annotated_bgr = result.plot(conf=True, labels=True, boxes=True)
annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

original_col, annotated_col = st.columns(2)
with original_col:
    st.subheader("Original Image")
    st.image(rgb_original, width="stretch")
with annotated_col:
    st.subheader("Annotated Image")
    st.image(annotated_rgb, width="stretch")

st.divider()
st.subheader("Detection Results")

boxes = result.boxes
detections = []
if boxes is not None and len(boxes) > 0:
    for box in boxes:
        cls_id = int(box.cls.item())
        conf_val = float(box.conf.item())
        xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
        detections.append({
            "Category ID": cls_id,
            "Damage Category": labels.get(cls_id, f"Class {cls_id}"),
            "Confidence": round(conf_val, 4),
            "Confidence (%)": f"{conf_val * 100:.1f}%",
            "Bounding Box [x1, y1, x2, y2]": str(xyxy),
        })

counts = Counter(d["Damage Category"] for d in detections)
st.metric("Total Detections", len(detections))

st.markdown("#### Detections per Category")
count_cols = st.columns(4)
for idx, col in enumerate(count_cols):
    category = labels.get(idx, f"Class {idx}")
    col.metric(category, counts.get(category, 0))

if detections:
    st.markdown("#### Detected Damage Categories and Confidence Scores")
    st.dataframe(
        sorted(detections, key=lambda d: d["Confidence"], reverse=True),
        width="stretch",
        hide_index=True,
    )
else:
    st.success("No road damage detected above the selected confidence threshold. Try a lower threshold: the model can miss faint or thin cracks.")
