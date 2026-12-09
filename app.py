import io
from pathlib import Path
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="PPE & Safety Object Detector", layout="wide")
st.title("PPE & Safety Object Detection (YOLO11n)")
st.markdown(
    "Upload an image to detect Personal Protective Equipment (PPE) "
    "and safety compliance using a fine-tuned **YOLO11 Nano** model."
)

@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().parent / "best.pt"
    return YOLO(str(model_path))

model = load_model()

conf_threshold = st.sidebar.slider("Confidence Threshold", 0.10, 1.00, 0.25, 0.05)
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)

    results = model.predict(img_array, conf=conf_threshold)
    result = results[0]

    annotated_bgr = result.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    annotated_pil = Image.fromarray(annotated_rgb)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)
    with col2:
        st.subheader("Detection Result")
        st.image(annotated_pil, use_container_width=True)

    boxes = result.boxes
    st.subheader(f"Total Detected Objects: {len(boxes)}")

    if len(boxes) > 0:
        detections = []
        for box in boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            conf = float(box.conf[0])
            detections.append({"Class": label, "Confidence": f"{conf:.2f}"})
        st.table(detections)
    else:
        st.info("No objects detected at the selected confidence threshold.")

    buf = io.BytesIO()
    annotated_pil.save(buf, format="PNG")
    st.download_button(
        label="Download Detection Result",
        data=buf.getvalue(),
        file_name="ppe_detection_result.png",
        mime="image/png",
    )