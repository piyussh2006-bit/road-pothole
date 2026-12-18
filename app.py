import time
import tempfile
import cv2
import pandas as pd
import streamlit as st
from detect import PotholeDetector

st.set_page_config(page_title="Smart Road Pothole Detection", layout="wide")
st.title("Smart Road Pothole Detection System")

st.sidebar.header("Settings")
model_path = st.sidebar.text_input("Model Path", value="yolo11n.pt")
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.10, 1.00, 0.35, 0.05)
source_type = st.sidebar.radio("Input Source", ["Upload Video", "Live Webcam"])

col1, col2, col3 = st.columns(3)
fps_metric = col1.empty()
total_metric = col2.empty()
high_metric = col3.empty()
st_frame = st.empty()


def run_detection(video_source):
    detector = PotholeDetector(model_path=model_path, conf=conf_threshold)
    cap = cv2.VideoCapture(video_source)
    stop_btn = st.button("Stop Detection")
    prev_time = time.time()

    while cap.isOpened() and not stop_btn:
        ret, frame = cap.read()
        if not ret:
            break

        annotated_frame, total_count, high_count = detector.process_frame(frame)
        curr_time = time.time()
        fps = 1 / max(curr_time - prev_time, 1e-5)
        prev_time = curr_time

        fps_metric.metric("Live FPS", f"{fps:.1f}")
        total_metric.metric("Unique Potholes", total_count)
        high_metric.metric("High Severity", high_count)
        st_frame.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

    cap.release()

    if detector.logs:
        df = pd.DataFrame(detector.logs)
        st.subheader("Detection Log")
        st.dataframe(df, use_container_width=True)
        st.download_button(
            label="Download CSV Report",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="pothole_report.csv",
            mime="text/csv",
        )


if source_type == "Upload Video":
    uploaded_file = st.file_uploader("Road video upload karo (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
    if uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        if st.button("Start Detection"):
            run_detection(tfile.name)
elif source_type == "Live Webcam":
    if st.button("Start Webcam"):
        run_detection(0)
