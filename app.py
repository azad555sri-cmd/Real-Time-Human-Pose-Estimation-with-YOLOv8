import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, WebRtcMode
import av

# Load YOLOv8 pose model
model = YOLO("yolov8n-pose.pt")

st.title("YOLOv8 Pose Estimation 🚀")

# Choose mode
mode = st.radio("Select Mode", ["Webcam", "Upload Video"])

# ---------------------------------
# Webcam mode
# ---------------------------------
if mode == "Webcam":

    class PoseTransformer(VideoTransformerBase):
        def transform(self, frame: av.VideoFrame) -> av.VideoFrame:
            img = frame.to_ndarray(format="bgr24")
            results = model(img, verbose=False)
            annotated = results[0].plot()
            return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    webrtc_streamer(
        key="pose-estimation",
        mode=WebRtcMode.SENDRECV,
        video_transformer_factory=PoseTransformer,
        media_stream_constraints={"video": True, "audio": False},
        async_transform=True,
    )

# ---------------------------------
# Video upload mode
# ---------------------------------
elif mode == "Upload Video":
    uploaded_file = st.file_uploader("Upload a video file", type=["mp4", "mov", "avi"])
    if uploaded_file is not None:
        tfile = uploaded_file.name
        with open(tfile, "wb") as f:
            f.write(uploaded_file.read())

        cap = cv2.VideoCapture(tfile)
        stframe = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Resize for speed
            frame = cv2.resize(frame, (640, 480))

            # Inference
            results = model(frame, verbose=False)
            annotated_frame = results[0].plot()

            # Convert BGR to RGB for Streamlit
            annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            stframe.image(annotated_frame, channels="RGB")

        cap.release()
        st.success("Processing done!")