"""
Smart Traffic Congestion Detection - Streamlit Dashboard
Run with: streamlit run app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from detector import VehicleDetector


st.set_page_config(
    page_title="Traffic Vision System",
    page_icon="Traffic",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 10px 0;
    }
    .title-section {
        text-align: center;
        padding: 20px 0;
        border-bottom: 3px solid #667eea;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class='title-section'>
        <h1>Smart Traffic Congestion Detection System</h1>
        <p>AI-powered traffic analysis using YOLOv8 and Computer Vision</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def _congestion_from_count(vehicle_count: int) -> str:
    if vehicle_count < 5:
        return "LOW"
    if vehicle_count < 15:
        return "MEDIUM"
    if vehicle_count < 25:
        return "HIGH"
    return "CRITICAL"


def _recommended_green_time(vehicle_count: int) -> int:
    if vehicle_count < 5:
        return 15
    if vehicle_count < 15:
        return 25
    if vehicle_count < 25:
        return 40
    return 60


if "detector" not in st.session_state:
    st.session_state.detector = VehicleDetector(model_name="yolov8n.pt")


with st.sidebar:
    st.header("Configuration")
    conf_threshold = st.slider("Detection Confidence", 0.1, 1.0, 0.5, 0.05)
    st.session_state.detector.conf_threshold = conf_threshold
    input_source = st.radio("Select source:", ["Upload Video", "Upload Image", "Demo Mode"])


def process_video_file(video_path, conf_threshold=0.5):
    detector = st.session_state.detector
    detector.conf_threshold = conf_threshold

    progress_container = st.container(border=True)
    metrics_container = st.container(border=True)

    with progress_container:
        st.subheader("Processing Video in Real-Time")
        progress_bar = st.progress(0)
        status_text = st.empty()
        frame_info = st.empty()

    with metrics_container:
        col1, col2, col3, col4 = st.columns(4)
        metric1 = col1.empty()
        metric2 = col2.empty()
        metric3 = col3.empty()
        metric4 = col4.empty()

    def update_progress(frame_num, total_frames, vehicle_count, congestion_level):
        progress = frame_num / max(1, total_frames)
        progress_bar.progress(progress)
        status_text.info(f"Processing: {progress * 100:.1f}% complete")
        frame_info.write(
            f"Frame **{frame_num:,}** / **{total_frames:,}** | "
            f"Vehicles: **{vehicle_count}** | Congestion: **{congestion_level}**"
        )
        metric1.metric("Progress", f"{progress * 100:.1f}%")
        metric2.metric("Current Vehicles", vehicle_count)
        metric3.metric("Congestion", congestion_level)
        metric4.metric("Frames Done", f"{frame_num:,}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path = "output/processed_video.mp4"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps if fps > 0 else 25.0,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to create output video: {output_path}")

    frame_num = 0
    vehicle_counts = []
    congestion_levels = []
    total_detections = 0
    unique_ids = set()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections, _ = detector.detect_frame(frame, use_tracker=True, frame_idx=frame_num)
        base_frame = detector._last_detection_frame if detector._last_detection_frame is not None else frame
        annotated = detector.draw_detections(base_frame, detections, frame_idx=frame_num)
        writer.write(annotated)

        count = len(detections)
        congestion = _congestion_from_count(count)
        vehicle_counts.append(count)
        congestion_levels.append(congestion)
        total_detections += count
        for det in detections:
            unique_ids.add(det.get("track_id"))

        update_progress(frame_num + 1, max(1, total_frames), count, congestion)
        frame_num += 1

    cap.release()
    writer.release()
    progress_bar.progress(100)
    status_text.success("Processing COMPLETE")

    return {
        "frames_processed": frame_num,
        "total_detections": total_detections,
        "avg_vehicles_per_frame": float(np.mean(vehicle_counts)) if vehicle_counts else 0.0,
        "unique_vehicles": len([v for v in unique_ids if v is not None]),
        "vehicle_counts": vehicle_counts,
        "congestion_levels": congestion_levels,
    }


def display_video_analysis(stats):
    if stats is None:
        st.error("No statistics available")
        return

    st.success("Video analysis complete")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Frames Processed", stats["frames_processed"])
    col2.metric("Total Detections", stats["total_detections"])
    col3.metric("Avg Vehicles/Frame", f"{stats['avg_vehicles_per_frame']:.1f}")
    col4.metric("Unique Vehicles", stats["unique_vehicles"])

    st.subheader("Traffic Congestion Analysis")
    c1, c2 = st.columns(2)

    if stats["vehicle_counts"]:
        fig_count = go.Figure()
        fig_count.add_trace(
            go.Scatter(
                y=stats["vehicle_counts"],
                mode="lines+markers",
                name="Vehicle Count",
                line=dict(color="#667eea", width=2),
                fill="tozeroy",
            )
        )
        fig_count.update_layout(
            title="Vehicle Count Over Time",
            xaxis_title="Frame",
            yaxis_title="Number of Vehicles",
            hovermode="x unified",
            template="plotly_dark",
        )
        c1.plotly_chart(fig_count, use_container_width=True)

    if stats["congestion_levels"]:
        congestion_counts = {}
        for level in stats["congestion_levels"]:
            congestion_counts[level] = congestion_counts.get(level, 0) + 1
        fig_cong = go.Figure(
            data=[
                go.Bar(
                    x=list(congestion_counts.keys()),
                    y=list(congestion_counts.values()),
                    marker_color=["green", "yellow", "orange", "red"][: len(congestion_counts)],
                )
            ]
        )
        fig_cong.update_layout(
            title="Congestion Level Distribution",
            xaxis_title="Congestion Level",
            yaxis_title="Frames",
            template="plotly_dark",
        )
        c2.plotly_chart(fig_cong, use_container_width=True)

    output_file = Path("output/processed_video.mp4")
    if output_file.exists():
        with open(output_file, "rb") as f:
            st.download_button(
                label="Download Processed Video",
                data=f.read(),
                file_name="processed_traffic_video.mp4",
                mime="video/mp4",
            )


if input_source == "Upload Video":
    st.subheader("Upload Traffic Video")
    uploaded_file = st.file_uploader("Choose an MP4 video file", type=["mp4", "avi", "mov"])

    if uploaded_file is not None:
        c1, c2 = st.columns([2, 1])
        with c1:
            st.video(uploaded_file)
        with c2:
            st.info(f"File: {uploaded_file.name}")
            st.info(f"Size: {uploaded_file.size / (1024 * 1024):.2f} MB")

        if st.button("Analyze Video", key="analyze_video"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_path = tmp_file.name

            stats = process_video_file(tmp_path, st.session_state.detector.conf_threshold)
            display_video_analysis(stats)

elif input_source == "Upload Image":
    st.subheader("Upload Traffic Image")
    uploaded_file = st.file_uploader("Choose an image file", type=["jpg", "jpeg", "png", "bmp"])

    if uploaded_file is not None:
        image_pil = Image.open(uploaded_file).convert("RGB")
        image_rgb = np.array(image_pil)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        c1, c2 = st.columns(2)
        c1.image(image_rgb, caption="Original Image", use_column_width=True)

        with c2:
            if st.button("Detect Vehicles"):
                detections, _ = st.session_state.detector.detect_frame(image_bgr, use_tracker=False, frame_idx=0)
                base_frame = (
                    st.session_state.detector._last_detection_frame
                    if st.session_state.detector._last_detection_frame is not None
                    else image_bgr
                )
                annotated_bgr = st.session_state.detector.draw_detections(base_frame, detections, frame_idx=0)
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                st.image(annotated_rgb, caption="Detected Vehicles", use_container_width=True)

                st.subheader("Detection Statistics")
                a, b, d = st.columns(3)
                a.metric("Vehicles Detected", len(detections))
                b.metric("Congestion Level", _congestion_from_count(len(detections)))
                d.metric("Green Light", f"{_recommended_green_time(len(detections))}s")

                vehicle_types = st.session_state.detector.count_by_type(detections)
                if vehicle_types:
                    df_vehicles = pd.DataFrame(list(vehicle_types.items()), columns=["Type", "Count"])
                    cc1, cc2 = st.columns([2, 1])
                    fig = px.bar(
                        df_vehicles,
                        x="Type",
                        y="Count",
                        title="Vehicles by Type",
                        color="Count",
                        color_continuous_scale="Viridis",
                    )
                    cc1.plotly_chart(fig, use_container_width=True)
                    cc2.dataframe(df_vehicles, use_container_width=True)

else:
    st.subheader("Demo: Traffic Analysis Simulation")
    if st.button("Run Demo Analysis"):
        demo_vehicles = {"cars": 12, "trucks": 3, "buses": 2, "motorcycles": 5, "bicycles": 1}
        total_vehicles = sum(demo_vehicles.values())
        congestion_level = _congestion_from_count(total_vehicles)
        green_time = _recommended_green_time(total_vehicles)

        progress_bar = st.progress(0)
        for i in range(100):
            progress_bar.progress(i / 100)
        progress_bar.progress(100)

        st.success("Demo analysis complete")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Vehicles", total_vehicles)
        c2.metric("Congestion", congestion_level)
        c3.metric("Green Light", f"{green_time}s")
        c4.metric("Avg Speed", "28.5 km/h")

        fig = px.pie(
            values=list(demo_vehicles.values()),
            names=list(demo_vehicles.keys()),
            title="Vehicle Type Distribution",
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        st.plotly_chart(fig, use_container_width=True)

