"""
Traffic Vision Dashboard
Upload 4 videos, process, and inspect full feature outputs.
"""

from __future__ import annotations

import os
import tempfile
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from intersection import IntersectionProcessor
from report_generator import ReportGenerator


st.set_page_config(
    page_title="Traffic Vision Dashboard",
    page_icon="Traffic",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.stMetric {
    background-color: #f0f2f6;
    padding: 20px;
    border-radius: 10px;
}
.direction-label {
    font-size: 20px;
    font-weight: bold;
    padding: 8px;
    border-radius: 6px;
    text-align: center;
}
.north { background-color: #e8f4f8; color: #0066cc; }
.south { background-color: #ffe8e8; color: #cc0000; }
.east { background-color: #e8f8e8; color: #00aa00; }
.west { background-color: #f8e8f8; color: #990099; }
</style>
""",
    unsafe_allow_html=True,
)

st.title("Traffic Vision Dashboard")
st.caption("AI-Powered 4-Way Intersection Traffic Analysis")

if "processing_result" not in st.session_state:
    st.session_state.processing_result = None
if "output_video_path" not in st.session_state:
    st.session_state.output_video_path = "output/processed_intersection.mp4"
if "report_pdf_path" not in st.session_state:
    st.session_state.report_pdf_path = None

with st.sidebar:
    st.header("Configuration")
    skip_frames = st.slider("Skip Frames", 1, 5, 2, help="Process every Nth frame")
    conf_threshold = st.slider("Confidence Threshold", 0.1, 1.0, 0.4, help="Object detection confidence")
    max_frames = st.number_input("Max Frames to Process", 50, 10000, 500, help="Limit frames for faster processing")

    st.subheader("Detection Features")
    counting_line = st.toggle("Vehicle Counting Line", True)
    heatmap_mode = st.toggle("Traffic Heatmap", False)
    night_mode = st.toggle("Night Mode Auto", True)
    plate_reading = st.toggle("Number Plate OCR", False)
    density_chart = st.toggle("Live Density Chart", True)


def _save_upload_to_temp(uploaded_file, direction: str) -> str:
    tmp_dir = tempfile.gettempdir()
    path = os.path.join(tmp_dir, f"traffic_vision_{direction.lower()}_{uploaded_file.name}")
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return path


st.header("Upload Traffic Videos")
st.info("Upload 4 videos - one for each direction (North, South, East, West).")

col1, col2 = st.columns(2)
with col1:
    st.markdown('<div class="direction-label north">NORTH</div>', unsafe_allow_html=True)
    north_file = st.file_uploader("North Camera", type=["mp4", "avi", "mov"], key="north")
    st.markdown('<div class="direction-label south">SOUTH</div>', unsafe_allow_html=True)
    south_file = st.file_uploader("South Camera", type=["mp4", "avi", "mov"], key="south")

with col2:
    st.markdown('<div class="direction-label east">EAST</div>', unsafe_allow_html=True)
    east_file = st.file_uploader("East Camera", type=["mp4", "avi", "mov"], key="east")
    st.markdown('<div class="direction-label west">WEST</div>', unsafe_allow_html=True)
    west_file = st.file_uploader("West Camera", type=["mp4", "avi", "mov"], key="west")

if st.button("Start Processing", use_container_width=True, type="primary"):
    if not all([north_file, south_file, east_file, west_file]):
        st.error("Please upload all 4 videos first.")
    else:
        with st.spinner("Processing videos... this can take a few minutes."):
            video_paths = {
                "North": _save_upload_to_temp(north_file, "North"),
                "South": _save_upload_to_temp(south_file, "South"),
                "East": _save_upload_to_temp(east_file, "East"),
                "West": _save_upload_to_temp(west_file, "West"),
            }

            processor = IntersectionProcessor(
                video_paths=video_paths,
                output_path=st.session_state.output_video_path,
                skip_frames=skip_frames,
                conf_threshold=conf_threshold,
                counting_line=counting_line,
                heatmap_mode=heatmap_mode,
                night_mode=night_mode,
                plate_reading=plate_reading,
                density_chart=density_chart,
            )
            success = processor.process(total_frames_to_process=int(max_frames))
            if success:
                st.session_state.processing_result = processor.get_statistics()
                st.success("Processing complete.")
                st.balloons()
            else:
                st.error("Processing failed.")


result = st.session_state.processing_result
if result:
    st.divider()
    tabs = st.tabs(
        [
            "Annotated Video",
            "Heatmap Image",
            "Number Plates Log",
            "Pedestrian Alerts Log",
            "Density Chart",
        ]
    )

    with tabs[0]:
        st.subheader("Processed Intersection Video")
        counts = result.get("vehicle_counts", {})
        alerts = result.get("alerts", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("North Vehicles", counts.get("North", 0))
        c2.metric("South Vehicles", counts.get("South", 0))
        c3.metric("East Vehicles", counts.get("East", 0))
        c4.metric("West Vehicles", counts.get("West", 0))

        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Total Alerts", alerts.get("total_alerts", 0))
        a2.metric("Red Light", alerts.get("red_light_violations", 0))
        a3.metric("Collision Risks", alerts.get("collision_risks", 0))
        a4.metric("Wrong Way", alerts.get("wrong_way_detections", 0))

        video_path = result.get("output_video", st.session_state.output_video_path)
        if os.path.exists(video_path):
            with open(video_path, "rb") as f:
                video_bytes = f.read()
            st.video(video_bytes)
            st.download_button(
                "Download Processed Video",
                data=video_bytes,
                file_name=f"intersection_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4",
                mime="video/mp4",
            )
        else:
            st.warning(f"Output video not found at: {video_path}")

    with tabs[1]:
        st.subheader("Traffic Heatmap")
        heatmaps = result.get("heatmap_images", {})
        if not heatmaps:
            st.info("Heatmap mode was disabled or no heatmap image was generated.")
        else:
            cols = st.columns(2)
            idx = 0
            for direction, path in heatmaps.items():
                if os.path.exists(path):
                    with cols[idx % 2]:
                        st.image(path, caption=f"{direction} Heatmap", use_container_width=True)
                    idx += 1

    with tabs[2]:
        st.subheader("Number Plates Log")
        plate_rows = []
        plates_log = result.get("plates_log", {})
        for direction, entries in plates_log.items():
            for vehicle_id, plate_info in entries.items():
                plate_rows.append(
                    {
                        "Direction": direction,
                        "Vehicle ID": vehicle_id,
                        "Plate": plate_info.get("plate", ""),
                        "Confidence": float(plate_info.get("confidence", 0.0)),
                        "Frame": int(plate_info.get("frame", 0)),
                    }
                )
        if plate_rows:
            st.dataframe(pd.DataFrame(plate_rows), use_container_width=True)
        else:
            st.info("Plate OCR disabled or no plates detected.")

    with tabs[3]:
        st.subheader("Pedestrian Alerts Log")
        ped_rows = []
        for event in result.get("pedestrian_alerts", []):
            ped_rows.append(
                {
                    "Frame": event.get("frame"),
                    "Type": event.get("type"),
                    "Vehicle ID": event.get("vehicle_id"),
                    "Direction": event.get("direction", "N/A"),
                    "Position": event.get("position"),
                    "Message": event.get("message", ""),
                }
            )
        if ped_rows:
            st.dataframe(pd.DataFrame(ped_rows), use_container_width=True)
        else:
            st.info("No pedestrian alerts detected.")

    with tabs[4]:
        st.subheader("Live Density Chart (Processed Data)")
        density_data = result.get("density_data", {})
        if not density_data:
            st.info("Density chart was disabled or no density samples were recorded.")
        else:
            fig = go.Figure()
            for direction, values in density_data.items():
                if not values:
                    continue
                x_axis = list(range(len(values)))
                fig.add_trace(
                    go.Scatter(
                        x=x_axis,
                        y=values,
                        mode="lines+markers",
                        name=direction,
                    )
                )
            fig.update_layout(
                title="Vehicles per Second (Last Samples)",
                xaxis_title="Seconds (sample index)",
                yaxis_title="Vehicle Count",
                template="plotly_dark",
                height=420,
            )
            st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Export Report")
    if st.button("Generate PDF Report", use_container_width=False):
        report_data = result.get("report_data", {})
        generator = ReportGenerator(report_data)
        pdf_path = os.path.join("output", "traffic_report.pdf")
        generator.generate(pdf_path)
        st.session_state.report_pdf_path = pdf_path
        st.success(f"Report generated: {pdf_path}")

    if st.session_state.report_pdf_path and os.path.exists(st.session_state.report_pdf_path):
        with open(st.session_state.report_pdf_path, "rb") as f:
            st.download_button(
                "Download PDF Report",
                data=f.read(),
                file_name=f"traffic_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf",
            )

