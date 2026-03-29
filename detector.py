"""
Vehicle Detection and Feature Integration Module - YOLOv8 based.
Configured for Indian traffic use cases and extended analytics features.
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from counting_line import CountingLine
from density_chart import DensityTracker
from heatmap import TrafficHeatmap
from night_mode import NightModeEnhancer
from pedestrian_alert import PedestrianAlert
from plate_reader import PlateReader
from speed import SpeedEstimator
from wrong_way import WrongWayDetector

# Disable model fusion to avoid Python 3.14 compatibility issues.
os.environ["YOLOv8_FUSE"] = "0"


def patch_ultralytics_compatibility():
    """Patch ultralytics fuse for environments where Conv.bn is missing."""
    try:
        from ultralytics.nn.tasks import DetectionModel

        original_fuse_method = DetectionModel.fuse

        def safe_fuse(self, verbose=True):
            try:
                return original_fuse_method(self, verbose)
            except AttributeError as exc:
                if "'Conv' object has no attribute 'bn'" in str(exc) or "has no attribute 'bn'" in str(exc):
                    print("Warning: Conv-BN fusion skipped for compatibility.")
                    return self
                raise

        DetectionModel.fuse = safe_fuse
        print("Patched ultralytics DetectionModel.fuse()")
    except Exception as exc:
        print(f"Warning: Could not patch ultralytics: {exc}")


patch_ultralytics_compatibility()


VEHICLE_CLASSES = {
    0: {"name": "Person", "color": (255, 0, 255)},      # Magenta
    2: {"name": "Car", "color": (0, 255, 0)},           # Green
    3: {"name": "Motorbike", "color": (0, 165, 255)},   # Orange
    5: {"name": "Bus", "color": (255, 255, 0)},         # Yellow
    7: {"name": "Truck", "color": (0, 255, 255)},       # Cyan
}


class VehicleDetector:
    """Detect, track, annotate, and aggregate traffic features."""

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        conf_threshold: float = 0.45,
        direction: str = "North",
        enable_counting_line: bool = True,
        enable_heatmap: bool = False,
        enable_night_mode: bool = True,
        enable_plate_reader: bool = False,
        enable_density_chart: bool = True,
        shared_model: Optional[YOLO] = None,
    ):
        self.model = shared_model if shared_model is not None else YOLO(model_name)
        self.model_name = model_name
        self.conf_threshold = float(conf_threshold)
        self.direction = direction

        self.enable_counting_line = bool(enable_counting_line)
        self.enable_heatmap = bool(enable_heatmap)
        self.enable_night_mode = bool(enable_night_mode)
        self.enable_plate_reader = bool(enable_plate_reader)
        self.enable_density_chart = bool(enable_density_chart)

        self.frame_index = 0
        self.total_frames = 0
        self._helpers_initialized = False
        self._last_detection_frame = None
        self._pending_alerts = []
        self._wrong_way_alerted_ids = set()

        self.counting_line: Optional[CountingLine] = None
        self.heatmap: Optional[TrafficHeatmap] = None
        self.wrong_way = WrongWayDetector(direction=direction)
        self.night_mode = NightModeEnhancer(auto=True, threshold=80)
        self.plate_reader = PlateReader() if self.enable_plate_reader else None
        self.pedestrian_alert: Optional[PedestrianAlert] = None
        self.density_tracker: Optional[DensityTracker] = None
        self.speed_estimator = SpeedEstimator(frame_rate=25.0)

        self.track_ids_seen = set()
        self.speed_samples: List[Tuple[int, float]] = []
        self.vehicle_type_totals = defaultdict(int)
        self.vehicle_counts_series = []
        self.congestion_levels = []

        self.report_data = {
            "analysis_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "direction": self.direction,
            "video_filename": "",
            "frames_processed": 0,
            "total_detections": 0,
            "vehicle_type_totals": {},
            "avg_vehicles_per_frame": 0.0,
            "average_congestion_level": "N/A",
            "peak_congestion_frame": 0,
            "congestion_levels": [],
            "counting_line": {"in": 0, "out": 0, "total": 0},
            "wrong_way_ids": [],
            "pedestrian_alerts": [],
            "plates": {},
            "density_data": [],
            "speed_stats": {},
            "speed_distribution": {},
            "alerts": {
                "total_alerts": 0,
                "red_light_violations": 0,
                "collision_risks": 0,
                "wrong_way": 0,
                "pedestrian": 0,
                "red_light_frames": [],
                "collision_details": [],
            },
        }

    def _init_helpers(self, frame: np.ndarray, fps: float = 25.0):
        if self._helpers_initialized:
            return
        h, w = frame.shape[:2]
        if self.enable_counting_line:
            self.counting_line = CountingLine(h, w)
        if self.enable_heatmap:
            self.heatmap = TrafficHeatmap(h, w)
        if self.enable_density_chart:
            self.density_tracker = DensityTracker(fps=max(1, int(round(fps))))
        self.pedestrian_alert = PedestrianAlert(frame_width=w, frame_height=h)
        self.speed_estimator.frame_rate = float(fps)
        self._helpers_initialized = True

    @staticmethod
    def _get_congestion_level(vehicle_count: int) -> str:
        if vehicle_count < 5:
            return "LOW"
        if vehicle_count < 15:
            return "MEDIUM"
        if vehicle_count < 25:
            return "HIGH"
        return "CRITICAL"

    def _record_alert(self, alert_type: str, frame_idx: int, details: Optional[dict] = None):
        payload = {"type": alert_type, "frame": frame_idx, "direction": self.direction}
        if details:
            payload.update(details)
        self._pending_alerts.append(payload)

        self.report_data["alerts"]["total_alerts"] += 1
        if alert_type == "WRONG_WAY":
            self.report_data["alerts"]["wrong_way"] += 1
        elif alert_type.startswith("PEDESTRIAN") or alert_type in {"PERSON_STANDING_ON_ROAD", "COLLISION_IMMINENT"}:
            self.report_data["alerts"]["pedestrian"] += 1
        elif alert_type == "RED_LIGHT":
            self.report_data["alerts"]["red_light_violations"] += 1
            self.report_data["alerts"]["red_light_frames"].append(frame_idx)
        elif alert_type == "COLLISION":
            self.report_data["alerts"]["collision_risks"] += 1
            self.report_data["alerts"]["collision_details"].append(str(details or {}))

    def get_pending_alerts(self) -> List[Dict]:
        alerts = list(self._pending_alerts)
        self._pending_alerts.clear()
        return alerts

    def _extract_vehicles(self, result, frame: np.ndarray) -> List[Dict]:
        detections_list = []
        has_tracking = result.boxes.id is not None

        for idx, (x1, y1, x2, y2) in enumerate(result.boxes.xyxy.cpu().numpy()):
            class_id = int(result.boxes.cls[idx].cpu().numpy())
            conf = float(result.boxes.conf[idx].cpu().numpy())
            if class_id not in VEHICLE_CLASSES:
                continue

            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            width = x2 - x1
            height = y2 - y1
            center = ((x1 + x2) // 2, (y1 + y2) // 2)

            vehicle_name = VEHICLE_CLASSES[class_id]["name"]
            if class_id == 3 and width < 80:
                vehicle_name = "Auto Rickshaw"

            track_id = int(result.boxes.id[idx].cpu().numpy()) if has_tracking else idx
            detections_list.append(
                {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "track_id": track_id,
                    "class_id": class_id,
                    "type": vehicle_name,
                    "confidence": conf,
                    "color": VEHICLE_CLASSES[class_id]["color"],
                    "width": width,
                    "height": height,
                    "center": center,
                    "wrong_way": False,
                    "plate": "",
                }
            )

        return detections_list

    def detect_frame(self, frame: np.ndarray, use_tracker: bool = True, frame_idx: Optional[int] = None):
        """
        Detect and track vehicles in one frame.
        Returns (detections_list, raw_yolo_result)
        """
        if frame_idx is None:
            frame_idx = self.frame_index
            self.frame_index += 1
        else:
            self.frame_index = frame_idx + 1

        work_frame = frame.copy()
        if self.enable_night_mode:
            work_frame = self.night_mode.enhance(work_frame)
        self._last_detection_frame = work_frame

        self._init_helpers(work_frame)

        if use_tracker:
            results = self.model.track(work_frame, conf=self.conf_threshold, persist=True, verbose=False)
        else:
            results = self.model.predict(work_frame, conf=self.conf_threshold, verbose=False)

        result = results[0]
        detections_list = self._extract_vehicles(result, work_frame)
        detections_list = self.speed_estimator.estimate_speed(detections_list)

        # Update feature modules
        if self.counting_line:
            for det in detections_list:
                cx, cy = det["center"]
                self.counting_line.update(det["track_id"], cx, cy)

        if self.heatmap:
            self.heatmap.update(detections_list)

        if self.density_tracker:
            self.density_tracker.update(len(detections_list), frame_idx)

        for det in detections_list:
            tid = det["track_id"]
            cx, cy = det["center"]
            is_wrong = self.wrong_way.update(tid, cx, cy)
            det["wrong_way"] = is_wrong or self.wrong_way.is_vehicle_wrong_way(tid)
            if det["wrong_way"] and tid not in self._wrong_way_alerted_ids:
                self._wrong_way_alerted_ids.add(tid)
                self._record_alert("WRONG_WAY", frame_idx, {"vehicle_id": tid})

            if self.plate_reader and det["class_id"] != 0:
                det["plate"] = self.plate_reader.read_plate(work_frame, det, tid, frame_idx)

        ped_alerts = self.pedestrian_alert.check(detections_list, frame_idx) if self.pedestrian_alert else []
        for alert in ped_alerts:
            self._record_alert(alert["type"], frame_idx, alert)

        # Aggregate for reporting
        self.vehicle_counts_series.append(len(detections_list))
        congestion_level = self._get_congestion_level(len(detections_list))
        self.congestion_levels.append(congestion_level)

        for det in detections_list:
            self.vehicle_type_totals[det["type"]] += 1
            if det["track_id"] is not None:
                self.track_ids_seen.add(det["track_id"])
            speed = float(det.get("speed_kmh", 0.0))
            if speed > 0:
                self.speed_samples.append((det.get("track_id", -1), speed))

        return detections_list, result

    def count_by_type(self, detections: List[Dict]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for det in detections:
            vtype = det["type"]
            counts[vtype] = counts.get(vtype, 0) + 1
        return counts

    def draw_detections(self, frame: np.ndarray, detections_list: List[Dict], frame_idx: Optional[int] = None) -> np.ndarray:
        if frame_idx is None:
            frame_idx = max(0, self.frame_index - 1)
        annotated = frame.copy()

        # Heatmap overlay every 30 frames
        if self.heatmap and frame_idx % 30 == 0:
            annotated = self.heatmap.get_overlay(annotated)

        for det in detections_list:
            x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
            color = (0, 0, 255) if det.get("wrong_way", False) else det["color"]
            thickness = 4 if det.get("wrong_way", False) else 3
            conf = det["confidence"]
            vehicle_type = det["type"]
            speed = float(det.get("speed_kmh", 0.0))

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            label = f"{vehicle_type.lower()} ({conf:.0%})"
            if speed > 0:
                label = f"{label} {speed:.1f}km/h"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0]
            cv2.rectangle(
                annotated,
                (x1, max(0, y1 - label_size[1] - 10)),
                (x1 + label_size[0] + 8, y1),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 4, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if self.plate_reader and det.get("plate"):
                annotated = self.plate_reader.draw_plate(annotated, det, det["plate"])

        annotated = self.wrong_way.draw_warnings(
            annotated,
            boxes=detections_list,
            ids=self.wrong_way.get_wrong_way_ids(),
            frame_idx=frame_idx,
        )

        if self.pedestrian_alert:
            annotated = self.pedestrian_alert.draw_warnings(annotated, detections_list, frame_idx)

        if self.counting_line:
            annotated = self.counting_line.draw(annotated)

        if self.density_tracker:
            annotated = self.density_tracker.overlay_on_frame(annotated)

        if self.enable_night_mode and self.night_mode.last_enhanced:
            text = "NIGHT MODE"
            tw, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            x = max(10, annotated.shape[1] - tw - 12)
            cv2.putText(
                annotated,
                text,
                (x, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return annotated

    def _build_speed_stats(self):
        if not self.speed_samples:
            return {
                "average": 0.0,
                "max": 0.0,
                "min": 0.0,
                "fastest_vehicle": {"id": "N/A", "speed": 0.0},
                "slowest_vehicle": {"id": "N/A", "speed": 0.0},
            }, {"0-10": 0, "10-30": 0, "30-50": 0, "50+": 0}

        speeds = np.array([s for _, s in self.speed_samples], dtype=np.float32)
        ids = [i for i, _ in self.speed_samples]
        max_idx = int(np.argmax(speeds))
        min_idx = int(np.argmin(speeds))

        distribution = {
            "0-10": int(np.sum((speeds >= 0) & (speeds < 10))),
            "10-30": int(np.sum((speeds >= 10) & (speeds < 30))),
            "30-50": int(np.sum((speeds >= 30) & (speeds < 50))),
            "50+": int(np.sum(speeds >= 50)),
        }

        stats = {
            "average": float(np.mean(speeds)),
            "max": float(np.max(speeds)),
            "min": float(np.min(speeds)),
            "fastest_vehicle": {"id": ids[max_idx], "speed": float(speeds[max_idx])},
            "slowest_vehicle": {"id": ids[min_idx], "speed": float(speeds[min_idx])},
        }
        return stats, distribution

    def get_report_data(self) -> Dict:
        speeds, speed_dist = self._build_speed_stats()
        vehicle_counts = self.vehicle_counts_series or [0]
        congestion_counts = defaultdict(int)
        for lv in self.congestion_levels:
            congestion_counts[lv] += 1
        avg_congestion = max(congestion_counts.items(), key=lambda kv: kv[1])[0] if congestion_counts else "N/A"
        peak_frame = int(np.argmax(vehicle_counts)) if vehicle_counts else 0

        self.report_data.update(
            {
                "frames_processed": len(self.vehicle_counts_series),
                "total_detections": int(sum(self.vehicle_counts_series)),
                "vehicle_type_totals": dict(self.vehicle_type_totals),
                "avg_vehicles_per_frame": float(np.mean(vehicle_counts)),
                "average_congestion_level": avg_congestion,
                "peak_congestion_frame": peak_frame,
                "congestion_levels": list(self.congestion_levels),
                "wrong_way_ids": sorted(self.wrong_way.get_wrong_way_ids()),
                "pedestrian_alerts": self.pedestrian_alert.get_pedestrian_log() if self.pedestrian_alert else [],
                "plates": self.plate_reader.get_all_plates() if self.plate_reader else {},
                "density_data": self.density_tracker.get_data() if self.density_tracker else [],
                "speed_stats": speeds,
                "speed_distribution": speed_dist,
            }
        )

        if self.counting_line:
            self.report_data["counting_line"] = self.counting_line.get_counts()

        return self.report_data

    def process_video(
        self,
        video_path: str,
        output_path: str,
        progress_callback=None,
        max_frames: Optional[int] = None,
        use_tracker: bool = True,
    ) -> Dict:
        """Process full video and save annotated output."""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Input video not found: {video_path}")

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total_frames = min(total_frames, int(max_frames))

        self._init_helpers(np.zeros((max(1, height), max(1, width), 3), dtype=np.uint8), fps=fps)
        self.report_data["video_filename"] = os.path.basename(video_path)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps if fps > 0 else 25.0, (width, height))
        if not out.isOpened():
            cap.release()
            raise RuntimeError(f"Unable to create output video: {output_path}")

        frame_num = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if max_frames and frame_num >= max_frames:
                break

            detections, _ = self.detect_frame(frame, use_tracker=use_tracker, frame_idx=frame_num)
            base_frame = self._last_detection_frame if self._last_detection_frame is not None else frame
            annotated = self.draw_detections(base_frame, detections, frame_idx=frame_num)
            out.write(annotated)

            if progress_callback:
                congestion = self._get_congestion_level(len(detections))
                progress_callback(frame_num + 1, max(1, total_frames), len(detections), congestion)

            frame_num += 1

        cap.release()
        out.release()

        heatmap_path = None
        if self.heatmap:
            heatmap_path = os.path.join(os.path.dirname(output_path) or ".", "heatmap.jpg")
            self.heatmap.save_heatmap(heatmap_path)

        report_data = self.get_report_data()
        stats = {
            "frames_processed": frame_num,
            "total_detections": int(sum(self.vehicle_counts_series)),
            "avg_vehicles_per_frame": float(np.mean(self.vehicle_counts_series)) if self.vehicle_counts_series else 0.0,
            "unique_vehicles": len(self.track_ids_seen),
            "vehicle_counts": list(self.vehicle_counts_series),
            "congestion_levels": list(self.congestion_levels),
            "vehicle_type_totals": dict(self.vehicle_type_totals),
            "counting_line": self.counting_line.get_counts() if self.counting_line else {"in": 0, "out": 0, "total": 0},
            "wrong_way_ids": sorted(self.wrong_way.get_wrong_way_ids()),
            "pedestrian_alerts": self.pedestrian_alert.get_pedestrian_log() if self.pedestrian_alert else [],
            "plates": self.plate_reader.get_all_plates() if self.plate_reader else {},
            "unique_plates": self.plate_reader.get_unique_plates() if self.plate_reader else [],
            "density_data": self.density_tracker.get_data() if self.density_tracker else [],
            "heatmap_path": heatmap_path,
            "report_data": report_data,
            "alerts": report_data.get("alerts", {}),
        }
        return stats


def _parse_args():
    parser = argparse.ArgumentParser(description="Smart Traffic Vision - Detector CLI")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--output", type=str, default="output/processed_video.mp4", help="Path to output video")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="YOLO model filename")
    parser.add_argument("--conf", type=float, default=0.45, help="Confidence threshold")
    parser.add_argument("--direction", type=str, default="North", choices=["North", "South", "East", "West"])
    parser.add_argument("--heatmap", action="store_true", help="Enable traffic heatmap")
    parser.add_argument("--plates", action="store_true", help="Enable number plate OCR")
    parser.add_argument("--density", dest="density", action="store_true", default=True, help="Enable density chart")
    parser.add_argument("--no-density", dest="density", action="store_false", help="Disable density chart")
    parser.add_argument("--night", nargs="?", const="auto", default="auto", choices=["auto", "on", "off"])
    parser.add_argument("--no-counting-line", dest="counting_line", action="store_false", default=True)
    parser.add_argument("--frames", type=int, default=None, help="Limit number of frames to process")
    return parser.parse_args()


def main():
    args = _parse_args()

    detector = VehicleDetector(
        model_name=args.model,
        conf_threshold=args.conf,
        direction=args.direction,
        enable_counting_line=args.counting_line,
        enable_heatmap=args.heatmap,
        enable_night_mode=args.night != "off",
        enable_plate_reader=args.plates,
        enable_density_chart=args.density,
    )
    if args.night == "on":
        detector.night_mode.set_manual(True)

    print(f"Processing video: {args.video}")
    stats = detector.process_video(
        video_path=args.video,
        output_path=args.output,
        max_frames=args.frames,
        use_tracker=True,
    )

    print("\n" + "=" * 72)
    print("SMART TRAFFIC VISION - PROCESSING SUMMARY")
    print("=" * 72)
    print(f"Frames processed:      {stats['frames_processed']}")
    print(f"Total detections:      {stats['total_detections']}")
    print(f"Avg vehicles/frame:    {stats['avg_vehicles_per_frame']:.2f}")
    print(f"Unique track IDs:      {stats['unique_vehicles']}")
    print(f"Counting line IN/OUT:  {stats['counting_line']['in']} / {stats['counting_line']['out']}")
    print(f"Wrong-way IDs:         {stats['wrong_way_ids']}")
    print(f"Pedestrian alerts:     {len(stats['pedestrian_alerts'])}")
    print(f"Unique plates:         {len(stats['unique_plates'])}")
    if stats.get("heatmap_path"):
        print(f"Heatmap saved:         {stats['heatmap_path']}")
    print(f"Output video:          {args.output}")
    print("=" * 72)


if __name__ == "__main__":
    main()

