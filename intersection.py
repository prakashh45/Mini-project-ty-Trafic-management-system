"""
4-Way Intersection Multi-Camera Traffic Management System.
Canonical processing pipeline: dashboard.py + intersection.py + detector.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
from ultralytics import YOLO

from alert import AlertSystem
from detector import VehicleDetector
from signal_manager import SignalManager


class IntersectionProcessor:
    """Process 4 directional streams into one analyzed grid video."""

    def __init__(
        self,
        video_paths: Optional[Dict[str, str]] = None,
        output_path: str = "output/intersection_output.mp4",
        skip_frames: int = 2,
        conf_threshold: float = 0.4,
        counting_line: bool = True,
        heatmap_mode: bool = False,
        night_mode: bool = True,
        plate_reading: bool = False,
        density_chart: bool = True,
    ):
        self.video_paths = video_paths or {
            "North": "videos/traffic.mp4",
            "South": "videos/traffic.mp4",
            "East": "videos/traffic.mp4",
            "West": "videos/traffic.mp4",
        }
        self.directions = ["North", "South", "East", "West"]
        self.output_path = output_path
        self.skip_frames = max(1, int(skip_frames))
        self.conf_threshold = float(conf_threshold)

        self.flags = {
            "counting_line": bool(counting_line),
            "heatmap_mode": bool(heatmap_mode),
            "night_mode": bool(night_mode),
            "plate_reading": bool(plate_reading),
            "density_chart": bool(density_chart),
        }

        print("Loading shared YOLO model...")
        self.shared_model = YOLO("yolov8n.pt")
        print("Shared YOLO loaded: yolov8n.pt")

        self.detectors = {
            direction: VehicleDetector(
                shared_model=self.shared_model,
                conf_threshold=self.conf_threshold,
                direction=direction,
                enable_counting_line=self.flags["counting_line"],
                enable_heatmap=self.flags["heatmap_mode"],
                enable_night_mode=self.flags["night_mode"],
                enable_plate_reader=self.flags["plate_reading"],
                enable_density_chart=self.flags["density_chart"],
            )
            for direction in self.directions
        }

        self.signal_manager = SignalManager()
        self.alert_system = AlertSystem()
        self.captures: Dict[str, cv2.VideoCapture] = {}
        self.frame_info = {d: {"width": 0, "height": 0, "fps": 25.0, "total_frames": 0} for d in self.directions}
        self.latest_frames = {d: None for d in self.directions}
        self.vehicle_counts = {d: 0 for d in self.directions}
        self.frame_count = 0
        self.last_progress_frame = 0
        self.heatmap_images = {}

    def _initialize_captures(self) -> bool:
        for direction in self.directions:
            path = self.video_paths[direction]
            if not os.path.exists(path):
                print(f"Warning: missing video for {direction}: {path}")
                return False

            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                print(f"Warning: cannot open video for {direction}: {path}")
                return False

            self.captures[direction] = cap
            self.frame_info[direction] = {
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps": float(cap.get(cv2.CAP_PROP_FPS) or 25.0),
                "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            }
            print(f"{direction}: {self.frame_info[direction]}")
        return True

    def _read_frame(self, direction: str):
        cap = self.captures[direction]
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
        if not ret:
            return None
        return frame

    def _skip_extra_frames(self, direction: str):
        if self.skip_frames <= 1:
            return
        cap = self.captures[direction]
        for _ in range(self.skip_frames - 1):
            cap.grab()

    def _draw_direction_label(self, frame: np.ndarray, direction: str) -> np.ndarray:
        annotated = frame.copy()
        cv2.rectangle(annotated, (0, 0), (320, 64), (0, 0, 0), -1)
        cv2.rectangle(annotated, (0, 0), (320, 64), (255, 255, 255), 2)
        color = (0, 255, 0) if self.signal_manager.is_green(direction) else (0, 0, 255)
        cv2.putText(annotated, direction.upper(), (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        cv2.putText(
            annotated,
            f"Vehicles: {self.vehicle_counts.get(direction, 0)}",
            (10, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1,
        )
        return annotated

    def _draw_signal(self, frame: np.ndarray, direction: str) -> np.ndarray:
        annotated = frame.copy()
        h, w = annotated.shape[:2]
        signal_x, signal_y = w - 56, 30
        color = self.signal_manager.get_signal_color(direction)
        cv2.circle(annotated, (signal_x, signal_y), 18, color, -1)
        cv2.circle(annotated, (signal_x, signal_y), 18, (255, 255, 255), 2)
        cv2.putText(
            annotated,
            self.signal_manager._get_state(direction),
            (signal_x - 30, signal_y + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )
        return annotated

    def _create_grid_frame(self) -> np.ndarray:
        grid_width, grid_height = 1280, 960
        grid = np.zeros((grid_height, grid_width, 3), dtype=np.uint8)
        total_vehicles = sum(self.vehicle_counts.values())
        busiest = max(self.vehicle_counts.items(), key=lambda x: x[1])[0]

        cv2.rectangle(grid, (0, 0), (grid_width, 30), (0, 0, 0), -1)
        cv2.putText(
            grid,
            f"Total Vehicles: {total_vehicles} | Busiest: {busiest}",
            (20, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        positions = {
            "North": (0, 640, 30, 390),
            "South": (0, 640, 390, 750),
            "East": (640, 1280, 30, 390),
            "West": (640, 1280, 390, 750),
        }
        for direction, (x1, x2, y1, y2) in positions.items():
            frame = self.latest_frames.get(direction)
            if frame is None:
                continue
            frame = self._draw_direction_label(frame, direction)
            frame = self._draw_signal(frame, direction)
            grid[y1:y2, x1:x2] = frame

        return grid

    def _combine_report_data(self):
        combined = {
            "analysis_time": "",
            "direction": "4-WAY",
            "video_filename": "multi-camera",
            "frames_processed": self.frame_count,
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
            "alerts": self.alert_system.get_statistics(),
        }

        type_totals = {}
        all_counts = []
        all_congestion = []
        wrong_way = set()
        ped_alerts = []
        plates = {}
        density = []
        speed_avgs = []
        speed_maxes = []
        speed_mins = []

        for direction in self.directions:
            report = self.detectors[direction].get_report_data()
            all_congestion.extend(report.get("congestion_levels", []))
            all_counts.extend(self.detectors[direction].vehicle_counts_series)
            for k, v in report.get("vehicle_type_totals", {}).items():
                type_totals[k] = type_totals.get(k, 0) + int(v)
            counts = report.get("counting_line", {"in": 0, "out": 0, "total": 0})
            combined["counting_line"]["in"] += int(counts.get("in", 0))
            combined["counting_line"]["out"] += int(counts.get("out", 0))
            combined["counting_line"]["total"] += int(counts.get("total", 0))
            wrong_way.update(report.get("wrong_way_ids", []))
            ped_alerts.extend(report.get("pedestrian_alerts", []))
            plates.update(report.get("plates", {}))
            density.extend(report.get("density_data", []))
            speed = report.get("speed_stats", {})
            if speed:
                speed_avgs.append(float(speed.get("average", 0.0)))
                speed_maxes.append(float(speed.get("max", 0.0)))
                speed_mins.append(float(speed.get("min", 0.0)))

        combined["total_detections"] = int(sum(all_counts))
        combined["vehicle_type_totals"] = type_totals
        combined["avg_vehicles_per_frame"] = float(np.mean(all_counts)) if all_counts else 0.0
        combined["congestion_levels"] = all_congestion
        if all_counts:
            combined["peak_congestion_frame"] = int(np.argmax(all_counts))
        if all_congestion:
            freq = {}
            for item in all_congestion:
                freq[item] = freq.get(item, 0) + 1
            combined["average_congestion_level"] = max(freq.items(), key=lambda x: x[1])[0]
        combined["wrong_way_ids"] = sorted(wrong_way)
        combined["pedestrian_alerts"] = ped_alerts
        combined["plates"] = plates
        combined["density_data"] = density
        combined["speed_stats"] = {
            "average": float(np.mean(speed_avgs)) if speed_avgs else 0.0,
            "max": float(np.max(speed_maxes)) if speed_maxes else 0.0,
            "min": float(np.min(speed_mins)) if speed_mins else 0.0,
            "fastest_vehicle": {"id": "N/A", "speed": float(np.max(speed_maxes)) if speed_maxes else 0.0},
            "slowest_vehicle": {"id": "N/A", "speed": float(np.min(speed_mins)) if speed_mins else 0.0},
        }
        combined["speed_distribution"] = {"0-10": 0, "10-30": 0, "30-50": 0, "50+": 0}
        return combined

    def process(self, total_frames_to_process: Optional[int] = None) -> bool:
        print("Initializing intersection processor...")
        if not self._initialize_captures():
            print("Error: one or more video streams are unavailable.")
            return False

        output_dir = os.path.dirname(self.output_path) or "."
        os.makedirs(output_dir, exist_ok=True)

        fps = next((self.frame_info[d]["fps"] for d in self.directions if self.frame_info[d]["fps"] > 0), 25.0)
        out = cv2.VideoWriter(
            self.output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (1280, 960),
        )
        if not out.isOpened():
            print(f"Error: could not create output video: {self.output_path}")
            for cap in self.captures.values():
                cap.release()
            return False

        print("Starting 4-way intersection processing...")
        print(f"Output: {self.output_path}")

        try:
            while True:
                if total_frames_to_process is not None and self.frame_count >= total_frames_to_process:
                    break

                for direction in self.directions:
                    frame = self._read_frame(direction)
                    if frame is None:
                        continue
                    self._skip_extra_frames(direction)

                    frame = cv2.resize(frame, (640, 360))
                    detector = self.detectors[direction]
                    detections, _ = detector.detect_frame(frame, use_tracker=True, frame_idx=self.frame_count)
                    base_frame = detector._last_detection_frame if detector._last_detection_frame is not None else frame
                    annotated = detector.draw_detections(base_frame, detections, frame_idx=self.frame_count)

                    self.latest_frames[direction] = annotated
                    self.vehicle_counts[direction] = len(detections)

                    for alert in detector.get_pending_alerts():
                        self.alert_system.add_external_alert(
                            alert_type=alert.get("type", "UNKNOWN"),
                            frame_idx=alert.get("frame", self.frame_count),
                            direction=direction,
                            details=alert,
                        )

                signal_state = self.signal_manager.update(self.vehicle_counts)
                state_only = {d: signal_state[d] for d in self.directions}
                self.alert_system.tick(self.frame_count, self.vehicle_counts, state_only)

                grid_frame = self._create_grid_frame()
                grid_frame = self.alert_system.draw_alert(grid_frame, self.frame_count)
                out.write(grid_frame)

                self.frame_count += 1
                if self.frame_count - self.last_progress_frame >= 30:
                    green = self.signal_manager.get_green_direction()
                    active_alerts = self.alert_system.get_active_alert_count()
                    print(
                        f"Frame {self.frame_count} | "
                        f"N:{self.vehicle_counts['North']} S:{self.vehicle_counts['South']} "
                        f"E:{self.vehicle_counts['East']} W:{self.vehicle_counts['West']} | "
                        f"GREEN:{green} | Alerts:{active_alerts}"
                    )
                    self.last_progress_frame = self.frame_count
        finally:
            out.release()
            for cap in self.captures.values():
                cap.release()
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

        # Save per-direction heatmaps when enabled.
        if self.flags["heatmap_mode"]:
            for direction, detector in self.detectors.items():
                if detector.heatmap:
                    path = os.path.join(output_dir, f"heatmap_{direction.lower()}.jpg")
                    detector.heatmap.save_heatmap(path)
                    self.heatmap_images[direction] = path

        print(f"\nProcessing complete. Output saved to: {self.output_path}")
        print(f"Total frames processed: {self.frame_count}")
        return True

    def get_statistics(self) -> Dict:
        combined_report = self._combine_report_data()
        all_plates = {}
        all_ped = []
        density = {}
        line_counts = {}
        wrong_way = {}

        for direction, detector in self.detectors.items():
            if detector.plate_reader:
                all_plates[direction] = detector.plate_reader.get_all_plates()
            if detector.pedestrian_alert:
                all_ped.extend(detector.pedestrian_alert.get_pedestrian_log())
            if detector.density_tracker:
                density[direction] = detector.density_tracker.get_data()
            if detector.counting_line:
                line_counts[direction] = detector.counting_line.get_counts()
            wrong_way[direction] = sorted(detector.wrong_way.get_wrong_way_ids())

        return {
            "vehicle_counts": dict(self.vehicle_counts),
            "signal_state": {d: self.signal_manager._get_state(d) for d in self.directions},
            "green_direction": self.signal_manager.get_green_direction(),
            "alerts": self.alert_system.get_statistics(),
            "heatmap_images": dict(self.heatmap_images),
            "plates_log": all_plates,
            "pedestrian_alerts": all_ped,
            "density_data": density,
            "counting_line_counts": line_counts,
            "wrong_way_ids": wrong_way,
            "report_data": combined_report,
            "output_video": self.output_path,
        }


def main():
    parser = argparse.ArgumentParser(description="4-Way Intersection Traffic Management")
    parser.add_argument("--north", type=str, default="videos/traffic.mp4")
    parser.add_argument("--south", type=str, default="videos/traffic.mp4")
    parser.add_argument("--east", type=str, default="videos/traffic.mp4")
    parser.add_argument("--west", type=str, default="videos/traffic.mp4")
    parser.add_argument("--output", type=str, default="output/intersection_output.mp4")
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--skip", type=int, default=2)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--heatmap", action="store_true")
    parser.add_argument("--plates", action="store_true")
    parser.add_argument("--no-density", dest="density", action="store_false", default=True)
    parser.add_argument("--night-off", dest="night_mode", action="store_false", default=True)
    parser.add_argument("--no-counting-line", dest="counting_line", action="store_false", default=True)
    args = parser.parse_args()

    video_paths = {"North": args.north, "South": args.south, "East": args.east, "West": args.west}
    processor = IntersectionProcessor(
        video_paths=video_paths,
        output_path=args.output,
        skip_frames=args.skip,
        conf_threshold=args.conf,
        counting_line=args.counting_line,
        heatmap_mode=args.heatmap,
        night_mode=args.night_mode,
        plate_reading=args.plates,
        density_chart=args.density,
    )
    success = processor.process(total_frames_to_process=args.frames)
    if success:
        print("\nIntersection processing successful")
        print(processor.get_statistics())


if __name__ == "__main__":
    main()
