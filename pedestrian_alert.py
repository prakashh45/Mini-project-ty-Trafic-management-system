"""
Pedestrian danger detection utilities.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, List

import cv2
import numpy as np


class PedestrianAlert:
    """Detect pedestrians in road danger zones and escalation conditions."""

    def __init__(self, frame_width: int, frame_height: int):
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.danger_x1 = int(self.frame_width * 0.2)
        self.danger_x2 = int(self.frame_width * 0.8)

        self.person_state: Dict[int, Dict] = {}
        self.vehicle_tracks = defaultdict(lambda: deque(maxlen=5))
        self.pedestrian_log: List[Dict] = []
        self.last_alert_frame: Dict[str, int] = {}
        self.current_alerts: List[Dict] = []

    def is_in_danger_zone(self, cx: int) -> bool:
        return self.danger_x1 <= int(cx) <= self.danger_x2

    def _can_emit(self, key: str, frame_idx: int, cooldown: int = 20) -> bool:
        last = self.last_alert_frame.get(key, -10_000)
        if frame_idx - last >= cooldown:
            self.last_alert_frame[key] = frame_idx
            return True
        return False

    def check(self, detections: List[Dict], frame_idx: int) -> List[Dict]:
        """Return pedestrian alerts for the frame."""
        alerts: List[Dict] = []

        people = []
        vehicles = []
        for det in detections:
            class_id = det.get("class_id")
            vehicle_type = str(det.get("type", "")).lower()
            if class_id == 0 or vehicle_type == "person":
                people.append(det)
            else:
                vehicles.append(det)
                tid = det.get("track_id")
                if tid is not None and "center" in det:
                    self.vehicle_tracks[tid].append(det["center"])

        for person in people:
            pid = person.get("track_id", -1)
            cx, cy = person.get("center", ((person["x1"] + person["x2"]) // 2, (person["y1"] + person["y2"]) // 2))

            state = self.person_state.get(pid, {"last_center": (cx, cy), "stationary_frames": 0})
            px, py = state["last_center"]
            movement = float(np.hypot(cx - px, cy - py))
            stationary_frames = state["stationary_frames"] + 1 if movement < 2.0 else 0
            self.person_state[pid] = {"last_center": (cx, cy), "stationary_frames": stationary_frames}

            if self.is_in_danger_zone(cx) and self._can_emit(f"ped_danger_{pid}", frame_idx, cooldown=10):
                alerts.append(
                    {
                        "type": "PEDESTRIAN_DANGER",
                        "frame": frame_idx,
                        "vehicle_id": pid,
                        "position": (int(cx), int(cy)),
                        "bbox": (person["x1"], person["y1"], person["x2"], person["y2"]),
                        "message": "PEDESTRIAN DANGER",
                    }
                )

            if stationary_frames >= 30 and self.is_in_danger_zone(cx) and self._can_emit(f"ped_static_{pid}", frame_idx, cooldown=25):
                alerts.append(
                    {
                        "type": "PERSON_STANDING_ON_ROAD",
                        "frame": frame_idx,
                        "vehicle_id": pid,
                        "position": (int(cx), int(cy)),
                        "bbox": (person["x1"], person["y1"], person["x2"], person["y2"]),
                        "message": "PERSON STANDING ON ROAD",
                    }
                )

                # Collision imminent check with moving vehicles
                for veh in vehicles:
                    vid = veh.get("track_id")
                    track = self.vehicle_tracks.get(vid)
                    if not track or len(track) < 3:
                        continue
                    vx0, vy0 = track[0]
                    vx1, vy1 = track[-1]
                    vel = np.array([vx1 - vx0, vy1 - vy0], dtype=np.float32)
                    v_center = np.array(veh.get("center", ((veh["x1"] + veh["x2"]) / 2, (veh["y1"] + veh["y2"]) / 2)), dtype=np.float32)
                    p_center = np.array([cx, cy], dtype=np.float32)
                    to_person = p_center - v_center
                    distance = float(np.linalg.norm(to_person))
                    approaching = float(np.dot(vel, to_person)) > 0.0
                    if distance < 120 and approaching and float(np.linalg.norm(vel)) > 3.0:
                        if self._can_emit(f"ped_collision_{pid}_{vid}", frame_idx, cooldown=20):
                            alerts.append(
                                {
                                    "type": "COLLISION_IMMINENT",
                                    "frame": frame_idx,
                                    "vehicle_id": pid,
                                    "other_vehicle_id": vid,
                                    "position": (int(cx), int(cy)),
                                    "bbox": (person["x1"], person["y1"], person["x2"], person["y2"]),
                                    "message": "COLLISION IMMINENT",
                                }
                            )

        if alerts:
            self.pedestrian_log.extend(alerts)
        self.current_alerts = alerts
        return alerts

    def draw_warnings(self, frame, detections: List[Dict], frame_idx: int):
        """Draw magenta pedestrian danger indicators."""
        flash_on = (frame_idx // 5) % 2 == 0
        if not self.current_alerts:
            return frame

        for alert in self.current_alerts:
            x1, y1, x2, y2 = [int(v) for v in alert["bbox"]]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)
            if x2 <= x1 or y2 <= y1:
                continue

            # Red semi-transparent overlay on person region
            roi = frame[y1:y2, x1:x2].copy()
            overlay = roi.copy()
            cv2.rectangle(overlay, (0, 0), (overlay.shape[1], overlay.shape[0]), (0, 0, 255), -1)
            blended = cv2.addWeighted(roi, 0.6, overlay, 0.4, 0)
            frame[y1:y2, x1:x2] = blended

            # Magenta border
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)

            if flash_on:
                cv2.putText(
                    frame,
                    alert["message"],
                    (x1, max(18, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (255, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
        return frame

    def get_pedestrian_log(self) -> List[Dict]:
        return list(self.pedestrian_log)

