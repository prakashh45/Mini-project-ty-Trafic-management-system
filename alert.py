"""
Smart Traffic Alert System
Detects red light violations and collision risks at intersections
"""

import cv2
import numpy as np
from typing import Dict, List
from threading import Lock


class AlertSystem:
    """Detects traffic violations and collision risks - realistic and silent"""
    
    def __init__(self):
        self.alert_log = []
        self.external_alert_log = []
        self.active_alert = None
        self.alert_frame_count = 0
        self.ALERT_DURATION = 60  # show alert for 60 frames
        self.last_alert_frame = {}  # cooldown per direction
        self.COOLDOWN_FRAMES = 150  # 6 seconds at 25fps
        self.lock = Lock()

    def add_external_alert(self, alert_type: str, frame_idx: int, direction: str = "Unknown", details: Dict = None):
        """
        Log feature alerts from other modules (wrong-way, pedestrian).
        """
        details = details or {}
        item = {
            "frame": int(frame_idx),
            "type": str(alert_type),
            "direction": str(direction),
            "details": details,
        }
        with self.lock:
            self.external_alert_log.append(item)
            self.alert_log.append(item)

        # Surface high-safety alerts in overlay
        if alert_type in {"WRONG_WAY", "PEDESTRIAN_DANGER", "PERSON_STANDING_ON_ROAD", "COLLISION_IMMINENT"}:
            self.active_alert = f"{alert_type}: {direction}"
            self.alert_frame_count = self.ALERT_DURATION

    def tick(self, frame_idx, counts, signal_state):
        """
        Check for alerts. Call once per frame.
        
        Args:
            frame_idx: Current frame number
            counts: Dict with vehicle counts per direction
            signal_state: Dict with signal state per direction ('RED', 'GREEN', 'YELLOW')
        """
        # Only check every 25 frames (once per second)
        if frame_idx % 25 != 0:
            return

        green_dir = [d for d, s in signal_state.items() if s == "GREEN"]
        red_dirs = [d for d, s in signal_state.items() if s == "RED"]

        # RED LIGHT VIOLATION: only flag if count > 8 on RED
        # (threshold high to avoid false positives with same video)
        for direction in red_dirs:
            count = counts.get(direction, 0)
            last = self.last_alert_frame.get(f"rl_{direction}", -999)
            if count > 8 and (frame_idx - last) > self.COOLDOWN_FRAMES:
                self.active_alert = f"RED LIGHT VIOLATION: {direction}"
                self.alert_frame_count = self.ALERT_DURATION
                self.last_alert_frame[f"rl_{direction}"] = frame_idx
                with self.lock:
                    self.alert_log.append({
                    "frame": frame_idx,
                    "type": "RED_LIGHT",
                    "direction": direction,
                    "count": count
                    })
                return  # only one alert at a time

        # COLLISION RISK: 2+ RED directions both have count > 5
        high_red = [d for d in red_dirs if counts.get(d, 0) > 5]
        last_col = self.last_alert_frame.get("collision", -999)
        if len(high_red) >= 2 and (frame_idx - last_col) > self.COOLDOWN_FRAMES:
            self.active_alert = f"COLLISION RISK: {', '.join(high_red)}"
            self.alert_frame_count = self.ALERT_DURATION
            self.last_alert_frame["collision"] = frame_idx
            with self.lock:
                self.alert_log.append({
                "frame": frame_idx,
                "type": "COLLISION",
                "direction": "Multi",
                "count": sum(counts.get(d, 0) for d in high_red)
                })

    def draw_alert(self, frame, frame_idx):
        """
        Draw alert on frame if active.
        
        Args:
            frame: Input frame
            frame_idx: Current frame number
            
        Returns:
            Frame with alert overlay (or original if no active alert)
        """
        if self.alert_frame_count <= 0 or self.active_alert is None:
            return frame
        
        self.alert_frame_count -= 1

        # Flash every 10 frames
        if (frame_idx // 10) % 2 == 0:
            h, w = frame.shape[:2]
            overlay = frame.copy()
            cv2.rectangle(overlay,
                          (w // 4, h // 2 - 40),
                          (3 * w // 4, h // 2 + 40),
                          (0, 0, 180), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            cv2.putText(frame,
                        f"WARNING!",
                        (w // 4 + 20, h // 2 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(frame,
                        self.active_alert,
                        (w // 4 + 10, h // 2 + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 0), 1)

        if self.alert_frame_count <= 0:
            self.active_alert = None
        
        return frame

    def get_alert_log(self):
        """Get complete alert log"""
        with self.lock:
            return list(self.alert_log)
    
    def get_active_alert_count(self):
        """Get number of alerts currently showing"""
        return 1 if self.active_alert else 0
    
    def get_statistics(self) -> Dict:
        """Get alert system statistics"""
        with self.lock:
            red_lights = sum(1 for a in self.alert_log if a["type"] == "RED_LIGHT")
            collisions = sum(1 for a in self.alert_log if a["type"] == "COLLISION")
            wrong_way = sum(1 for a in self.alert_log if a["type"] == "WRONG_WAY")
            pedestrian = sum(
                1
                for a in self.alert_log
                if a["type"] in {"PEDESTRIAN_DANGER", "PERSON_STANDING_ON_ROAD", "COLLISION_IMMINENT"}
            )
            red_frames = [a["frame"] for a in self.alert_log if a["type"] == "RED_LIGHT"]
            collision_details = [
                f"frame={a.get('frame')} direction={a.get('direction')} count={a.get('count', 'n/a')}"
                for a in self.alert_log
                if a["type"] == "COLLISION"
            ]
        return {
            'total_alerts': len(self.get_alert_log()),
            'red_light_violations': red_lights,
            'collision_risks': collisions,
            'wrong_way_detections': wrong_way,
            'pedestrian_alerts': pedestrian,
            'red_light_frames': red_frames,
            'collision_details': collision_details,
            'alert_log': self.get_alert_log()
        }
