"""
Wrong-way movement detection utilities.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, Iterable, Set

import cv2


class WrongWayDetector:
    """Detect tracked vehicles moving against expected flow."""

    EXPECTED_FLOW = {
        "North": ("y", 1),   # should move down
        "South": ("y", -1),  # should move up
        "East": ("x", -1),   # should move left
        "West": ("x", 1),    # should move right
    }

    def __init__(self, direction: str = "North"):
        self.direction = direction if direction in self.EXPECTED_FLOW else "North"
        self.expected_axis, self.expected_sign = self.EXPECTED_FLOW[self.direction]
        self.tracks: Dict[int, deque] = defaultdict(lambda: deque(maxlen=10))
        self.wrong_way_ids: Set[int] = set()
        self.events = []

    def update(self, vehicle_id: int, cx: int, cy: int) -> bool:
        """Update vehicle history and return whether vehicle is wrong-way."""
        if vehicle_id is None:
            return False

        history = self.tracks[vehicle_id]
        history.append((int(cx), int(cy)))

        # Require enough history to avoid false positives
        if len(history) < 5:
            return False

        x0, y0 = history[0]
        x1, y1 = history[-1]
        dx = x1 - x0
        dy = y1 - y0

        is_wrong = False
        threshold = 30

        if self.expected_axis == "y":
            if self.expected_sign > 0 and dy < -threshold:
                is_wrong = True
            if self.expected_sign < 0 and dy > threshold:
                is_wrong = True
        else:
            if self.expected_sign > 0 and dx < -threshold:
                is_wrong = True
            if self.expected_sign < 0 and dx > threshold:
                is_wrong = True

        if is_wrong and vehicle_id not in self.wrong_way_ids:
            self.wrong_way_ids.add(vehicle_id)
            self.events.append({"vehicle_id": vehicle_id, "dx": dx, "dy": dy})

        return is_wrong

    def draw_warnings(self, frame, boxes: Iterable[dict], ids: Set[int], frame_idx: int = 0):
        """Draw warnings for wrong-way vehicles."""
        flash_on = (frame_idx // 5) % 2 == 0
        if not flash_on:
            return frame

        for det in boxes:
            track_id = det.get("track_id")
            if track_id not in ids:
                continue

            x1, y1, x2, y2 = int(det["x1"]), int(det["y1"]), int(det["x2"]), int(det["y2"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 4)
            cv2.putText(
                frame,
                "WRONG WAY",
                (x1, max(18, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        return frame

    def get_wrong_way_ids(self) -> Set[int]:
        return set(self.wrong_way_ids)

    def is_vehicle_wrong_way(self, vehicle_id: int) -> bool:
        return vehicle_id in self.wrong_way_ids

