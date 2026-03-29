"""
Virtual counting line utilities.
Counts tracked vehicles crossing a horizontal line.
"""

from __future__ import annotations

from typing import Dict

import cv2


class CountingLine:
    """Count IN/OUT crossings across a horizontal virtual line."""

    def __init__(self, frame_height: int, frame_width: int):
        self.frame_height = int(frame_height)
        self.frame_width = int(frame_width)
        self.line_y = int(self.frame_height * 0.6)

        self.in_count = 0
        self.out_count = 0
        self.prev_y_by_id: Dict[int, float] = {}
        self.counted_pairs = set()  # (vehicle_id, "in"|"out")

    def update(self, vehicle_id: int, cx: int, cy: int) -> None:
        """Update crossing logic for a tracked vehicle center."""
        if vehicle_id is None:
            return

        prev_y = self.prev_y_by_id.get(vehicle_id)
        if prev_y is not None:
            # Crossing from top to bottom -> IN
            if prev_y < self.line_y <= cy:
                key = (vehicle_id, "in")
                if key not in self.counted_pairs:
                    self.in_count += 1
                    self.counted_pairs.add(key)

            # Crossing from bottom to top -> OUT
            if prev_y > self.line_y >= cy:
                key = (vehicle_id, "out")
                if key not in self.counted_pairs:
                    self.out_count += 1
                    self.counted_pairs.add(key)

        self.prev_y_by_id[vehicle_id] = cy

    def draw(self, frame):
        """Draw line and count overlay on frame."""
        cv2.line(frame, (0, self.line_y), (self.frame_width, self.line_y), (255, 255, 0), 2)

        # Yellow indicator arrow near line label
        cv2.arrowedLine(
            frame,
            (20, self.line_y - 8),
            (60, self.line_y - 8),
            (255, 255, 0),
            2,
            tipLength=0.3,
        )
        cv2.putText(
            frame,
            "━ LINE",
            (70, self.line_y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )

        # Top-left below typical status bars
        cv2.putText(
            frame,
            f"↑ IN:  {self.in_count}",
            (16, 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"↓ OUT: {self.out_count}",
            (16, 118),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        return frame

    def get_counts(self) -> Dict[str, int]:
        return {"in": self.in_count, "out": self.out_count, "total": self.in_count + self.out_count}

    def reset(self) -> None:
        self.in_count = 0
        self.out_count = 0
        self.prev_y_by_id.clear()
        self.counted_pairs.clear()

