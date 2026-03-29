"""
Live traffic density chart drawn with OpenCV.
"""

from __future__ import annotations

from collections import deque
from typing import List

import cv2
import numpy as np


class DensityTracker:
    """Track and render vehicles/second over the last 60 seconds."""

    def __init__(self, fps: int = 25):
        self.fps = int(fps)
        self.values = deque(maxlen=60)

    def update(self, vehicle_count: int, frame_idx: int) -> None:
        if self.fps <= 0:
            return
        if frame_idx % self.fps == 0:
            self.values.append(int(vehicle_count))

    def get_chart_image(self):
        width, height = 400, 150
        chart = np.full((height, width, 3), (20, 20, 20), dtype=np.uint8)

        left, right, top, bottom = 36, 10, 22, 24
        plot_w = width - left - right
        plot_h = height - top - bottom
        if plot_w <= 2 or plot_h <= 2:
            return chart

        data = list(self.values)
        max_count = max(5, max(data) if data else 5)

        # Grid lines every 5 vehicles
        for y_val in range(0, max_count + 1, 5):
            y = top + int(plot_h * (1.0 - (y_val / max_count)))
            cv2.line(chart, (left, y), (width - right, y), (45, 45, 45), 1)

        if data:
            xs = np.linspace(left, width - right, num=len(data)).astype(np.int32)
            ys = np.array([top + int(plot_h * (1.0 - (v / max_count))) for v in data], dtype=np.int32)
            points = np.column_stack((xs, ys))

            # Area fill
            fill_poly = np.vstack(
                [points, np.array([[xs[-1], top + plot_h], [xs[0], top + plot_h]], dtype=np.int32)]
            )
            overlay = chart.copy()
            cv2.fillPoly(overlay, [fill_poly], (247, 142, 79))
            chart = cv2.addWeighted(chart, 0.7, overlay, 0.3, 0)

            # Line + latest point
            cv2.polylines(chart, [points], False, (247, 142, 79), 2, cv2.LINE_AA)
            cv2.circle(chart, (xs[-1], ys[-1]), 4, (255, 255, 255), -1)

        # Axes labels + title
        cv2.putText(chart, "60s", (left - 18, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (190, 190, 190), 1)
        cv2.putText(
            chart,
            "0s",
            (width - right - 16, height - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (190, 190, 190),
            1,
        )
        cv2.putText(chart, "Vehicles/sec", (left, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        return chart

    def overlay_on_frame(self, frame):
        chart = self.get_chart_image()
        ch, cw = chart.shape[:2]
        fh, fw = frame.shape[:2]
        x1 = max(0, fw - cw - 12)
        y1 = max(0, fh - ch - 12)
        x2 = x1 + cw
        y2 = y1 + ch
        if x2 > fw or y2 > fh:
            return frame

        roi = frame[y1:y2, x1:x2]
        blended = cv2.addWeighted(roi, 0.35, chart, 0.65, 0)
        frame[y1:y2, x1:x2] = blended
        return frame

    def get_data(self) -> List[int]:
        return list(self.values)

    def get_peak(self) -> int:
        return max(self.values) if self.values else 0

    def get_average(self) -> float:
        return float(np.mean(self.values)) if self.values else 0.0

