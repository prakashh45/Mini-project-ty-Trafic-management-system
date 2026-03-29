"""
Traffic heatmap accumulation and visualization.
"""

from __future__ import annotations

import os
from typing import List, Dict

import cv2
import numpy as np


class TrafficHeatmap:
    """Accumulate vehicle presence and generate a heatmap overlay."""

    def __init__(self, height: int, width: int):
        self.height = int(height)
        self.width = int(width)
        self.radius = 30
        self.heatmap = np.zeros((self.height, self.width), dtype=np.float32)

        size = self.radius * 2 + 1
        g1 = cv2.getGaussianKernel(size, size / 6)
        self.kernel = (g1 @ g1.T).astype(np.float32)

    def update(self, detections: List[Dict]) -> None:
        """Add gaussian blobs for each detected vehicle center."""
        for det in detections:
            if "center" in det:
                cx, cy = det["center"]
            else:
                cx = int((det["x1"] + det["x2"]) / 2)
                cy = int((det["y1"] + det["y2"]) / 2)

            cx = int(cx)
            cy = int(cy)

            x1 = max(0, cx - self.radius)
            y1 = max(0, cy - self.radius)
            x2 = min(self.width, cx + self.radius + 1)
            y2 = min(self.height, cy + self.radius + 1)

            if x1 >= x2 or y1 >= y2:
                continue

            kx1 = x1 - (cx - self.radius)
            ky1 = y1 - (cy - self.radius)
            kx2 = kx1 + (x2 - x1)
            ky2 = ky1 + (y2 - y1)

            self.heatmap[y1:y2, x1:x2] += self.kernel[ky1:ky2, kx1:kx2]

    def _colored_heatmap(self):
        if float(self.heatmap.max()) <= 0.0:
            return None
        normalized = cv2.normalize(self.heatmap, None, 0, 255, cv2.NORM_MINMAX)
        normalized = normalized.astype(np.uint8)
        return cv2.applyColorMap(normalized, cv2.COLORMAP_JET)

    def get_overlay(self, frame):
        """Blend heatmap onto frame."""
        colored = self._colored_heatmap()
        if colored is None:
            return frame
        return cv2.addWeighted(frame, 0.6, colored, 0.4, 0)

    def save_heatmap(self, path: str) -> str:
        """Save standalone colored heatmap image."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        colored = self._colored_heatmap()
        if colored is None:
            colored = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        cv2.imwrite(path, colored)
        return path

    def reset(self) -> None:
        self.heatmap.fill(0.0)

