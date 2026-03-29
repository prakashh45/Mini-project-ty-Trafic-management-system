"""
Night mode enhancer for dark frames.
"""

from __future__ import annotations

import cv2
import numpy as np


class NightModeEnhancer:
    """Enhance dark footage before detection."""

    def __init__(self, auto: bool = True, threshold: float = 80):
        self.auto = bool(auto)
        self.threshold = float(threshold)
        self.manual_enabled = False
        self.last_enhanced = False
        self._gamma_table = self._build_gamma_table(gamma=1.8)

    def _build_gamma_table(self, gamma: float):
        values = 255.0 * (np.arange(256, dtype=np.float32) / 255.0) ** (1.0 / gamma)
        return np.clip(values, 0, 255).astype(np.uint8)

    def is_dark(self, frame) -> bool:
        return float(frame.mean()) < self.threshold

    def set_manual(self, enabled: bool):
        self.auto = False
        self.manual_enabled = bool(enabled)

    def enhance(self, frame):
        """Apply enhancement pipeline only when dark/enabled."""
        should_enhance = self.manual_enabled if not self.auto else self.is_dark(frame)
        self.last_enhanced = should_enhance
        if not should_enhance:
            return frame

        # 1) CLAHE on LAB L channel
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

        # 2) Gamma correction
        enhanced = cv2.LUT(enhanced, self._gamma_table)

        # 3) Denoise
        enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 10, 10, 7, 21)

        # 4) Sharpen
        kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], dtype=np.float32)
        enhanced = cv2.filter2D(enhanced, -1, kernel)

        # Indicator
        h, w = enhanced.shape[:2]
        text = "NIGHT MODE"
        text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        x = max(10, w - text_size[0] - 12)
        y = 28
        cv2.putText(
            enhanced,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        return enhanced

