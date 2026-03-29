"""
Number plate OCR helper using EasyOCR.
"""

from __future__ import annotations

import re
import os
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

try:
    import easyocr
except Exception:  # pragma: no cover - handled gracefully at runtime
    easyocr = None


INDIAN_PLATE_PATTERN = re.compile(r"[A-Z]{2}[\s-]?[0-9]{2}[\s-]?[A-Z]{1,2}[\s-]?[0-9]{4}")


class PlateReader:
    """Read and cache vehicle number plates."""

    def __init__(self):
        self.enabled = easyocr is not None
        if self.enabled:
            try:
                model_dir = os.path.join(os.getcwd(), "models", "easyocr")
                user_net_dir = os.path.join(model_dir, "user_network")
                os.makedirs(model_dir, exist_ok=True)
                os.makedirs(user_net_dir, exist_ok=True)
                self.reader = easyocr.Reader(
                    ["en"],
                    gpu=False,
                    model_storage_directory=model_dir,
                    user_network_directory=user_net_dir,
                )
            except Exception as exc:
                print(f"Warning: EasyOCR initialization failed, OCR disabled ({exc})")
                self.enabled = False
                self.reader = None
        else:
            self.reader = None
        self.detected_plates: Dict[int, Dict] = {}
        self.last_ocr_frame: Dict[int, int] = {}

    @staticmethod
    def _sanitize_text(text: str) -> str:
        text = re.sub(r"[^A-Za-z0-9\s-]", "", text.upper()).strip()
        text = re.sub(r"\s+", " ", text)
        return text

    @staticmethod
    def _normalize_plate(text: str) -> str:
        return re.sub(r"[\s-]+", "", text.upper())

    def _best_result(self, ocr_results) -> Tuple[Optional[str], float]:
        best_text = None
        best_conf = 0.0

        for _, text, conf in ocr_results:
            if conf < 0.4:
                continue
            sanitized = self._sanitize_text(text)
            compact = self._normalize_plate(sanitized)
            if not (4 <= len(compact) <= 12):
                continue
            if not INDIAN_PLATE_PATTERN.fullmatch(sanitized.replace("-", " ")):
                continue
            if conf > best_conf:
                best_text = sanitized
                best_conf = float(conf)

        return best_text, best_conf

    def read_plate(self, frame, box: Dict, vehicle_id: int, frame_idx: int) -> str:
        """Run OCR on bottom-half of vehicle crop (throttled every 10 frames)."""
        if not self.enabled:
            return ""

        last_frame = self.last_ocr_frame.get(vehicle_id, -10_000)
        cached = self.detected_plates.get(vehicle_id, {}).get("plate", "")
        if frame_idx - last_frame < 10:
            return cached

        x1, y1 = int(box["x1"]), int(box["y1"])
        x2, y2 = int(box["x2"]), int(box["y2"])
        w = x2 - x1
        h = y2 - y1
        if w < 60 or h < 40:
            return cached

        h_img, w_img = frame.shape[:2]
        x1 = max(0, min(x1, w_img - 1))
        x2 = max(0, min(x2, w_img))
        y1 = max(0, min(y1, h_img - 1))
        y2 = max(0, min(y2, h_img))
        if x2 <= x1 or y2 <= y1:
            return cached

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return cached

        plate_roi = crop[crop.shape[0] // 2 :, :]
        if plate_roi.size == 0:
            return cached

        gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th = cv2.resize(th, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

        self.last_ocr_frame[vehicle_id] = frame_idx
        ocr_results = self.reader.readtext(th, detail=1, paragraph=False)
        text, conf = self._best_result(ocr_results)
        if text:
            self.detected_plates[vehicle_id] = {
                "plate": text,
                "confidence": conf,
                "frame": frame_idx,
            }
            return text

        return cached

    def draw_plate(self, frame, box: Dict, plate_text: str):
        """Draw detected plate text below vehicle box."""
        if not plate_text:
            return frame

        x1, y1 = int(box["x1"]), int(box["y1"])
        x2, y2 = int(box["x2"]), int(box["y2"])
        text = plate_text
        tw, th = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]

        bg_x1 = x1
        bg_y1 = y2 + 4
        bg_x2 = x1 + tw + 10
        bg_y2 = y2 + th + 12

        h, w = frame.shape[:2]
        bg_x1 = max(0, min(bg_x1, w - 1))
        bg_x2 = max(0, min(bg_x2, w))
        bg_y1 = max(0, min(bg_y1, h - 1))
        bg_y2 = max(0, min(bg_y2, h))
        if bg_x2 <= bg_x1 or bg_y2 <= bg_y1:
            return frame

        cv2.rectangle(frame, (bg_x1, bg_y1), (bg_x2, bg_y2), (128, 0, 0), -1)
        cv2.putText(
            frame,
            text,
            (bg_x1 + 5, bg_y2 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return frame

    def get_all_plates(self) -> Dict[int, Dict]:
        return dict(self.detected_plates)

    def get_unique_plates(self):
        values = [v.get("plate", "") for v in self.detected_plates.values() if v.get("plate")]
        return sorted(set(values))
