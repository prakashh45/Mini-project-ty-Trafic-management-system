"""
PDF report generation for Smart Traffic Vision.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas
from reportlab.platypus import Table, TableStyle
from reportlab.graphics.shapes import Drawing, Rect, String, Line
from reportlab.graphics import renderPDF


class ReportGenerator:
    """Generate a multi-page traffic analysis PDF report."""

    def __init__(self, report_data: dict):
        self.data = report_data or {}
        self.width, self.height = A4

    def _header(self, c: canvas.Canvas, title: str):
        c.setFont("Helvetica-Bold", 16)
        c.drawString(2 * cm, self.height - 2 * cm, title)
        c.setStrokeColor(colors.lightgrey)
        c.line(2 * cm, self.height - 2.2 * cm, self.width - 2 * cm, self.height - 2.2 * cm)

    def _safe(self, key: str, default=None):
        return self.data.get(key, default)

    def _cover_page(self, c: canvas.Canvas, doc=None):
        c.setFont("Helvetica-Bold", 28)
        c.drawCentredString(self.width / 2, self.height - 6 * cm, "Smart Traffic Vision System")
        c.setFont("Helvetica", 20)
        c.drawCentredString(self.width / 2, self.height - 7.3 * cm, "Analysis Report")

        c.setFont("Helvetica", 12)
        analysis_time = self._safe("analysis_time", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        direction = self._safe("direction", "N/A")
        filename = self._safe("video_filename", "N/A")
        c.drawString(4 * cm, self.height - 10 * cm, f"Date & Time: {analysis_time}")
        c.drawString(4 * cm, self.height - 11 * cm, f"Direction: {direction}")
        c.drawString(4 * cm, self.height - 12 * cm, f"Video File: {filename}")

    def _summary_page(self, c: canvas.Canvas, doc=None):
        self._header(c, "Executive Summary")

        y = self.height - 3.5 * cm
        c.setFont("Helvetica", 11)
        frames = self._safe("frames_processed", 0)
        total = self._safe("total_detections", 0)
        avg_cong = self._safe("average_congestion_level", "N/A")
        peak_frame = self._safe("peak_congestion_frame", 0)
        in_out = self._safe("counting_line", {"in": 0, "out": 0})
        c.drawString(2 * cm, y, f"Total frames processed: {frames}")
        c.drawString(2 * cm, y - 0.7 * cm, f"Total vehicles detected: {total}")
        c.drawString(2 * cm, y - 1.4 * cm, f"Average congestion level: {avg_cong}")
        c.drawString(2 * cm, y - 2.1 * cm, f"Peak congestion frame: {peak_frame}")
        c.drawString(2 * cm, y - 2.8 * cm, f"Vehicles IN vs OUT: {in_out.get('in', 0)} / {in_out.get('out', 0)}")

        types = self._safe("vehicle_type_totals", {})
        rows = [["Type", "Count", "Percentage"]]
        denom = max(1, sum(types.values()))
        for key in ["Car", "Truck", "Bus", "Motorbike", "Person", "Auto Rickshaw"]:
            count = int(types.get(key, 0))
            pct = 100.0 * count / denom
            rows.append([key, str(count), f"{pct:.1f}%"])
        table = Table(rows, colWidths=[6 * cm, 3 * cm, 4 * cm])
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ]
            )
        )
        table.wrapOn(c, self.width, self.height)
        table.drawOn(c, 2 * cm, self.height - 17.5 * cm)

    def _congestion_page(self, c: canvas.Canvas):
        self._header(c, "Congestion Analysis")

        congestion_levels = self._safe("congestion_levels", [])
        avg_vpf = self._safe("avg_vehicles_per_frame", 0.0)

        counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        for level in congestion_levels:
            if level in counts:
                counts[level] += 1

        c.setFont("Helvetica", 11)
        c.drawString(2 * cm, self.height - 3.5 * cm, f"Average vehicles per frame: {avg_vpf:.2f}")
        c.drawString(2 * cm, self.height - 4.2 * cm, "Congestion level over time distribution:")

        drawing = Drawing(15 * cm, 7 * cm)
        drawing.add(Rect(0, 0, 15 * cm, 7 * cm, strokeColor=colors.lightgrey, fillColor=None))

        labels = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
        palette = {
            "LOW": colors.HexColor("#22c55e"),
            "MEDIUM": colors.HexColor("#facc15"),
            "HIGH": colors.HexColor("#f97316"),
            "CRITICAL": colors.HexColor("#ef4444"),
        }
        max_count = max(1, max(counts.values()))
        bar_w = 2.5 * cm
        gap = 1.0 * cm
        x = 1.0 * cm
        baseline = 1.1 * cm
        usable_h = 5.0 * cm

        for label in labels:
            h = usable_h * (counts[label] / max_count)
            drawing.add(Rect(x, baseline, bar_w, h, fillColor=palette[label], strokeColor=palette[label]))
            drawing.add(String(x, 0.5 * cm, label, fontSize=8))
            drawing.add(String(x, baseline + h + 0.1 * cm, str(counts[label]), fontSize=8))
            x += bar_w + gap

        renderPDF.draw(drawing, c, 2 * cm, self.height - 12.5 * cm)

        total = sum(counts.values()) or 1
        y = self.height - 13.8 * cm
        for label in labels:
            pct = 100.0 * counts[label] / total
            c.drawString(2 * cm, y, f"{label}: {counts[label]} frames ({pct:.1f}%)")
            y -= 0.6 * cm

    def _alerts_page(self, c: canvas.Canvas, doc=None):
        self._header(c, "Alerts Summary")

        alerts = self._safe("alerts", {})
        red_count = int(alerts.get("red_light_violations", 0))
        coll_count = int(alerts.get("collision_risks", 0))
        total_alerts = int(alerts.get("total_alerts", red_count + coll_count))
        red_frames = alerts.get("red_light_frames", [])
        collision_details = alerts.get("collision_details", [])

        wrong_ids = sorted(self._safe("wrong_way_ids", []))
        pedestrian_alerts = self._safe("pedestrian_alerts", [])

        c.setFont("Helvetica", 11)
        y = self.height - 3.5 * cm
        c.drawString(2 * cm, y, f"Total alerts triggered: {total_alerts}")
        c.drawString(2 * cm, y - 0.7 * cm, f"Red light violations: {red_count} | Frames: {red_frames[:12]}")
        c.drawString(2 * cm, y - 1.4 * cm, f"Collision risks: {coll_count}")

        c.drawString(2 * cm, y - 2.1 * cm, "Collision details:")
        y2 = y - 2.8 * cm
        for item in collision_details[:8]:
            c.drawString(2.4 * cm, y2, f"- {item}")
            y2 -= 0.55 * cm

        c.drawString(2 * cm, y2 - 0.2 * cm, f"Wrong-way detections (vehicle IDs): {wrong_ids if wrong_ids else 'None'}")
        c.drawString(2 * cm, y2 - 0.9 * cm, f"Pedestrian alerts: {len(pedestrian_alerts)}")

    def _speed_page(self, c: canvas.Canvas):
        self._header(c, "Speed Analysis")

        speed = self._safe("speed_stats", {})
        avg_speed = float(speed.get("average", 0.0))
        max_speed = float(speed.get("max", 0.0))
        min_speed = float(speed.get("min", 0.0))
        fastest = speed.get("fastest_vehicle", {"id": "N/A", "speed": max_speed})
        slowest = speed.get("slowest_vehicle", {"id": "N/A", "speed": min_speed})

        c.setFont("Helvetica", 11)
        y = self.height - 3.5 * cm
        c.drawString(2 * cm, y, f"Average speed (all vehicles): {avg_speed:.2f} km/h")
        c.drawString(2 * cm, y - 0.7 * cm, f"Fastest vehicle: ID {fastest.get('id')} at {float(fastest.get('speed', 0)):.2f} km/h")
        c.drawString(2 * cm, y - 1.4 * cm, f"Slowest vehicle: ID {slowest.get('id')} at {float(slowest.get('speed', 0)):.2f} km/h")

        dist = self._safe("speed_distribution", {})
        rows = [["Bucket", "Count"]]
        for bucket in ["0-10", "10-30", "30-50", "50+"]:
            rows.append([bucket, str(int(dist.get(bucket, 0)))])
        table = Table(rows, colWidths=[5 * cm, 4 * cm])
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111827")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ]
            )
        )
        table.wrapOn(c, self.width, self.height)
        table.drawOn(c, 2 * cm, self.height - 11 * cm)

    def _recommendations_page(self, c: canvas.Canvas):
        self._header(c, "Recommendations")

        recs: List[str] = []
        congestion_levels = self._safe("congestion_levels", [])
        high_ratio = 0.0
        if congestion_levels:
            high_frames = sum(1 for lv in congestion_levels if lv in {"HIGH", "CRITICAL"})
            high_ratio = high_frames / len(congestion_levels)

        if high_ratio > 0.30:
            recs.append("Consider adding dedicated turn lanes due to sustained high congestion.")
        if self._safe("wrong_way_ids", []):
            recs.append("Install wrong-way driver warning signs and directional lane markers.")
        if len(self._safe("pedestrian_alerts", [])) > 5:
            recs.append("Install pedestrian crossing signals and speed calming near road crossing points.")

        if not recs:
            recs.append("Traffic flow appears stable. Continue monitoring and maintain current signal timing.")

        y = self.height - 3.7 * cm
        c.setFont("Helvetica", 11)
        for idx, rec in enumerate(recs, start=1):
            c.drawString(2 * cm, y, f"{idx}. {rec}")
            y -= 0.8 * cm

    def generate(self, output_path: str):
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        c = canvas.Canvas(output_path, pagesize=A4)

        self._cover_page(c, None)
        c.showPage()

        self._summary_page(c, None)
        c.showPage()

        self._congestion_page(c)
        c.showPage()

        self._alerts_page(c, None)
        c.showPage()

        self._speed_page(c)
        c.showPage()

        self._recommendations_page(c)
        c.save()
        return output_path

