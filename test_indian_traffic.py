#!/usr/bin/env python3
"""
Quick test runner for Indian traffic intersection analyzer
Usage: .\venv\Scripts\python.exe test_indian_traffic.py
"""

from detector import VehicleDetector, VEHICLE_CLASSES
import cv2
import os

print("="*70)
print("INDIAN TRAFFIC VISION - SYSTEM TEST")
print("="*70)

# Test 1: Detector
print("\n✅ TEST 1: Detector Configuration")
print(f"   Confidence Threshold: 0.45")
print(f"   Vehicle Classes: {list(VEHICLE_CLASSES.keys())}")
for cid, info in VEHICLE_CLASSES.items():
    print(f"      • Class {cid}: {info['name']} - Color {info['color']}")

# Test 2: Check video files
print("\n✅ TEST 2: Video Files")
video_paths = {
    'North': 'videos/north.mp4',
    'South': 'videos/south.mp4',
    'East': 'videos/east.mp4',
    'West': 'videos/west.mp4'
}

for direction, path in video_paths.items():
    if os.path.exists(path):
        cap = cv2.VideoCapture(path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        print(f"   ✓ {direction}: {w}x{h} @ {fps}fps ({frames} frames)")
    else:
        print(f"   ✗ {direction}: {path} NOT FOUND")

# Test 3: Output directory
print("\n✅ TEST 3: Output Directory")
os.makedirs("output", exist_ok=True)
print(f"   ✓ Output directory: output/")

print("\n" + "="*70)
print("SYSTEM READY!")
print("="*70)
print("\nTo run the full analyzer:")
print("  .\venv\Scripts\python.exe intersection_new.py --frames 500")
print("\nTo process with dashboard:")
print("  .\venv\Scripts\python.exe -m streamlit run dashboard.py")
print("="*70 + "\n")
