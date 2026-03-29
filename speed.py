"""
Vehicle Speed Estimation Module
Uses vehicle tracking and pixel displacement to estimate speed
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple
from collections import defaultdict


class SpeedEstimator:
    """Estimate vehicle speed using displacement tracking"""
    
    def __init__(self, pixels_per_meter: float = 8.0, frame_rate: float = 30.0):
        """
        Initialize speed estimator
        
        Args:
            pixels_per_meter: Calibration factor (pixels per real-world meter)
                            Adjust based on camera height/angle
            frame_rate: Video frame rate in FPS
        """
        self.pixels_per_meter = pixels_per_meter
        self.frame_rate = frame_rate
        self.track_positions = defaultdict(list)  # Store positions over time
    
    def estimate_speed(self, detections: List[Dict]) -> List[Dict]:
        """
        Estimate speed for each vehicle based on displacement
        
        Args:
            detections: List of detection dictionaries with track_id and center
            
        Returns:
            Updated detections with speed_kmh and speed_ms fields
        """
        for det in detections:
            track_id = det['track_id']
            center = det['center']
            
            # Add current position to history
            self.track_positions[track_id].append(center)
            
            # Keep only last 15 frames for speed calculation
            if len(self.track_positions[track_id]) > 15:
                self.track_positions[track_id].pop(0)
            
            # Calculate speed if we have enough history
            if len(self.track_positions[track_id]) >= 5:
                speed_ms, speed_kmh = self._calculate_displacement_speed(
                    track_id, 
                    len(self.track_positions[track_id])
                )
                det['speed_ms'] = speed_ms
                det['speed_kmh'] = speed_kmh
                det['speed_category'] = self._get_speed_category(speed_kmh)
            else:
                det['speed_ms'] = 0.0
                det['speed_kmh'] = 0.0
                det['speed_category'] = "Unknown"
        
        return detections
    
    def _calculate_displacement_speed(self, track_id: int, window_size: int) -> Tuple[float, float]:
        """
        Calculate speed from displacement using a sliding window
        
        Args:
            track_id: Vehicle track ID
            window_size: Number of frames to use for calculation
            
        Returns:
            Tuple of (speed_m/s, speed_km/h)
        """
        positions = self.track_positions[track_id]
        
        if len(positions) < 2:
            return 0.0, 0.0
        
        # Use last N positions for sliding window average
        n = min(window_size, len(positions))
        recent_positions = positions[-n:]
        
        # Calculate total displacement
        total_displacement = 0.0
        for i in range(len(recent_positions) - 1):
            p1 = recent_positions[i]
            p2 = recent_positions[i + 1]
            displacement = np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
            total_displacement += displacement
        
        # Convert to real-world speed
        # displacement in pixels -> divide by pixels_per_meter -> meters
        # time = (n-1 frames) / frame_rate -> seconds
        
        distance_meters = total_displacement / self.pixels_per_meter
        time_seconds = (n - 1) / self.frame_rate
        
        if time_seconds > 0:
            speed_ms = distance_meters / time_seconds
            speed_kmh = speed_ms * 3.6  # Convert m/s to km/h
        else:
            speed_ms = 0.0
            speed_kmh = 0.0
        
        # Smooth the speed to avoid jitter
        speed_kmh = min(speed_kmh, 120.0)  # Cap at 120 km/h (unrealistic speeds)
        
        return speed_ms, speed_kmh
    
    def _get_speed_category(self, speed_kmh: float) -> str:
        """Classify speed into categories"""
        if speed_kmh < 5:
            return "Stopped"
        elif speed_kmh < 15:
            return "Crawl"
        elif speed_kmh < 30:
            return "Slow"
        elif speed_kmh < 60:
            return "Normal"
        else:
            return "Fast"
    
    def calculate_average_speed(self, detections: List[Dict]) -> float:
        """Calculate average speed of all moving vehicles"""
        speeds = [det.get('speed_kmh', 0) for det in detections if det.get('speed_kmh', 0) > 2.0]
        
        return np.mean(speeds) if speeds else 0.0
    
    def get_max_speed(self, detections: List[Dict]) -> float:
        """Get maximum speed detected"""
        speeds = [det.get('speed_kmh', 0) for det in detections]
        return max(speeds) if speeds else 0.0
    
    def get_min_speed(self, detections: List[Dict]) -> float:
        """Get minimum speed detected"""
        speeds = [det.get('speed_kmh', 0) for det in detections if det.get('speed_kmh', 0) > 0]
        return min(speeds) if speeds else 0.0
    
    def draw_speeds(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        Draw speed information on frame
        
        Args:
            frame: Input frame
            detections: Detections with speed info
            
        Returns:
            Annotated frame
        """
        annotated = frame.copy()
        
        for det in detections:
            center_x, center_y = det['center']
            speed_kmh = det.get('speed_kmh', 0)
            speed_category = det.get('speed_category', 'Unknown')
            
            # Color by speed category
            speed_colors = {
                'Stopped': (0, 0, 255),      # Red
                'Crawl': (0, 165, 255),      # Orange
                'Slow': (0, 255, 255),       # Yellow
                'Normal': (0, 255, 0),       # Green
                'Fast': (255, 0, 0)          # Light blue
            }
            color = speed_colors.get(speed_category, (255, 255, 255))
            
            # Draw speed text
            speed_text = f"{speed_kmh:.1f} km/h"
            cv2.putText(annotated, speed_text,
                       (int(center_x) - 30, int(center_y) - 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw a circle at vehicle center
            cv2.circle(annotated, (int(center_x), int(center_y)), 5, color, -1)
        
        return annotated
    
    def estimate_travel_time(self, speed_kmh: float, distance_km: float) -> float:
        """
        Estimate travel time for a distance at current speed
        
        Args:
            speed_kmh: Speed in km/h
            distance_km: Distance in  km
            
        Returns:
            Estimated time in minutes
        """
        if speed_kmh > 0:
            hours = distance_km / speed_kmh
            return hours * 60  # Convert to minutes
        return float('inf')
    
    def get_speed_statistics(self, detections: List[Dict]) -> Dict:
        """Get comprehensive speed statistics"""
        speeds = [det.get('speed_kmh', 0) for det in detections]
        
        if not speeds:
            return {
                'average': 0.0,
                'max': 0.0,
                'min': 0.0,
                'median': 0.0,
                'std_dev': 0.0
            }
        
        return {
            'average': float(np.mean(speeds)),
            'max': float(np.max(speeds)),
            'min': float(np.min(speeds)),
            'median': float(np.median(speeds)),
            'std_dev': float(np.std(speeds))
        }
