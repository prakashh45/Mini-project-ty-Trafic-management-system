"""
Accident Detection Module
Detects potential collisions and traffic incidents
"""

import numpy as np
from collections import defaultdict
from datetime import datetime, timedelta

class AccidentDetector:
    """Detects potential accidents based on vehicle clustering and motion patterns"""
    
    def __init__(self, collision_distance=50, cluster_threshold=5):
        """
        Args:
            collision_distance: Pixels to consider for collision zone
            cluster_threshold: Number of vehicles to trigger cluster alert
        """
        self.collision_distance = collision_distance
        self.cluster_threshold = cluster_threshold
        self.alerts = []
        self.last_alert_time = {}
        self.alert_cooldown = 300  # 300 frames (~12 seconds at 25fps)
        self.vehicle_trails = defaultdict(list)
    
    def detect(self, detections, frame_idx, direction):
        """
        Detect potential accidents in frame
        
        Args:
            detections: List of vehicle detection dicts
            frame_idx: Current frame index
            direction: Camera direction
            
        Returns:
            dict with incident information or None
        """
        incidents = []
        
        # Check 1: Vehicle clustering (potential collision zone)
        if len(detections) > 0:
            cluster_incident = self._detect_clustering(detections, frame_idx, direction)
            if cluster_incident:
                incidents.append(cluster_incident)
        
        # Check 2: Sudden motion changes
        if len(detections) >= 2:
            motion_incident = self._detect_sudden_motion(detections, frame_idx, direction)
            if motion_incident:
                incidents.append(motion_incident)
        
        # Check 3: Grid-based congestion
        congestion_incident = self._detect_congestion(detections, frame_idx, direction)
        if congestion_incident:
            incidents.append(congestion_incident)
        
        # Return highest severity incident
        if incidents:
            return max(incidents, key=lambda x: x['severity_score'])
        
        return None
    
    def _detect_clustering(self, detections, frame_idx, direction):
        """Detect when multiple vehicles are too close together"""
        
        if len(detections) < self.cluster_threshold:
            return None
        
        # Find closest vehicle pairs
        centers = np.array([[d['x1'] + (d['x2'] - d['x1'])/2, 
                           d['y1'] + (d['y2'] - d['y1'])/2] 
                          for d in detections])
        
        # Calculate pairwise distances
        distances = []
        for i in range(len(centers)):
            for j in range(i + 1, len(centers)):
                dist = np.linalg.norm(centers[i] - centers[j])
                distances.append(dist)
        
        if distances:
            min_distance = min(distances)
            
            # Alert if vehicles too close
            if min_distance < self.collision_distance:
                alert_key = f"{direction}_{frame_idx // self.alert_cooldown}"
                
                if alert_key not in self.last_alert_time or \
                   frame_idx - self.last_alert_time[alert_key] > self.alert_cooldown:
                    
                    self.last_alert_time[alert_key] = frame_idx
                    
                    severity = 1.0 - (min_distance / self.collision_distance)
                    
                    return {
                        'type': 'CLUSTERING',
                        'description': f"⚠️ {len(detections)} vehicles in close proximity",
                        'direction': direction,
                        'frame': frame_idx,
                        'severity': 'HIGH' if severity > 0.7 else 'MEDIUM',
                        'severity_score': severity,
                        'vehicle_count': len(detections),
                        'min_distance': min_distance,
                        'confidence': 0.85 + (severity * 0.15)
                    }
        
        return None
    
    def _detect_sudden_motion(self, detections, frame_idx, direction):
        """Detect sudden changes in vehicle movement patterns"""
        
        # Track vehicle centroids
        current_centers = {
            i: {'x': d['x1'] + (d['x2'] - d['x1'])/2,
                'y': d['y1'] + (d['y2'] - d['y1'])/2}
            for i, d in enumerate(detections)
        }
        
        # Calculate velocity changes (simplified)
        stopped_vehicles = 0
        for vid, center in current_centers.items():
            self.vehicle_trails[vid].append(center)
            
            # Keep only last 10 frames
            if len(self.vehicle_trails[vid]) > 10:
                self.vehicle_trails[vid] = self.vehicle_trails[vid][-10:]
            
            # Detect stopped vehicles (low movement)
            if len(self.vehicle_trails[vid]) >= 5:
                recent = self.vehicle_trails[vid][-5:]
                movements = [
                    np.linalg.norm(np.array([recent[i+1]['x'], recent[i+1]['y']]) - 
                                 np.array([recent[i]['x'], recent[i]['y']]))
                    for i in range(len(recent) - 1)
                ]
                
                if np.mean(movements) < 2:  # Almost no movement
                    stopped_vehicles += 1
        
        if stopped_vehicles >= 3:  # 3+ vehicles stopped
            return {
                'type': 'SUDDEN_STOP',
                'description': f"⚠️ {stopped_vehicles} vehicles suddenly stopped",
                'direction': direction,
                'frame': frame_idx,
                'severity': 'MEDIUM',
                'severity_score': 0.65,
                'stopped_count': stopped_vehicles,
                'confidence': 0.78
            }
        
        return None
    
    def _detect_congestion(self, detections, frame_idx, direction):
        """Detect traffic congestion using grid-based analysis"""
        
        if len(detections) < 8:
            return None
        
        # Divide frame into grid
        grid_size = 3
        frame_width = 640
        frame_height = 360
        
        cell_width = frame_width // grid_size
        cell_height = frame_height // grid_size
        
        grid = [[0] * grid_size for _ in range(grid_size)]
        
        # Count vehicles in each grid cell
        for det in detections:
            cx = int((det['x1'] + det['x2']) / 2 / cell_width)
            cy = int((det['y1'] + det['y2']) / 2 / cell_height)
            
            cx = min(cx, grid_size - 1)
            cy = min(cy, grid_size - 1)
            
            grid[cy][cx] += 1
        
        # Check for severely congested cells
        max_density = max(max(row) for row in grid)
        
        if max_density >= 5:  # 5+ vehicles in single cell
            alert_key = f"{direction}_congestion_{frame_idx // self.alert_cooldown}"
            
            if alert_key not in self.last_alert_time or \
               frame_idx - self.last_alert_time[alert_key] > self.alert_cooldown:
                
                self.last_alert_time[alert_key] = frame_idx
                
                severity = min(1.0, (max_density - 4) / 3)  # Normalized 0-1
                
                return {
                    'type': 'CONGESTION',
                    'description': f"🚨 High traffic congestion detected",
                    'direction': direction,
                    'frame': frame_idx,
                    'severity': 'HIGH' if max_density >= 8 else 'MEDIUM',
                    'severity_score': 0.6 + (severity * 0.3),
                    'density': max_density,
                    'confidence': 0.82
                }
        
        return None
    
    def get_incident_summary(self):
        """Get summary of all detected incidents"""
        
        return {
            'total_alerts': len(self.alerts),
            'high_severity': len([a for a in self.alerts if a['severity'] == 'HIGH']),
            'medium_severity': len([a for a in self.alerts if a['severity'] == 'MEDIUM']),
            'latest_alert': self.alerts[-1] if self.alerts else None
        }
