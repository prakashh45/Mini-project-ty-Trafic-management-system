"""
Smart Traffic Signal Control Module
Adjusts signal timing based on traffic congestion levels
"""

import cv2
from enum import Enum
from typing import Dict, Tuple


class SignalState(Enum):
    """Traffic signal states"""
    RED = 0
    YELLOW = 1
    GREEN = 2


class TrafficSignalController:
    """Smart traffic signal that adapts to congestion levels"""
    
    def __init__(self):
        """Initialize traffic signal controller"""
        self.current_state = SignalState.RED
        self.state_duration = {
            SignalState.RED: 30,
            SignalState.YELLOW: 3,
            SignalState.GREEN: 25
        }
        self.time_in_state = 0
        
        # Adaptive timing based on congestion
        self.adaptive_timings = {
            'LOW': {
                SignalState.RED: 20,
                SignalState.YELLOW: 2,
                SignalState.GREEN: 15
            },
            'MEDIUM': {
                SignalState.RED: 25,
                SignalState.YELLOW: 3,
                SignalState.GREEN: 25
            },
            'HIGH': {
                SignalState.RED: 30,
                SignalState.YELLOW: 3,
                SignalState.GREEN: 40
            },
            'CRITICAL': {
                SignalState.RED: 20,
                SignalState.YELLOW: 3,
                SignalState.GREEN: 60
            }
        }
    
    def update_state(self, congestion_level: str, frame_rate: float = 30.0):
        """
        Update signal state based on time and congestion
        
        Args:
            congestion_level: Current congestion level (LOW, MEDIUM, HIGH, CRITICAL)
            frame_rate: Video frame rate for time calculation
        """
        # Update adaptive timings based on congestion
        if congestion_level in self.adaptive_timings:
            self.state_duration = self.adaptive_timings[congestion_level]
        
        # Increment time counter
        self.time_in_state += 1.0 / frame_rate
        
        # Check if we should transition to next state
        current_duration = self.state_duration[self.current_state]
        
        if self.time_in_state >= current_duration:
            self._transition_to_next_state()
    
    def _transition_to_next_state(self):
        """Transition traffic signal to next state (RED -> GREEN -> YELLOW -> RED)"""
        if self.current_state == SignalState.RED:
            self.current_state = SignalState.GREEN
        elif self.current_state == SignalState.GREEN:
            self.current_state = SignalState.YELLOW
        elif self.current_state == SignalState.YELLOW:
            self.current_state = SignalState.RED
        
        self.time_in_state = 0
    
    def get_signal_color(self) -> Tuple[int, int, int]:
        """Get RGB color for current signal state"""
        color_map = {
            SignalState.RED: (0, 0, 255),      # Red
            SignalState.YELLOW: (0, 255, 255), # Yellow
            SignalState.GREEN: (0, 255, 0)     # Green
        }
        return color_map[self.current_state]
    
    def get_signal_state_name(self) -> str:
        """Get human-readable signal state"""
        return self.current_state.name
    
    def get_remaining_time(self) -> float:
        """Get remaining time in current state"""
        return max(0, self.state_duration[self.current_state] - self.time_in_state)
    
    def get_signal_info(self) -> Dict:
        """Get complete signal information"""
        return {
            'state': self.current_state.name,
            'color': self.get_signal_color(),
            'remaining_time': self.get_remaining_time(),
            'total_duration': self.state_duration[self.current_state],
            'elapsed_time': self.time_in_state
        }
    
    def draw_signal(self, frame: cv2.Mat, x: int = 50, y: int = 50, 
                   radius: int = 30) -> cv2.Mat:
        """
        Draw traffic signal indicator on frame
        
        Args:
            frame: Input frame
            x, y: Position of signal
            radius: Size of signal circle
            
        Returns:
            Annotated frame
        """
        annotated = frame.copy()
        
        # Draw signal background (black rectangle)
        cv2.rectangle(annotated, (x - radius - 10, y - 3*radius - 10),
                     (x + radius + 10, y + 3*radius + 10), (0, 0, 0), -1)
        
        # Draw three signal lights
        positions = [
            (y - 2*radius, SignalState.RED),
            (y, SignalState.YELLOW),
            (y + 2*radius, SignalState.GREEN)
        ]
        
        for pos_y, state in positions:
            if state == self.current_state:
                # Active signal - filled and bright
                cv2.circle(annotated, (x, pos_y), radius, self.get_signal_color(), -1)
                # Add glow effect
                cv2.circle(annotated, (x, pos_y), radius + 5, self.get_signal_color(), 2)
            else:
                # Inactive signal - darker outline
                dark_color = tuple(int(c * 0.3) for c in self.get_signal_color())
                cv2.circle(annotated, (x, pos_y), radius, dark_color, 2)
        
        # Draw remaining time
        remaining = self.get_remaining_time()
        time_text = f"{remaining:.1f}s"
        cv2.putText(annotated, time_text, (x - 20, y + 3*radius + 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        return annotated
    
    def draw_signal_info(self, frame: cv2.Mat, x: int = 10, y: int = 350) -> cv2.Mat:
        """
        Draw signal information text on frame
        
        Args:
            frame: Input frame
            x, y: Position for info text
            
        Returns:
            Annotated frame
        """
        annotated = frame.copy()
        
        info = self.get_signal_info()
        color = info['color']
        
        # Draw signal state
        state_text = f"Signal: {info['state']}"
        cv2.putText(annotated, state_text, (x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        # Draw remaining time
        time_text = f"Remaining: {info['remaining_time']:.1f}s"
        cv2.putText(annotated, time_text, (x, y + 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        
        # Draw total duration
        duration_text = f"Total: {info['total_duration']}s"
        cv2.putText(annotated, duration_text, (x, y + 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        
        return annotated
    
    def get_optimal_timing(self, avg_vehicle_count: int, 
                          historical_count: float = 10.0) -> Dict[str, int]:
        """
        Calculate optimal signal timing based on vehicle count
        
        Args:
            avg_vehicle_count: Current average vehicle count
            historical_count: Historical average vehicle count
            
        Returns:
            Dictionary of optimal timings
        """
        # Calculate ratio
        if historical_count > 0:
            ratio = avg_vehicle_count / historical_count
        else:
            ratio = 1.0
        
        # Adjust green time based on traffic ratio
        base_green = 25
        adjusted_green = int(base_green * ratio)
        adjusted_green = min(60, max(10, adjusted_green))  # Clamp between 10-60
        
        return {
            'green': adjusted_green,
            'red': 30,
            'yellow': 3,
            'ratio': ratio
        }
    
    def simulate_queue_length(self, vehicles: int, green_time: float, 
                             lane_width: int = 3) -> int:
        """
        Simulate queue length that can pass in green time
        
        Args:
            vehicles: Number of vehicles waiting
            green_time: Duration of green light in seconds
            lane_width: Number of lanes in each direction
            
        Returns:
            Estimated number of vehicles that can pass
        """
        # Assume 0.5 seconds per vehicle to cross intersection
        vehicles_per_sec = lane_width * 2  # 2 vehicles per lane per second
        vehicles_passed = int(green_time * vehicles_per_sec)
        
        return min(vehicles_passed, vehicles)
