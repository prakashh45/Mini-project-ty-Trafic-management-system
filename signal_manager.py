"""
Smart Traffic Signal Manager for 4-Way Intersection
Manages adaptive traffic signals for North, South, East, West directions
"""

from enum import Enum
from typing import Dict, Tuple
import time


class SignalState(Enum):
    """Traffic signal states"""
    RED = "RED"
    YELLOW = "YELLOW"
    GREEN = "GREEN"


class SignalManager:
    """Manages 4-way intersection traffic signals with adaptive timing"""
    
    def __init__(self):
        """Initialize signal manager"""
        self.directions = ['North', 'South', 'East', 'West']
        
        # Current state: which direction has GREEN
        self.current_green = 'North'
        
        # Signal states
        self.signal_state = {
            'North': SignalState.GREEN,
            'South': SignalState.RED,
            'East': SignalState.RED,
            'West': SignalState.RED
        }
        
        # Timing configuration
        self.green_duration = 25  # Default green time (seconds)
        self.yellow_duration = 3  # Yellow time (seconds)
        self.red_duration = 0     # Calculated based on other greens
        
        # Time tracking
        self.time_in_state = 0
        self.last_update_time = time.time()
        self.frame_count = 0
        
        # Vehicle counts per direction
        self.vehicle_counts = {
            'North': 0,
            'South': 0,
            'East': 0,
            'West': 0
        }
        
        # Green time mapping based on congestion
        self.min_green_time = 10
        self.max_green_time = 40
        
        # Active alerts
        self.active_alerts = []
    
    def update(self, counts: Dict[str, int], frame_rate: float = 30.0) -> Dict[str, str]:
        """
        Update signal state based on vehicle counts
        
        Args:
            counts: Dictionary with vehicle counts per direction
                   {'North': 5, 'South': 3, 'East': 8, 'West': 2}
            frame_rate: Video frame rate for time calculation
            
        Returns:
            Current signal state dict
        """
        # Update vehicle counts
        self.vehicle_counts = counts.copy()
        
        # Update time elapsed
        self.frame_count += 1
        
        # Check if we should transition to next state
        self._check_state_transition(counts)
        
        return self._get_signal_state()
    
    def _check_state_transition(self, counts: Dict[str, int]):
        """Check if it's time to transition to next signal state"""
        current_duration = self.green_duration
        
        # Increment time counter
        self.time_in_state += 1.0 / 30.0  # Assuming 30 fps
        
        # Check if green light duration expired
        if self.time_in_state >= current_duration:
            self._transition_to_next_direction(counts)
    
    def _transition_to_next_direction(self, counts: Dict[str, int]):
        """Transition to the next busiest direction"""
        
        # Get remaining directions that are not currently green
        remaining_dirs = [d for d in self.directions if d != self.current_green]
        
        # Find the direction with the most vehicles
        if remaining_dirs:
            next_green = max(remaining_dirs, key=lambda d: counts.get(d, 0))
        else:
            next_green = self.current_green
        
        # Update signals
        self.signal_state[self.current_green] = SignalState.RED
        self.signal_state[next_green] = SignalState.GREEN
        self.current_green = next_green
        
        # Calculate adaptive green time based on vehicle count
        vehicle_count = counts.get(next_green, 0)
        self.green_duration = self._calculate_green_time(vehicle_count)
        
        # Reset time counter
        self.time_in_state = 0
        self.frame_count = 0
    
    def _calculate_green_time(self, vehicle_count: int) -> int:
        """
        Calculate green light duration based on vehicle count
        
        Args:
            vehicle_count: Number of vehicles in the direction
            
        Returns:
            Green time in seconds (10-40 range)
        """
        # Low traffic: 10s green
        if vehicle_count < 3:
            return self.min_green_time
        # Medium traffic: scale up
        elif vehicle_count < 10:
            return int(self.min_green_time + (vehicle_count - 3) * 2)
        # High traffic: scale more
        elif vehicle_count < 20:
            return int(self.min_green_time + 14 + (vehicle_count - 10) * 2)
        # Critical traffic: max green time
        else:
            return self.max_green_time
    
    def _get_signal_state(self) -> Dict[str, str]:
        """Get current signal state as dictionary"""
        return {
            'North': self.signal_state['North'].value,
            'South': self.signal_state['South'].value,
            'East': self.signal_state['East'].value,
            'West': self.signal_state['West'].value,
            'green_direction': self.current_green,
            'remaining_time': self.get_remaining_time()
        }
    
    def get_green_direction(self) -> str:
        """Get which direction currently has GREEN signal"""
        return self.current_green
    
    def get_remaining_time(self) -> float:
        """Get remaining seconds for current green light"""
        remaining = max(0, self.green_duration - self.time_in_state)
        return round(remaining, 1)
    
    def get_signal_state(self) -> Dict[str, str]:
        """Get complete signal state dictionary"""
        return self._get_signal_state()
    
    def is_green(self, direction: str) -> bool:
        """Check if a direction has GREEN signal"""
        return self.signal_state[direction] == SignalState.GREEN
    
    def is_red(self, direction: str) -> bool:
        """Check if a direction has RED signal"""
        return self.signal_state[direction] == SignalState.RED
    
    def get_signal_color(self, direction: str) -> Tuple[int, int, int]:
        """Get RGB color for a direction's signal"""
        state = self.signal_state[direction]
        
        if state == SignalState.RED:
            return (0, 0, 255)  # Red
        elif state == SignalState.YELLOW:
            return (0, 255, 255)  # Yellow
        elif state == SignalState.GREEN:
            return (0, 255, 0)  # Green
        else:
            return (128, 128, 128)  # Gray (unknown)
    
    def _get_state(self, direction: str) -> str:
        """Get signal state for a specific direction"""
        return self.signal_state[direction].value
    
    def draw_signal(self, image, x: int, y: int, direction: str, radius: int = 20) -> None:
        """
        Draw signal circle on image
        
        Args:
            image: OpenCV image
            x, y: Position for signal
            direction: Direction name (North, South, East, West)
            radius: Circle radius
        """
        import cv2
        
        color = self.get_signal_color(direction)
        
        # Draw circle
        cv2.circle(image, (x, y), radius, color, -1)
        
        # Draw border
        cv2.circle(image, (x, y), radius + 2, (255, 255, 255), 2)
        
        # Draw direction label
        cv2.putText(image, direction[:1], (x - 5, y + 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    def get_statistics(self) -> Dict:
        """Get signal manager statistics"""
        return {
            'current_green': self.current_green,
            'remaining_time': self.get_remaining_time(),
            'green_duration': self.green_duration,
            'vehicle_counts': self.vehicle_counts,
            'total_vehicles': sum(self.vehicle_counts.values()),
            'busiest_direction': max(self.vehicle_counts, key=self.vehicle_counts.get),
            'signal_state': self._get_signal_state()
        }
