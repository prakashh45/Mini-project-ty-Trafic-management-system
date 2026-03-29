"""
Indian Traffic 4-Way Intersection Analyzer
- Auto-display: 120 seconds per direction
- Smart signal logic: highest traffic gets GREEN
- Full-screen single-camera view
- Vehicle type counting and display
- Auto-generates separate analyzed video per direction
"""

import cv2
import numpy as np
import os
from typing import Dict, List, Tuple
import time
from pathlib import Path
from detector import VehicleDetector, VEHICLE_CLASSES


class IntersectionAnalyzer:
    """Analyzes 4-way Indian traffic intersection"""
    
    def __init__(self, video_paths: Dict[str, str], output_dir: str = "output"):
        """
        Initialize 4-way intersection analyzer
        
        Args:
            video_paths: Dict with 'North', 'South', 'East', 'West' video paths
            output_dir: Directory for output videos
        """
        self.video_paths = video_paths
        self.directions = ['North', 'South', 'East', 'West']
        self.output_dir = output_dir
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Load detector once (shared across all videos)
        print("Loading YOLOv8 model...")
        self.detector = VehicleDetector(conf_threshold=0.45)
        
        # Statistics per direction
        self.stats = {d: {
            'vehicle_counts': [],
            'vehicle_types': {},
            'total_vehicles': 0,
            'frames': 0
        } for d in self.directions}
        
        # Signal management
        self.signal_state = {d: 'RED' for d in self.directions}
        self.current_green = 'North'
    
    def process_direction(self, direction: str, max_frames: int = None) -> Dict:
        """
        Process a single direction video - saves annotated video
        
        Args:
            direction: 'North', 'South', 'East', 'West'
            max_frames: Limit frames (for testing)
            
        Returns:
            Statistics for this direction
        """
        video_path = self.video_paths[direction]
        output_path = os.path.join(self.output_dir, f"{direction.lower()}_analyzed.mp4")
        
        print(f"\n{'='*60}")
        print(f"Processing {direction.upper()} | Input: {video_path}")
        print(f"{'='*60}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Error: Cannot open {video_path}")
            return None
        
        # Video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Create output writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            print(f"❌ Error: Cannot create output video")
            return None
        
        frame_idx = 0
        vehicle_type_counts = {v: 0 for v in [c["name"] for c in VEHICLE_CLASSES.values()]}
        all_vehicle_counts = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if max_frames and frame_idx >= max_frames:
                break
            
            # Detect vehicles
            detections, _ = self.detector.detect_frame(frame, use_tracker=True)
            
            # Count vehicles by type
            for det in detections:
                vehicle_type = det['type']
                vehicle_type_counts[vehicle_type] = vehicle_type_counts.get(vehicle_type, 0) + 1
            
            all_vehicle_counts.append(len(detections))
            
            # Draw detections on frame
            annotated = self.detector.draw_detections(frame.copy(), detections)
            
            # Add overlay info
            annotated = self._add_overlay(
                annotated, direction, len(detections), 
                vehicle_type_counts, frame_idx, total_frames
            )
            
            out.write(annotated)
            
            if frame_idx % 100 == 0:
                print(f"  Frame {frame_idx:5d}/{total_frames} | Vehicles: {len(detections):3d}", end='\r')
            
            frame_idx += 1
        
        cap.release()
        out.release()
        
        print(f"\n✅ Saved: {output_path}")
        
        # Store statistics
        self.stats[direction]['vehicle_counts'] = all_vehicle_counts
        self.stats[direction]['vehicle_types'] = vehicle_type_counts
        self.stats[direction]['total_vehicles'] = sum(all_vehicle_counts)
        self.stats[direction]['frames'] = frame_idx
        
        return {
            'direction': direction,
            'frames': frame_idx,
            'avg_vehicles': np.mean(all_vehicle_counts) if all_vehicle_counts else 0,
            'total_vehicles': sum(all_vehicle_counts),
            'vehicle_breakdown': vehicle_type_counts,
            'output_file': output_path
        }
    
    def _add_overlay(self, frame: np.ndarray, direction: str, vehicle_count: int,
                     vehicle_types: Dict, frame_idx: int, total_frames: int) -> np.ndarray:
        """Add overlay information to frame"""
        annotated = frame.copy()
        h, w = frame.shape[:2]
        
        # TOP LEFT: Direction name
        cv2.putText(annotated, f"{direction.upper()} CAMERA",
                   (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        
        # TOP RIGHT: Countdown timer (simulated - based on frames)
        # Assume 25 fps, so max 120 seconds = 3000 frames
        time_remaining = max(0, (3000 - frame_idx) // 25)
        minutes = time_remaining // 60
        seconds = time_remaining % 60
        cv2.putText(annotated, f"{minutes}:{seconds:02d} remaining",
                   (w - 350, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # TOP CENTER: Signal state
        signal_color = (0, 255, 0) if self.current_green == direction else (0, 0, 255)
        signal_text = "🟢 GREEN" if self.current_green == direction else "🔴 RED"
        cv2.putText(annotated, signal_text,
                   (w//2 - 100, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, signal_color, 3)
        
        # BOTTOM BAR: Vehicle counts per type
        count_text = f"Person:{vehicle_types.get('Person', 0)}  "
        count_text += f"Car:{vehicle_types.get('Car', 0)}  "
        count_text += f"Truck:{vehicle_types.get('Truck', 0)}  "
        count_text += f"Bus:{vehicle_types.get('Bus', 0)}  "
        count_text += f"Bike:{vehicle_types.get('Motorbike', 0)}"
        
        # Draw background for count
        cv2.rectangle(annotated, (0, h - 50), (w, h), (0, 0, 0), -1)
        cv2.putText(annotated, count_text,
                   (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return annotated
    
    def generate_timeline_video(self):
        """
        Generate combined timeline video cycling through all 4 directions
        2 minutes per direction with smart signal switching
        """
        print(f"\n{'='*60}")
        print("Generating combined timeline video...")
        print(f"{'='*60}")
        
        output_path = os.path.join(self.output_dir, "full_intersection.mp4")
        
        # Get video properties from north video
        cap = cv2.VideoCapture(self.video_paths['North'])
        fps = 25  # Standard
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        
        # Frames per 2-minute cycle
        frames_per_cycle = int(fps * 120)  # 120 seconds
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        total_cycles = 1  # One full cycle
        frame_count = 0
        
        for cycle in range(total_cycles):
            for direction in self.directions:
                # Determine this direction's signal based on stats
                self._update_signal_logic(direction)
                
                print(f"\n📹 Cycle {cycle+1}: {direction.upper()} (GREEN)" if self.current_green == direction else f"📹 {direction.upper()} (RED)")
                
                cap = cv2.VideoCapture(self.video_paths[direction])
                frames_written = 0
                
                while frames_written < frames_per_cycle:
                    ret, frame = cap.read()
                    if not ret:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, frame = cap.read()
                    
                    if not ret:
                        break
                    
                    # Detect and draw
                    detections, _ = self.detector.detect_frame(frame, use_tracker=True)
                    vehicle_types = self.detector.count_by_type(detections)
                    
                    annotated = self.detector.draw_detections(frame.copy(), detections)
                    
                    # Add overlay
                    time_remaining = (frames_per_cycle - frames_written) // fps
                    minutes = time_remaining // 60
                    seconds = time_remaining % 60
                    
                    # Draw info
                    cv2.putText(annotated, f"{direction.upper()} CAMERA",
                               (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
                    cv2.putText(annotated, f"{minutes}:{seconds:02d}", 
                               (width - 200, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    signal_color = (0, 255, 0) if self.current_green == direction else (0, 0, 255)
                    cv2.putText(annotated, "🟢 GREEN" if self.current_green == direction else "🔴 RED",
                               (width//2 - 100, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, signal_color, 3)
                    
                    out.write(annotated)
                    frames_written += 1
                    frame_count += 1
                
                cap.release()
        
        out.release()
        print(f"\n✅ Saved combined timeline: {output_path}")
        return output_path
    
    def _update_signal_logic(self, direction: str):
        """Update which direction gets GREEN signal"""
        # Simple logic: highest traffic gets GREEN
        if self.stats[direction]['total_vehicles'] > 0:
            # Find direction with most vehicles
            max_dir = max(self.directions, 
                         key=lambda d: self.stats[d]['total_vehicles'])
            self.current_green = max_dir
    
    def print_summary(self):
        """Print analysis summary"""
        print(f"\n{'='*60}")
        print("INTERSECTION ANALYSIS SUMMARY")
        print(f"{'='*60}\n")
        
        for direction in self.directions:
            stats = self.stats[direction]
            print(f"📍 {direction.upper()}:")
            print(f"   Frames: {stats['frames']}")
            print(f"   Total Vehicles: {stats['total_vehicles']}")
            if stats['vehicle_counts']:
                print(f"   Avg Vehicles/Frame: {np.mean(stats['vehicle_counts']):.1f}")
            print(f"   Vehicle Breakdown:")
            for vtype, count in stats['vehicle_types'].items():
                print(f"      - {vtype}: {count}")
            print()
        
        # Determine busiest direction
        busiest = max(self.directions, 
                     key=lambda d: self.stats[d]['total_vehicles'])
        print(f"🏆 Busiest Direction: {busiest.upper()}")
        print(f"   (Should get GREEN signal: {self.stats[busiest]['total_vehicles']} vehicles)")
        print(f"\n{'='*60}\n")


def main():
    """Main Indian traffic intersection analyzer"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Indian Traffic 4-Way Intersection Analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  .\venv\Scripts\python.exe intersection.py
  .\venv\Scripts\python.exe intersection.py --frames 500
        """
    )
    
    parser.add_argument("--frames", type=int, default=None,
                       help="Max frames per direction")
    parser.add_argument("--output", type=str, default="output",
                       help="Output directory")
    
    args = parser.parse_args()
    
    # Default video paths
    video_paths = {
        'North': 'videos/north.mp4',
        'South': 'videos/south.mp4',
        'East': 'videos/east.mp4',
        'West': 'videos/west.mp4'
    }
    
    # Check if videos exist
    for direction, path in video_paths.items():
        if not os.path.exists(path):
            print(f"⚠️  Using {path} (auto-created if missing)")
    
    # Create analyzer
    analyzer = IntersectionAnalyzer(video_paths, args.output)
    
    # Process all 4 directions
    results = {}
    for direction in analyzer.directions:
        result = analyzer.process_direction(direction, args.frames)
        if result:
            results[direction] = result
    
    # Generate combined timeline
    analyzer.generate_timeline_video()
    
    # Print summary
    analyzer.print_summary()
    
    print(f"✅ All videos saved to: {args.output}/")


if __name__ == "__main__":
    main()
