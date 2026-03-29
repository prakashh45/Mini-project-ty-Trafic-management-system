"""
Frame Analyzer - Analyze individual frames from traffic videos
Detects vehicles, estimates speeds, and provides detailed statistics
"""

import cv2
import numpy as np
import pandas as pd
import os
from typing import Dict, List, Tuple, Optional
from detector import VehicleDetector
from speed import SpeedEstimator


class FrameAnalyzer:
    """Analyzes and extracts data from individual video frames"""
    
    def __init__(self):
        """Initialize frame analyzer"""
        self.detector = VehicleDetector()
        self.speed_estimator = SpeedEstimator()
        self.vehicle_types = ['Person', 'Car', 'Motorbike', 'Bus', 'Truck', 'Auto Rickshaw']
    
    def analyze_frame(self, video_path: str, frame_number: int) -> Dict:
        """
        Analyze a specific frame from a video
        
        Args:
            video_path: Path to video file
            frame_number: Frame index to analyze (0-based)
            
        Returns:
            Dictionary with analysis results
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        
        if frame_number < 0 or frame_number >= total_frames:
            raise ValueError(f"Frame {frame_number} out of range [0, {total_frames-1}]")
        
        # Jump to frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            raise RuntimeError(f"Failed to read frame {frame_number}")
        
        # Detect vehicles (current detector returns tuple: (detections_list, yolo_result))
        detections, _ = self.detector.detect_frame(frame, use_tracker=True, frame_idx=frame_number)
        
        # Extract vehicle information
        vehicles = []
        vehicle_counts = {vtype: 0 for vtype in self.vehicle_types}

        if detections:
            for det in detections:
                x1, y1, x2, y2 = int(det['x1']), int(det['y1']), int(det['x2']), int(det['y2'])
                class_id = int(det.get('class_id', -1))
                confidence = float(det.get('confidence', 0.0))
                track_id = int(det.get('track_id', -1))
                vehicle_type = str(det.get('type', 'Unknown'))
                if vehicle_type not in vehicle_counts:
                    vehicle_counts[vehicle_type] = 0
                vehicle_counts[vehicle_type] += 1

                center_x, center_y = det.get('center', ((x1 + x2) // 2, (y1 + y2) // 2))
                frame_width = frame.shape[1]
                lane = (int(center_x) // max(1, (frame_width // 3))) + 1  # Lanes 1-3
                speed = float(det.get('speed_kmh', 0.0))

                vehicle_info = {
                    'ID': track_id,
                    'Class_ID': class_id,
                    'Type': vehicle_type,
                    'Confidence': confidence,
                    'X1': x1,
                    'Y1': y1,
                    'X2': x2,
                    'Y2': y2,
                    'Center_X': int(center_x),
                    'Center_Y': int(center_y),
                    'Lane': lane,
                    'Speed (km/h)': speed,
                    'Width': x2 - x1,
                    'Height': y2 - y1
                }

                vehicles.append(vehicle_info)
        
        # Determine congestion level
        total_vehicles = len(vehicles)
        if total_vehicles < 5:
            congestion = 'LOW'
        elif total_vehicles < 15:
            congestion = 'MEDIUM'
        elif total_vehicles < 25:
            congestion = 'HIGH'
        else:
            congestion = 'CRITICAL'
        
        analysis_result = {
            'video_path': video_path,
            'frame_number': frame_number,
            'total_frames': total_frames,
            'frame_shape': frame.shape,
            'timestamp': frame_number / max(1.0, fps),
            'total_vehicles': total_vehicles,
            'vehicle_counts': vehicle_counts,
            'congestion_level': congestion,
            'vehicles': vehicles,
            'frame': frame
        }
        
        return analysis_result
    
    def analyze_and_draw(self, video_path: str, frame_number: int) -> Tuple[np.ndarray, Dict]:
        """
        Analyze frame and draw detections
        
        Args:
            video_path: Path to video file
            frame_number: Frame index
            
        Returns:
            Tuple of (annotated_frame, analysis_dict)
        """
        analysis = self.analyze_frame(video_path, frame_number)
        frame = analysis['frame'].copy()
        
        # Draw detections
        for vehicle in analysis['vehicles']:
            x1, y1, x2, y2 = vehicle['X1'], vehicle['Y1'], vehicle['X2'], vehicle['Y2']
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{vehicle['Type']} (ID:{vehicle['ID']}, Lane {vehicle['Lane']})"
            cv2.putText(frame, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Draw speed
            speed_text = f"{vehicle['Speed (km/h)']} km/h"
            cv2.putText(frame, speed_text, (x1, y2 + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Add frame info overlay
        height, width = frame.shape[:2]
        
        # Background box
        cv2.rectangle(frame, (10, 10), (500, 120), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (500, 120), (255, 255, 255), 2)
        
        # Info text
        info_lines = [
            f"Frame: {analysis['frame_number']}/{analysis['total_frames']}",
            f"Total Vehicles: {analysis['total_vehicles']}",
            f"Congestion: {analysis['congestion_level']}",
            f"Vehicle Distribution: {analysis['vehicle_counts']}"
        ]
        
        y_offset = 30
        for line in info_lines:
            cv2.putText(frame, line, (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            y_offset += 25
        
        return frame, analysis
    
    def save_analysis_image(self, video_path: str, frame_number: int, output_path: str):
        """
        Save annotated frame analysis as image
        
        Args:
            video_path: Path to video file
            frame_number: Frame index
            output_path: Where to save the image
        """
        frame, analysis = self.analyze_and_draw(video_path, frame_number)
        
        # Create output directory if needed
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        
        # Save image
        cv2.imwrite(output_path, frame)
        print(f"✅ Frame analysis saved to: {output_path}")
        
        return frame, analysis
    
    def export_analysis_csv(self, video_path: str, frame_number: int, output_path: str):
        """
        Export frame analysis as CSV
        
        Args:
            video_path: Path to video file
            frame_number: Frame index
            output_path: Where to save the CSV
        """
        analysis = self.analyze_frame(video_path, frame_number)
        
        if not analysis['vehicles']:
            print("No vehicles detected in frame")
            return None
        
        # Create output directory if needed
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        
        # Convert to DataFrame
        df = pd.DataFrame(analysis['vehicles'])
        
        # Drop frame column if exists
        if 'frame' in df.columns:
            df = df.drop('frame', axis=1)
        
        # Save to CSV
        df.to_csv(output_path, index=False)
        print(f"✅ Analysis CSV saved to: {output_path}")
        
        return df
    
    def get_vehicle_distribution_stats(self, analysis: Dict) -> Dict:
        """
        Get statistics about vehicle distribution in frame
        
        Args:
            analysis: Analysis result dictionary
            
        Returns:
            Statistics dictionary
        """
        if not analysis['vehicles']:
            return {'error': 'No vehicles detected'}
        
        df = pd.DataFrame(analysis['vehicles'])
        
        stats = {
            'total_vehicles': len(df),
            'by_type': df['Type'].value_counts().to_dict(),
            'by_lane': df['Lane'].value_counts().to_dict(),
            'average_speed': df['Speed (km/h)'].mean(),
            'max_speed': df['Speed (km/h)'].max(),
            'min_speed': df['Speed (km/h)'].min(),
            'confidence_avg': df['Confidence'].mean(),
            'confidence_min': df['Confidence'].min()
        }
        
        return stats
    
    def compare_frames(self, video_path: str, frame1: int, frame2: int) -> Dict:
        """
        Compare two frames from the same video
        
        Args:
            video_path: Path to video file
            frame1: First frame index
            frame2: Second frame index
            
        Returns:
            Comparison dictionary
        """
        analysis1 = self.analyze_frame(video_path, frame1)
        analysis2 = self.analyze_frame(video_path, frame2)
        
        comparison = {
            'frame1': frame1,
            'frame2': frame2,
            'vehicles_frame1': analysis1['total_vehicles'],
            'vehicles_frame2': analysis2['total_vehicles'],
            'vehicle_change': analysis2['total_vehicles'] - analysis1['total_vehicles'],
            'congestion_frame1': analysis1['congestion_level'],
            'congestion_frame2': analysis2['congestion_level'],
            'vehicle_types_frame1': analysis1['vehicle_counts'],
            'vehicle_types_frame2': analysis2['vehicle_counts']
        }
        
        return comparison


def main():
    """Main entry point for frame analyzer"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze individual video frames")
    parser.add_argument('--video', type=str, required=True, help='Video file path')
    parser.add_argument('--frame', type=int, required=True, help='Frame number to analyze')
    parser.add_argument('--output', type=str, default='output/frame_analysis.jpg',
                       help='Output image path')
    parser.add_argument('--csv', type=str, default=None, help='Export analysis to CSV')
    parser.add_argument('--compare', type=int, default=None, help='Compare with another frame')
    
    args = parser.parse_args()
    
    # Create analyzer
    analyzer = FrameAnalyzer()
    
    try:
        # Analyze frame
        print(f"Analyzing frame {args.frame} from {args.video}...")
        frame, analysis = analyzer.save_analysis_image(args.video, args.frame, args.output)
        
        # Print statistics
        print(f"\n📊 Frame Analysis:")
        print(f"  Total Vehicles: {analysis['total_vehicles']}")
        print(f"  Congestion Level: {analysis['congestion_level']}")
        print(f"  Vehicle Distribution: {analysis['vehicle_counts']}")
        
        # Get detailed stats
        stats = analyzer.get_vehicle_distribution_stats(analysis)
        if 'error' not in stats:
            print(f"\n📈 Detailed Statistics:")
            print(f"  Average Speed: {stats['average_speed']:.1f} km/h")
            print(f"  Speed Range: {stats['min_speed']:.1f} - {stats['max_speed']:.1f} km/h")
            print(f"  Avg Confidence: {stats['confidence_avg']:.3f}")
        
        # Export CSV if requested
        if args.csv:
            analyzer.export_analysis_csv(args.video, args.frame, args.csv)
        
        # Compare frames if requested
        if args.compare is not None:
            print(f"\n🔄 Comparing frames {args.frame} and {args.compare}...")
            comparison = analyzer.compare_frames(args.video, args.frame, args.compare)
            print(f"  Frame {args.frame}: {comparison['vehicles_frame1']} vehicles ({comparison['congestion_frame1']})")
            print(f"  Frame {args.compare}: {comparison['vehicles_frame2']} vehicles ({comparison['congestion_frame2']})")
            print(f"  Change: {comparison['vehicle_change']:+d} vehicles")
        
        print(f"\n✅ Analysis complete!")
    
    except Exception as e:
        print(f"❌ Error: {e}")
        return False
    
    return True


if __name__ == "__main__":
    main()
