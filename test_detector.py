"""
Complete Traffic Analysis Pipeline 🚗💨
Integrated workflow: Video → Detection → Tracking → Analysis
One stop shop for all your traffic monitoring needs!
"""

import os
import sys
import time
import numpy as np
import cv2
from pathlib import Path
from typing import Optional, Dict, List, Any, Tuple
import random
from collections import deque

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from models.detector import YOLODetector, create_yolo_detector, create_yolo_world_detector
from models.tracker import Sort
from utils.video_processor import VideoProcessor, ProcessingStats

# Try to import analyzer (optional)
try:
    from utils.analyzer import TrafficAnalyzer
    HAS_ANALYZER = True
except ImportError:
    HAS_ANALYZER = False
    print("⚠️ TrafficAnalyzer not available - continuing without advanced analysis")

class TrafficPipeline:
    """
    Complete traffic analysis pipeline integrating detection and tracking.
    Because life's too short for scattered code! 🎯
    """
    
    def __init__(
        self,
        detector: YOLODetector,
        tracker: Optional[Sort] = None,
        enable_tracking: bool = True,
        tracking_confidence_threshold: float = 0.3,
        show_trails: bool = False,
        max_trail_length: int = 30
    ):
        """
        Initialize the traffic analysis pipeline.
        
        Args:
            detector: YOLO detector instance
            tracker: SORT tracker instance (optional)
            enable_tracking: Whether to enable tracking
            tracking_confidence_threshold: Minimum confidence for tracking
            show_trails: Whether to show tracking trails
            max_trail_length: Maximum length of tracking trails
        """
        self.detector = detector
        self.enable_tracking = enable_tracking
        self.tracking_confidence_threshold = tracking_confidence_threshold
        self.show_trails = show_trails
        self.max_trail_length = max_trail_length
        
        # Initialize tracker
        if enable_tracking:
            self.tracker = tracker or Sort(max_age=30, min_hits=3, iou_threshold=0.3)
        else:
            self.tracker = None
        
        # Color palette for tracking
        self.track_colors = self._generate_colors(100)
        
        # Track trails storage
        self.track_trails = {}  # track_id: deque of (x, y) points
        
        # Statistics
        self.stats = {
            'total_detections': 0,
            'total_tracks': 0,
            'active_tracks': set(),
            'class_counts': {},
            'track_counts': {}
        }
    
    def _generate_colors(self, num_colors: int) -> List[Tuple[int, int, int]]:
        """Generate distinct colors for tracking visualization"""
        colors = []
        for i in range(num_colors):
            hue = (i * 137.508) % 360  # Golden angle approximation
            saturation = 90 + (i % 10)
            value = 90 + (i % 10)
            
            # Convert HSV to RGB
            import colorsys
            rgb = colorsys.hsv_to_rgb(hue/360, saturation/100, value/100)
            colors.append(tuple(int(c * 255) for c in rgb))
        
        return colors
    
    def process_frame(
        self,
        frame: np.ndarray,
        frame_num: int,
        draw_results: bool = True
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Process a single frame through the complete pipeline.
        
        Args:
            frame: Input frame
            frame_num: Frame number
            draw_results: Whether to draw detection/tracking results
            
        Returns:
            Tuple of (processed_frame, frame_info)
        """
        # Step 1: Detection
        detection_results = self.detector.detect(frame, save_results=False, show_results=False)
        
        # Step 2: Prepare tracking data
        detections_for_tracking = []
        all_detections = []
        
        for result in detection_results:
            for detection in result['detections']:
                bbox = detection['bbox']
                confidence = detection['confidence']
                class_name = detection['class_name']
                
                all_detections.append(detection)
                self.stats['class_counts'][class_name] = self.stats['class_counts'].get(class_name, 0) + 1
                
                # Filter detections for tracking
                if self.enable_tracking and confidence >= self.tracking_confidence_threshold:
                    # SORT expects [x1, y1, x2, y2, score] format
                    x1, y1, x2, y2 = bbox
                    detections_for_tracking.append([x1, y1, x2, y2, confidence])
        
        self.stats['total_detections'] += len(all_detections)
          # Step 3: Tracking
        tracked_objects = []
        print(self.enable_tracking, self.tracker)
        if self.enable_tracking and self.tracker is not None:
            if len(detections_for_tracking) > 0:
                tracked_objects = self.tracker.update(np.array(detections_for_tracking))
            else:
                tracked_objects = self.tracker.update(np.empty((0, 5)))
            print(f"Frame {frame_num}: {len(tracked_objects)} objects tracked")
            
            # Update tracking statistics and trails
            for track in tracked_objects:
                track_id = int(track[4])
                self.stats['active_tracks'].add(track_id)
                self.stats['track_counts'][track_id] = self.stats['track_counts'].get(track_id, 0) + 1
                
                # Update track trails
                if self.show_trails:
                    x1, y1, x2, y2 = track[:4]
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)
                    
                    if track_id not in self.track_trails:
                        from collections import deque
                        self.track_trails[track_id] = deque(maxlen=self.max_trail_length)
                    
                    self.track_trails[track_id].append((center_x, center_y))
        
        # Step 4: Visualization
        processed_frame = frame.copy()
        if draw_results:
            processed_frame = self._draw_results(
                processed_frame, all_detections, tracked_objects, frame_num
            )
        
        # Step 5: Compile frame info
        frame_info = {
            'frame_num': frame_num,
            'detections': all_detections,
            'tracks': tracked_objects,
            'detection_count': len(all_detections),
            'track_count': len(tracked_objects),
            'active_track_ids': [int(track[4]) for track in tracked_objects] if tracked_objects is not None else []        }
        
        return processed_frame, frame_info
    
    def _draw_results(
        self,
        frame: np.ndarray,
        detections: List[Dict],
        tracks: np.ndarray,
        frame_num: int
    ) -> np.ndarray:
        """Draw detection and tracking results on frame with enhanced ID display"""
        
        # Draw detections (lighter boxes)
        for detection in detections:
            bbox = detection['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            
            # Detection box (thin, light green)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 1)
            
            # Detection label (smaller, bottom of box)
            det_label = f"{detection['class_name']}: {detection['confidence']:.2f}"
            cv2.putText(frame, det_label, (x1, y2 + 15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        # Draw tracks (thicker, colored boxes with prominent IDs)
        if self.enable_tracking and len(tracks) > 0:
            for track in tracks:
                x1, y1, x2, y2, track_id = map(int, track)
                
                # Get color for this track
                color_idx = track_id % len(self.track_colors)
                color = self.track_colors[color_idx]
                
                # Track box (thick, colored)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                
                # Enhanced Track ID label with larger font and better visibility
                track_label = f"ID:{track_id}"
                label_font_scale = 0.8
                label_thickness = 2
                label_size = cv2.getTextSize(track_label, cv2.FONT_HERSHEY_SIMPLEX, 
                                           label_font_scale, label_thickness)[0]
                
                # Label background with padding
                padding = 5
                bg_x1 = x1
                bg_y1 = y1 - label_size[1] - padding * 2
                bg_x2 = x1 + label_size[0] + padding * 2
                bg_y2 = y1
                
                # Draw background rectangle
                cv2.rectangle(frame, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
                
                # Draw border around label
                cv2.rectangle(frame, (bg_x1, bg_y1), (bg_x2, bg_y2), (255, 255, 255), 1)
                
                # Label text (white on colored background)
                cv2.putText(frame, track_label, (x1 + padding, y1 - padding), 
                           cv2.FONT_HERSHEY_SIMPLEX, label_font_scale, (255, 255, 255), label_thickness)
                
                # Optional: Draw track center point
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                cv2.circle(frame, (center_x, center_y), 3, color, -1)
                cv2.circle(frame, (center_x, center_y), 3, (255, 255, 255), 1)
        
        # Draw tracking trails
        if self.show_trails and len(tracks) > 0:
            for track in tracks:
                track_id = int(track[4])
                
                # Get trail points
                if track_id in self.track_trails:
                    trail = self.track_trails[track_id]
                    if len(trail) > 1:
                        # Draw trail as polyline
                        trail_np = np.array(list(trail), dtype=np.int32)
                        cv2.polylines(frame, [trail_np], isClosed=False, color=(255, 255, 255), thickness=2)
        
        # Enhanced frame info panel
        info_panel_height = 120 if self.enable_tracking else 90
        cv2.rectangle(frame, (5, 5), (350, info_panel_height), (0, 0, 0), -1)  # Black background
        cv2.rectangle(frame, (5, 5), (350, info_panel_height), (255, 255, 255), 2)  # White border
        
        info_y = 25
        cv2.putText(frame, f"Frame: {frame_num}", (15, info_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        info_y += 25
        cv2.putText(frame, f"Detections: {len(detections)}", (15, info_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        if self.enable_tracking:
            info_y += 25
            active_tracks_text = f"Active Tracks: {len(tracks)}"
            cv2.putText(frame, active_tracks_text, (15, info_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            # Show track IDs in info panel
            if len(tracks) > 0:
                info_y += 25
                track_ids = [int(track[4]) for track in tracks]
                track_ids_text = f"Track IDs: {', '.join(map(str, sorted(track_ids)))}"
                # Truncate if too long
                if len(track_ids_text) > 40:
                    track_ids_text = track_ids_text[:37] + "..."
                cv2.putText(frame, track_ids_text, (15, info_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        return frame
    
    def get_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics"""
        stats = self.stats.copy()
        stats['total_tracks'] = len(stats['active_tracks'])
        return stats


def test_complete_pipeline():
    """Test the complete traffic analysis pipeline with detection and tracking! 🚀"""
    
    # ⚙️ === MAIN CONFIGURATION === ⚙️
    
    # MODEL SELECTION
    model_type = "regular"  # "regular" or "world"
    
    # Model paths
    regular_model_path = "weights/multiple_vehicle_v8s.pt"
    world_model_path = "weights/yolov8s-worldv2.pt"
    world_custom_classes = ["car", "truck", "bus", "motorcycle", "bicycle", "person"]
    
    # Video settings
    video_path = "data/Road_1.mp4"
    max_frames = 200  # Process first N frames
    frame_skip = 1    # Process every N frames
    
    # Detection settings
    confidence_threshold = 0.5
    iou_threshold = 0.45
    
    # Tracking settings
    enable_tracking = True
    tracking_confidence_threshold = 0.3
    tracker_max_age = 30
    tracker_min_hits = 3
    tracker_iou_threshold = 0.3
    
    # Output settings
    save_output_video = True
    output_path = "output/complete_pipeline_demo.mp4"
    show_live_display = True
    
    # Performance settings
    target_fps = None  # None = process as fast as possible
    progress_interval = 30
    
    # ⚙️ === END CONFIGURATION === ⚙️
    
    print(f"\n🚗💨 Complete Traffic Analysis Pipeline")
    print("=" * 50)
    print(f"📹 Video: {video_path}")
    print(f"🎯 Model: {model_type.upper()}")
    print(f"🔍 Detection threshold: {confidence_threshold}")
    print(f"📊 Tracking: {'Enabled' if enable_tracking else 'Disabled'}")
    print(f"🎬 Max frames: {max_frames}")
    
    try:
        # Step 1: Initialize detector
        print(f"\n🔧 Loading {model_type} detector...")
        
        if model_type == "regular":
            if not os.path.exists(regular_model_path):
                print(f"❌ Model not found: {regular_model_path}")
                return False
            
            detector = create_yolo_detector(
                model_path=regular_model_path,
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold
            )
            print(f"✅ Regular YOLO loaded: {regular_model_path}")
            
        elif model_type == "world":
            if not os.path.exists(world_model_path):
                print(f"❌ Model not found: {world_model_path}")
                return False
            
            detector = create_yolo_world_detector(
                model_path=world_model_path,
                custom_classes=world_custom_classes,
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold
            )
            print(f"✅ YOLO-World loaded: {world_model_path}")
            print(f"🎯 Custom classes: {world_custom_classes}")
        
        else:
            print(f"❌ Unknown model type: {model_type}")
            return False
        
        # Step 2: Initialize tracker
        tracker = None
        if enable_tracking:
            tracker = Sort(
                max_age=tracker_max_age,
                min_hits=tracker_min_hits,
                iou_threshold=tracker_iou_threshold
            )
            print(f"🎯 SORT tracker initialized")
        
        # Step 3: Initialize pipeline
        pipeline = TrafficPipeline(
            detector=detector,
            tracker=tracker,
            enable_tracking=enable_tracking,
            tracking_confidence_threshold=tracking_confidence_threshold
        )
        print(f"🔗 Pipeline ready!")
        
        # Step 4: Process video with integrated pipeline
        print(f"\n🎬 Starting video processing...")
        
        # Create custom frame processor
        def pipeline_frame_processor(frame, results, frame_num):
            # Process through our pipeline
            processed_frame, frame_info = pipeline.process_frame(frame, frame_num)
            
            # Display progress
            if frame_num % progress_interval == 0:
                stats = pipeline.get_stats()
                print(f"📈 Frame {frame_num}: "
                      f"Detections: {stats['total_detections']}, "
                      f"Active Tracks: {len(stats['active_tracks'])}")
            
            return processed_frame
        
        # Use VideoProcessor for efficient processing
        with VideoProcessor(
            input_path=video_path,
            output_path=output_path if save_output_video else None,
            frame_skip=frame_skip,
            max_frames=max_frames
        ) as processor:
            
            if show_live_display:
                # Real-time simulation with display
                stats = processor.process_realtime_simulation(
                    detector=detector,
                    display=True,
                    target_fps=target_fps
                )
            else:
                # Batch processing
                stats = processor.process_video(
                    detector=detector,
                    frame_processor=pipeline_frame_processor,
                    save_output=save_output_video
                )
        
        # Step 5: Final Results
        pipeline_stats = pipeline.get_stats()
        print(f"\n🏁 Pipeline Results:")
        print("=" * 40)
        print(f"📊 Processing Statistics:")
        print(f"   Frames processed: {stats.frames_processed}")
        print(f"   Processing FPS: {stats.processing_fps:.1f}")
        print(f"   Avg processing time: {stats.avg_processing_time:.3f}s")
        
        print(f"\n🔍 Detection & Tracking:")
        print(f"   Total detections: {pipeline_stats['total_detections']}")
        print(f"   Unique tracks: {pipeline_stats['total_tracks']}")
        print(f"   Avg detections/frame: {pipeline_stats['total_detections']/stats.frames_processed:.1f}")
        
        if pipeline_stats['class_counts']:
            print(f"\n🏷️ Object Classes:")
            for class_name, count in sorted(pipeline_stats['class_counts'].items()):
                percentage = (count / pipeline_stats['total_detections']) * 100
                print(f"   {class_name}: {count} ({percentage:.1f}%)")
        
        if enable_tracking and pipeline_stats['track_counts']:
            print(f"\n📊 Tracking Performance:")
            track_lengths = list(pipeline_stats['track_counts'].values())
            print(f"   Avg track length: {np.mean(track_lengths):.1f} frames")
            print(f"   Longest track: {max(track_lengths)} frames")
            print(f"   Shortest track: {min(track_lengths)} frames")
        
        # Performance assessment
        if stats.processing_fps >= 25:
            print(f"\n🚀 Excellent! Real-time capable at {stats.processing_fps:.1f} FPS")
        elif stats.processing_fps >= 15:
            print(f"\n👍 Good performance at {stats.processing_fps:.1f} FPS")
        elif stats.processing_fps >= 10:
            print(f"\n⚠️ Moderate performance at {stats.processing_fps:.1f} FPS")
        else:
            print(f"\n🐌 Slow performance at {stats.processing_fps:.1f} FPS")
        
        if save_output_video:
            print(f"\n💾 Output video saved: {output_path}")
        
        return True
        
    except Exception as e:
        print(f"❌ Pipeline test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_single_model():
    """Legacy single model test - kept for compatibility"""
    print("🔄 Redirecting to complete pipeline test...")
    return test_complete_pipeline()


def test_video_processor_integration():
    """Test VideoProcessor integration with different processing modes"""
    
    print(f"\n🎬 Testing VideoProcessor Integration")
    print("=" * 40)
    
    video_path = "data/Road_1.mp4"
    model_path = "weights/multiple_vehicle_v8s.pt"
    
    try:
        # Create detector
        detector = create_yolo_detector(model_path=model_path)
        
        # Test 1: Basic video processing
        print(f"\n🧪 Test 1: Basic Video Processing")
        with VideoProcessor(video_path, max_frames=50) as processor:
            stats = processor.process_video(detector, save_output=False)
            print(f"✅ Processed {stats.frames_processed} frames at {stats.processing_fps:.1f} FPS")
        
        # Test 2: Real-time simulation
        print(f"\n🧪 Test 2: Real-time Simulation")
        with VideoProcessor(video_path, max_frames=30) as processor:
            stats = processor.process_realtime_simulation(detector, display=False, target_fps=15)
            success_rate = (1 - stats.frames_skipped / max(1, stats.frames_processed)) * 100
            print(f"✅ Real-time success rate: {success_rate:.1f}%")
        
        # Test 3: Frame extraction
        print(f"\n🧪 Test 3: Frame Extraction")
        output_dir = "output/extracted_frames"
        with VideoProcessor(video_path, max_frames=60) as processor:
            extracted_files = processor.extract_frames(output_dir, interval=20)
            print(f"✅ Extracted {len(extracted_files)} frames to {output_dir}")
        
        return True
        
    except Exception as e:
        print(f"❌ Integration test failed: {e}")
        return False


def main():
    """Main execution with multiple test options! 🎯"""
    
    print("🚗💨 Complete Traffic Analysis Pipeline Test Suite")
    print("=" * 55)
    print("Available tests:")
    print("1. Complete Pipeline (Detection + Tracking)")
    print("2. VideoProcessor Integration Test")
    print("3. Single Model Test (Legacy)")
    print("")
    
    # Default to complete pipeline test
    test_choice = input("Choose test (1-3) or press Enter for complete pipeline: ").strip()
    
    if test_choice == "2":
        print("\n🧪 Running VideoProcessor Integration Test...")
        success = test_video_processor_integration()
    elif test_choice == "3":
        print("\n🧪 Running Single Model Test...")
        success = test_single_model()
    else:
        print("\n🧪 Running Complete Pipeline Test...")
        success = test_complete_pipeline()
    
    if success:
        print("\n🎉 Test completed successfully!")
        print("💡 Tips:")
        print("   - Adjust parameters in the test functions")
        print("   - Press 'Q' during live display to quit early")
        print("   - Check output/ folder for saved videos")
    else:
        print("\n💥 Test failed - check your settings and file paths!")
    
    print("\n📚 Next steps:")
    print("   - Try different models or parameters")
    print("   - Test with different videos") 
    print("   - Integrate with your own analysis code")


if __name__ == "__main__":
    main()
