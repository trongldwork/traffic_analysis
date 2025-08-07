"""
Traffic Analysis Main Application
The command center for all your traffic detection needs! 🚦
"""

import argparse
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from models.detector import YOLODetector
from utils.video_processor import VideoProcessor, simulate_realtime_processing, process_video_with_detector
from models.tracker.tracker import init_tracker

custom_prompts = ['person', 'car', 'truck', 'bus']

def main():
    """
    Main application entry point.
    Where the magic happens! ✨
    """
    parser = argparse.ArgumentParser(description="Traffic Analysis with YOLO Detection")
    parser.add_argument("--input", "-i", required=True, help="Input video path")
    parser.add_argument("--output", "-o", help="Output video path")
    parser.add_argument("--model", "-m", default="yolov8n.pt", help="YOLO model name/path")
    parser.add_argument("--weights", "-w", help="Path to custom weights file (optional)")
    parser.add_argument("--confidence", "-c", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--iou", "-iou", type=float, default=0.45, help="IOU threshold for NMS")
    parser.add_argument("--realtime", "-rt", action="store_true", help="Simulate real-time processing")
    parser.add_argument("--fps", type=float, help="Target FPS for real-time simulation")
    parser.add_argument("--no-display", action="store_true", help="Disable display window")
    parser.add_argument("--frame-skip", type=int, default=1, help="Process every nth frame")
    parser.add_argument("--max-frames", type=int, help="Maximum frames to process")
    parser.add_argument("--tracker", type=str, default="sort", help="Object tracker to use (default: 'sort')")
    
    args = parser.parse_args()
    
    print("🚦 Traffic Analysis System Starting...")
    print(f"📁 Input: {args.input}")
    print(f"🤖 Model: {args.model}")
    print(f"🎯 Confidence: {args.confidence}")
    
    
    
    try:
        # Initialize the detector
        print("🔧 Initializing detector...")
        detector = YOLODetector(
            model_name=args.model,
            model_path=Path(args.weights) if args.weights else None,
            confidence_threshold=args.confidence,
            iou_threshold=args.iou
        )
        
        #add prompts to the detector if yolo-world
        if 'world' in args.model.lower():
            print("🌍 Adding custom prompts to YOLO detector...")
            detector.update_classes(custom_prompts)
        
        tracker = None
        # Initialize the tracker
        if args.tracker:
            print(f"🔍 Using tracker: {args.tracker}")
            
            tracker = init_tracker(args.tracker)
        
        # Initialize the video processor
        print("📹 Initializing video processor...")
        
        if args.realtime:
            # Real-time simulation mode
            print("⚡ Running real-time simulation...")
            stats = simulate_realtime_processing(
                input_path=args.input,
                detector=detector,
                tracker=tracker,
                target_fps=args.fps,
                display=not args.no_display
            )

            
        else:
            # Standard processing mode
            print("🎬 Processing video...")
            with VideoProcessor(
                input_path=args.input,
                output_path=args.output,
                frame_skip=args.frame_skip,
                max_frames=args.max_frames
            ) as processor:
                
                stats = processor.process_video(
                    detector=detector,
                    tracker=tracker,
                    save_output=args.output is not None,
                    # display=not args.no_display
                )
                
                if args.output:
                    print(f"   Output saved: {args.output}")
    
    except KeyboardInterrupt:
        print("\n⏹️ Processing interrupted by user")
    except Exception as e:
        print(f"💥 Error: {e}")
        return 1
    
    print("🏁 Done! Drive safely! 🚗")
    return 0


if __name__ == "__main__":
    exit(main())