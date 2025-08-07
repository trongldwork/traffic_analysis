"""
Video processor for traffic analysis - because life's too short for manual frame handling! 🎬
Handles video input/output, frame processing, and detector integration like a boss.
"""

import cv2
import os
import time
import numpy as np
from typing import Optional, Callable, Generator, Dict, Any, Tuple, List
from pathlib import Path
import threading
from queue import Queue
from dataclasses import dataclass
from .track_history import TrackHistory, DirectionInfo


@dataclass
class VideoInfo:
    """Video metadata container"""
    width: int
    height: int
    fps: float
    total_frames: int
    duration: float
    codec: str


@dataclass
class ProcessingStats:
    """Processing statistics container"""
    frames_processed: int = 0
    frames_skipped: int = 0
    total_detections: int = 0
    avg_processing_time: float = 0.0
    processing_fps: float = 0.0
    start_time: float = 0.0
    end_time: float = 0.0


class VideoProcessor:
    """
    Advanced video processor with detector integration.
    Handles the heavy lifting so you can focus on the important stuff!
    """
    
    def __init__(
        self,
        input_path: str,
        output_path: Optional[str] = None,
        frame_skip: int = 1,
        max_frames: Optional[int] = None,
        output_fps: Optional[float] = None,
        output_size: Optional[Tuple[int, int]] = None
    ):
        """
        Initialize video processor.
        
        Args:
            input_path: Path to input video
            output_path: Path for output video (optional)
            frame_skip: Process every nth frame (1 = all frames)
            max_frames: Maximum frames to process
            output_fps: Output video FPS (defaults to input FPS)
            output_size: Output video size (width, height)
        """
        self.input_path = Path(input_path)
        self.output_path = Path(output_path) if output_path else None
        self.frame_skip = max(1, frame_skip)
        self.max_frames = max_frames
        
        # Initialize video capture
        self.cap = cv2.VideoCapture(str(self.input_path))
        if not self.cap.isOpened():
            raise ValueError(f"💥 Cannot open video: {input_path}")
        
        # Get video info
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        
        fourcc = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])
        
        self.video_info = VideoInfo(width, height, fps, total_frames, duration, codec)
        
        # Output settings
        self.output_fps = output_fps or fps
        self.output_size = output_size or (width, height)
        
        # Video writer (initialized when needed)
        self.writer = None
        
        # Stats tracking
        self.stats = ProcessingStats()
        
        # Track history manager
        self.track_history = TrackHistory()
        
        print(f"🎬 Loaded video: {width}x{height} @ {fps:.1f}fps, {total_frames} frames")

    def _init_video_writer(self, frame_shape: Tuple[int, int, int]) -> None:
        """Initialize video writer for output"""
        if not self.output_path:
            return
        
        # Determine output properties
        height, width = frame_shape[:2]
        if self.output_size:
            width, height = self.output_size
        
        fps = self.output_fps or self.video_info.fps
        
        # Create output directory
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        
        # Video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(self.output_path, fourcc, fps, (width, height))
        
        if not self.writer.isOpened():
            raise ValueError(f"Cannot create video writer: {self.output_path}")
        
        print(f"📝 Output video: {self.output_path} ({width}x{height}, {fps:.1f} FPS)")
    
    def read_frames(self) -> Generator[Tuple[int, np.ndarray], None, None]:
        """Generator that yields frame number and frame data"""
        frame_count = 0
        processed_count = 0
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Skip frames if needed
            if frame_count % self.frame_skip == 0:
                if self.max_frames and processed_count >= self.max_frames:
                    break
                yield processed_count, frame
                processed_count += 1
            
            frame_count += 1

    def process_video(
        self,
        detector,
        tracker: Optional[Any] = None,
        frame_processor: Optional[Callable] = None,
        progress_callback: Optional[Callable] = None,
        save_output: bool = True
    ) -> ProcessingStats:
        """
        Process entire video with detector integration.
        
        Args:
            detector: YOLO detector instance
            frame_processor: Optional custom frame processing function
            progress_callback: Optional progress reporting function
            save_output: Whether to save processed video
            
        Returns:
            Processing statistics
        """
        print(f"🎬 Starting video processing: {self.input_path}")
        
        self.is_processing = True
        self.stats = ProcessingStats()
        self.stats.start_time = time.time()
        
        processing_times = []
        writer_initialized = False
        
        try:
            for frame_num, frame in self.read_frames():
                frame_start = time.time()
                
                # Run detection
                results = detector.detect(frame, save_results=False, show_results=False)
                
                if tracker:
                    # Extract detection data efficiently for tracker
                    if results and results[0]['detections']:
                        detections = results[0]['detections']
                        tracker_input = np.array([[det['bbox'][0], det['bbox'][1], det['bbox'][2], det['bbox'][3], 
                                                   det['confidence'], det['class_id']] for det in detections])
                    else:
                        tracker_input = np.empty((0, 6))
                    # Update tracker 
                    results_tracker = tracker.update(tracker_input)
                    # results format is [[x1, y1, x2, y2, confidence, class_id, track_id], ...]
                
                # Count detections
                frame_detections = sum(len(result['detections']) for result in results)
                self.stats.total_detections += frame_detections
                
                # Custom frame processing
                processed_frame = frame.copy()
                if frame_processor:
                    processed_frame = frame_processor(processed_frame, results, frame_num)
                else:
                    # Default: draw detection boxes
                    processed_frame = self._draw_detections(processed_frame, results)
                
                # Initialize writer on first frame
                if save_output and not writer_initialized and self.output_path:
                    self._init_video_writer(processed_frame.shape)
                    writer_initialized = True
                
                # Write frame
                if self.writer and save_output:
                    # Resize if needed
                    if self.output_size:
                        processed_frame = cv2.resize(processed_frame, self.output_size)
                    self.writer.write(processed_frame)
                
                # Update statistics
                processing_time = time.time() - frame_start
                processing_times.append(processing_time)
                self.stats.frames_processed += 1
                
                # Progress callback
                if progress_callback and self.stats.frames_processed % 10 == 0:
                    progress_callback(self.stats, frame_num, self.video_info.total_frames)
            
            # Final statistics
            self.stats.end_time = time.time()
            if processing_times:
                self.stats.avg_processing_time = sum(processing_times) / len(processing_times)
                self.stats.processing_fps = 1.0 / self.stats.avg_processing_time
            
            print(f"✅ Video processing completed!")
            print(f"   Frames processed: {self.stats.frames_processed}")
            print(f"   Total detections: {self.stats.total_detections}")
            print(f"   Avg processing time: {self.stats.avg_processing_time:.3f}s")
            print(f"   Processing FPS: {self.stats.processing_fps:.1f}")
            
        except Exception as e:
            print(f"💥 Video processing failed: {e}")
            raise
        finally:
            self.is_processing = False
            self.close()
        
        return self.stats
    
    def _draw_detections(self, frame: np.ndarray, results: List[List]) -> np.ndarray:
        """Draw detection boxes and labels on frame from tracker results"""
        if not results or len(results) == 0:
            return frame
        
        for detection in results:
            if len(detection) >= 7:  # Ensure we have all required elements
                x1, y1, x2, y2, confidence, class_id, track_id = detection[:7]
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                
                # Draw bounding box - different colors for different track IDs
                color = (int(track_id * 50) % 255, int(track_id * 80) % 255, int(track_id * 120) % 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw label with track ID
                label = f"ID:{int(track_id)} C:{int(class_id)} {confidence:.2f}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                
                # Label background
                cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                             (x1 + label_size[0], y1), color, -1)
                
                # Label text
                cv2.putText(frame, label, (x1, y1 - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame
    
    def process_realtime_simulation(
        self,
        detector,
        tracker: Optional[Any] = None,
        display: bool = True,
        target_fps: Optional[float] = None
    ) -> ProcessingStats:
        """
        Simulate real-time processing with frame timing control.
        The pressure cooker test for your detector! ⏰
        Now with direction tracking! 🧭
        And class statistics! 📊
        """
        target_fps = target_fps or self.video_info.fps
        frame_interval = 1.0 / target_fps
        
        self.stats = ProcessingStats()
        self.stats.start_time = time.time()
        self.track_history = TrackHistory()  # Reset track history
        
        print(f"🎯 Starting real-time simulation at {target_fps:.1f} FPS")
        print("Press 'q' to quit, 'p' to pause, 'd' to toggle direction display, 's' to toggle stats")
        
        show_directions = True  # Toggle for direction display
        show_class_stats = True  # Toggle for class statistics
        
        try:
            last_frame_time = time.time()
            paused = False
            
            for frame_num, frame in self.read_frames():
                current_time = time.time()
                
                # Handle timing - skip frame if we're running behind
                time_since_last = current_time - last_frame_time
                if time_since_last < frame_interval:
                    # Wait to maintain target FPS
                    sleep_time = frame_interval - time_since_last
                    if sleep_time > 0:
                        time.sleep(sleep_time)
                    current_time = time.time()
                elif time_since_last > frame_interval * 2:
                    # We're running too slow, skip this frame
                    self.stats.frames_skipped += 1
                    last_frame_time = current_time
                    continue
                
                processing_start = time.time()
                
                # Run detection
                results = detector.detect(frame)
                
                # Update tracker if available
                results_tracker = []
                if tracker:
                    # Extract detection data efficiently for tracker
                    if results and results[0]['detections']:
                        detections = results[0]['detections']
                        tracker_input = np.array([[det['bbox'][0], det['bbox'][1], det['bbox'][2], det['bbox'][3], det['confidence'], det['class_id']] 
                                       for det in detections])
                    else:
                        tracker_input = np.empty((0, 6))
                    
                    results_tracker = tracker.update(tracker_input)
                    
                    # Update track history với thông tin từ tracker
                    for track in results_tracker:
                        if len(track) >= 7:
                            x1, y1, x2, y2, confidence, class_id, track_id = track[:7]
                            bbox = [x1, y1, x2, y2]
                            self.track_history.update_track(
                                int(track_id), bbox, confidence, frame_num, current_time, int(class_id)
                            )
                
                processing_time = time.time() - processing_start
                self.stats.frames_processed += 1
                self.stats.total_detections += len(results[0]['detections']) if results and results[0]['detections'] else 0
                current_fps = 1.0 / (time.time() - last_frame_time) if time.time() - last_frame_time > 0 else 0
                
                if display:
                    display_frame = frame.copy()
                    
                    if tracker and len(results_tracker):
                        for track in results_tracker:
                            if len(track) >= 7:
                                x1, y1, x2, y2, confidence, class_id, track_id = track[:7]
                                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                                track_id = int(track_id)
                                class_id = int(class_id)
                                
                                # Draw bounding box với màu khác nhau cho từng class
                                class_color = (
                                    (class_id * 60) % 255,
                                    (class_id * 100) % 255,
                                    (class_id * 140) % 255
                                )
                                cv2.rectangle(display_frame, (x1, y1), (x2, y2), class_color, 2)
                                
                                # Draw track ID, class name và confidence
                                class_name = self.track_history.get_class_name(class_id)
                                label = f"ID:{track_id} {class_name} {confidence:.2f}"
                                cv2.putText(display_frame, label, (x1, y1 - 30),
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, class_color, 2)
                                
                                # Vẽ thông tin hướng di chuyển
                                if show_directions:
                                    display_frame = self.track_history.draw_direction_info(
                                        display_frame, track_id, [x1, y1, x2, y2]
                                    )
                    
                    # Draw detections if no tracker
                    elif results and results[0]['detections']:
                        for det in results[0]['detections']:
                            x1, y1, x2, y2 = map(int, det['bbox'])
                            confidence = det['confidence']
                            class_name = det['class_name']
                            
                            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            label = f"{class_name}: {confidence:.2f}"
                            cv2.putText(display_frame, label, (x1, y1-10), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    # Get track statistics
                    track_stats = self.track_history.get_track_statistics()
                    
                    # Add performance overlay
                    perf_text = [
                        f"FPS: {current_fps:.1f}/{target_fps:.1f}",
                        f"Processed: {self.stats.frames_processed}",
                        f"Dropped: {self.stats.frames_skipped}",
                        f"Detections: {self.stats.total_detections}",
                        f"Proc Time: {processing_time*1000:.1f}ms",
                        f"Total Tracks: {track_stats.total_tracks}",
                        f"Active Tracks: {sum(track_stats.active_tracks_by_class.values())}",
                        f"Directions: {'ON' if show_directions else 'OFF'} (press 'd')",
                        f"Class Stats: {'ON' if show_class_stats else 'OFF'} (press 's')"
                    ]
                    
                    for i, text in enumerate(perf_text):
                        y_pos = 30 + i * 25
                        cv2.putText(display_frame, text, (10, y_pos),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (41, 131, 255), 2)
                    
                    # Draw class statistics overlay
                    if show_class_stats:
                        display_frame = self.track_history.draw_statistics_overlay(
                            display_frame, position=(display_frame.shape[1] - 300, 30)
                        )
                    
                    cv2.imshow('Real-time Traffic Analysis', display_frame)
                    
                    # Handle keyboard input
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('p'):
                        paused = not paused
                        print("⏸️ Paused" if paused else "▶️ Resumed")
                    elif key == ord('d'):
                        show_directions = not show_directions
                        print(f"🧭 Direction display: {'ON' if show_directions else 'OFF'}")
                    elif key == ord('s'):
                        show_class_stats = not show_class_stats
                        print(f"📊 Class statistics: {'ON' if show_class_stats else 'OFF'}")
                    
                    while paused:
                        key = cv2.waitKey(100) & 0xFF
                        if key == ord('p'):
                            paused = False
                            print("▶️ Resumed")
                        elif key == ord('q'):
                            return self.stats
                        elif key == ord('d'):
                            show_directions = not show_directions
                            print(f"🧭 Direction display: {'ON' if show_directions else 'OFF'}")
                        elif key == ord('s'):
                            show_class_stats = not show_class_stats
                            print(f"📊 Class statistics: {'ON' if show_class_stats else 'OFF'}")
                
                # Cleanup old tracks periodically
                if frame_num % 60 == 0:  # Every 60 frames
                    self.track_history.cleanup_old_tracks(frame_num)
                
                last_frame_time = current_time
                
        finally:
            if display:
                cv2.destroyAllWindows()
        
        self.stats.end_time = time.time()
        success_rate = (1 - self.stats.frames_skipped / max(1, self.stats.frames_processed)) * 100
        
        # Print final statistics including class breakdown
        print(f"📊 Real-time simulation results:")
        print(f"   Success rate: {success_rate:.1f}%")
        print(f"   Frames dropped: {self.stats.frames_skipped}")
        
        final_stats = self.track_history.get_track_statistics()
        print(f"   Final track statistics:")
        for class_id, count in final_stats.active_tracks_by_class.items():
            if count > 0:
                class_name = self.track_history.get_class_name(class_id)
                print(f"     {class_name}: {count} tracks")
        
        return self.stats
    
    def extract_frames(
        self,
        output_dir: str,
        interval: int = 30,
        format: str = 'jpg'
    ) -> List[str]:
        """Extract frames from video at specified intervals"""
        os.makedirs(output_dir, exist_ok=True)
        extracted_files = []
        
        print(f"📸 Extracting frames every {interval} frames to {output_dir}")
        
        for frame_num, frame in self.read_frames():
            if frame_num % interval == 0:
                filename = f"frame_{frame_num:06d}.{format}"
                filepath = os.path.join(output_dir, filename)
                cv2.imwrite(filepath, frame)
                extracted_files.append(filepath)
        
        print(f"✅ Extracted {len(extracted_files)} frames")
        return extracted_files
    
    def get_frame_at_time(self, timestamp: float) -> Optional[np.ndarray]:
        """Get frame at specific timestamp (seconds)"""
        if not self.cap:
            return None
        
        frame_number = int(timestamp * self.video_info.fps)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        
        ret, frame = self.cap.read()
        return frame if ret else None
    
    def get_video_info(self) -> VideoInfo:
        """Get video information"""
        return self.video_info
    
    def close(self) -> None:
        """Clean up resources"""
        if self.cap:
            self.cap.release()
        if self.writer:
            self.writer.release()
        cv2.destroyAllWindows()
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.close()


# Convenience functions for quick usage

def process_video_with_detector(
    input_path: str,
    detector,
    output_path: Optional[str] = None,
    **kwargs
) -> ProcessingStats:
    """
    Quick video processing with detector.
    One-liner for the impatient! 🚀
    """
    with VideoProcessor(input_path, output_path, **kwargs) as processor:
        return processor.process_video(detector, save_output=output_path is not None)


def simulate_realtime_processing(
    input_path: str,
    detector,
    tracker: Optional[Any] = None,
    target_fps: Optional[float] = None,
    display: bool = True
) -> ProcessingStats:
    """
    Quick real-time simulation.
    See if your detector can handle the pressure! ⏰
    """
    with VideoProcessor(input_path) as processor:
        return processor.process_realtime_simulation(detector, tracker, display, target_fps)


def extract_video_frames(
    input_path: str,
    output_dir: str,
    interval: int = 30,
    max_frames: Optional[int] = None
) -> List[str]:
    """
    Extract frames from video.
    For when you need those money shots! 📸
    """
    with VideoProcessor(input_path, max_frames=max_frames) as processor:
        return processor.extract_frames(output_dir, interval)
