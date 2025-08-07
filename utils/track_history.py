import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict, deque, Counter
import math

@dataclass
class TrackPoint:
    """Thông tin một điểm trong quỹ đạo của track"""
    x: float
    y: float
    timestamp: float
    frame_num: int
    confidence: float
    class_id: int  # Thêm class_id vào TrackPoint

@dataclass
class DirectionInfo:
    """Thông tin hướng di chuyển"""
    angle_degrees: float  # Góc theo độ (0-360)
    speed_pixels_per_frame: float  # Tốc độ pixel/frame
    direction_text: str  # Văn bản mô tả hướng (N, NE, E, SE, S, SW, W, NW)
    is_stationary: bool  # Có đứng yên không

@dataclass
class TrackStats:
    """Thống kê track theo class"""
    total_tracks: int = 0
    active_tracks_by_class: Dict[int, int] = None
    class_names: Dict[int, str] = None
    
    def __post_init__(self):
        if self.active_tracks_by_class is None:
            self.active_tracks_by_class = defaultdict(int)
        if self.class_names is None:
            self.class_names = {
                0: "person", 1: "car", 2: "bus", 3: "truck",
            }

class TrackHistory:
    """
    Quản lý lịch sử tracking và tính toán hướng di chuyển.
    Bộ nhớ của hệ thống - nhớ mọi bước đi! 🧠
    Now with class statistics! 📊
    """
    
    def __init__(self, max_history_length: int = 30, min_points_for_direction: int = 3):
        self.max_history_length = max_history_length
        self.min_points_for_direction = min_points_for_direction
        self.track_histories: Dict[int, deque] = defaultdict(lambda: deque(maxlen=max_history_length))
        self.direction_cache: Dict[int, DirectionInfo] = {}
        self.track_classes: Dict[int, int] = {}  # track_id -> class_id mapping
        self.stats = TrackStats()
        
    def update_track(self, track_id: int, bbox: List[float], confidence: float, 
                    frame_num: int, timestamp: float, class_id: int = 0) -> None:
        """Cập nhật thông tin track mới"""
        # Tính center point của bounding box
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        
        # Lưu class_id cho track
        self.track_classes[track_id] = class_id
        
        # Thêm point mới vào lịch sử
        point = TrackPoint(center_x, center_y, timestamp, frame_num, confidence, class_id)
        self.track_histories[track_id].append(point)
        
        # Cập nhật thông tin hướng
        self._calculate_direction(track_id)
        
        # Cập nhật thống kê
        self._update_statistics()
    
    def _calculate_direction(self, track_id: int) -> Optional[DirectionInfo]:
        """Tính toán hướng di chuyển cho track"""
        history = self.track_histories[track_id]
        
        if len(history) < self.min_points_for_direction:
            return None
        
        # Lấy điểm đầu và cuối để tính vector chính
        start_point = history[0]
        end_point = history[-1]
        
        # Tính vector di chuyển
        dx = end_point.x - start_point.x
        dy = end_point.y - start_point.y
        
        # Tính khoảng cách và tốc độ
        distance = math.sqrt(dx**2 + dy**2)
        frames_diff = end_point.frame_num - start_point.frame_num
        speed = distance / max(1, frames_diff)
        
        # Kiểm tra có đứng yên không (threshold có thể điều chỉnh)
        is_stationary = speed < 0.2
        
        if is_stationary:
            direction_info = DirectionInfo(0, 0, "STATIONARY", True)
        else:
            # Tính góc (0 = hướng bắc, tăng theo chiều kim đồng hồ)
            angle_rad = math.atan2(dx, -dy)  # -dy vì trục Y bị đảo ngược
            angle_deg = math.degrees(angle_rad)
            if angle_deg < 0:
                angle_deg += 360
            
            # Chuyển đổi góc thành text mô tả
            direction_text = self._angle_to_direction_text(angle_deg)
            
            direction_info = DirectionInfo(angle_deg, speed, direction_text, False)
        
        # Cache kết quả
        self.direction_cache[track_id] = direction_info
        return direction_info
    
    def _angle_to_direction_text(self, angle: float) -> str:
        """Chuyển đổi góc thành text mô tả hướng"""
        directions = [
            (0, "N"), (45, "NE"), (90, "E"), (135, "SE"),
            (180, "S"), (225, "SW"), (270, "W"), (315, "NW"), (360, "N")
        ]
        
        for i in range(len(directions) - 1):
            start_angle, start_dir = directions[i]
            end_angle, _ = directions[i + 1]
            
            mid_angle = (start_angle + end_angle) / 2
            if angle <= mid_angle:
                return start_dir
        
        return "N"  # Default
    
    def _update_statistics(self) -> None:
        """Cập nhật thống kê tracks theo class"""
        # Reset counters
        self.stats.active_tracks_by_class.clear()
        
        # Đếm active tracks theo class
        for track_id, class_id in self.track_classes.items():
            if track_id in self.track_histories and self.track_histories[track_id]:
                self.stats.active_tracks_by_class[class_id] += 1
        
        self.stats.total_tracks = len(self.track_classes)
    
    def get_track_statistics(self) -> TrackStats:
        """Lấy thống kê hiện tại"""
        return self.stats
    
    def get_class_name(self, class_id: int) -> str:
        """Lấy tên class từ ID"""
        return self.stats.class_names.get(class_id, f"class_{class_id}")
    
    def get_direction_info(self, track_id: int) -> Optional[DirectionInfo]:
        """Lấy thông tin hướng di chuyển của track"""
        return self.direction_cache.get(track_id)
    
    def get_track_trail(self, track_id: int, max_points: int = 10) -> List[Tuple[int, int]]:
        """Lấy quỹ đạo di chuyển gần đây của track"""
        history = self.track_histories[track_id]
        if not history:
            return []
        
        # Lấy các điểm gần đây nhất
        recent_points = list(history)[-max_points:]
        return [(int(p.x), int(p.y)) for p in recent_points]
    
    def cleanup_old_tracks(self, current_frame: int, max_age: int = 60) -> None:
        """Dọn dẹp các track cũ không còn xuất hiện"""
        tracks_to_remove = []
        
        for track_id, history in self.track_histories.items():
            if history and (current_frame - history[-1].frame_num) > max_age:
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.track_histories[track_id]
            if track_id in self.direction_cache:
                del self.direction_cache[track_id]
            if track_id in self.track_classes:
                del self.track_classes[track_id]
        
        # Cập nhật lại thống kê sau khi cleanup
        self._update_statistics()
    
    def draw_direction_info(self, frame: np.ndarray, track_id: int, bbox: List[float]) -> np.ndarray:
        """Vẽ thông tin hướng di chuyển lên frame"""
        direction_info = self.get_direction_info(track_id)
        if not direction_info:
            return frame
        
        x1, y1, x2, y2 = map(int, bbox)
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        
        # Màu sắc khác nhau cho các trạng thái
        if direction_info.is_stationary:
            color = (0, 0, 255)  # Đỏ cho đứng yên
            arrow_length = 0
        else:
            color = (0, 255, 0)  # Xanh lá cho di chuyển
            arrow_length = min(50, int(direction_info.speed_pixels_per_frame * 10))
        
        # Vẽ mũi tên hướng di chuyển
        if arrow_length > 0:
            angle_rad = math.radians(direction_info.angle_degrees)
            end_x = int(center_x + arrow_length * math.sin(angle_rad))
            end_y = int(center_y - arrow_length * math.cos(angle_rad))
            
            # Vẽ mũi tên
            cv2.arrowedLine(frame, (center_x, center_y), (end_x, end_y), color, 3, tipLength=0.3)
        
        # Vẽ quỹ đạo (trail)
        trail = self.get_track_trail(track_id, 8)
        if len(trail) > 1:
            for i in range(1, len(trail)):
                # Độ mờ dần theo thời gian
                alpha = (i / len(trail)) * 0.7
                trail_color = tuple(int(c * alpha) for c in color)
                cv2.line(frame, trail[i-1], trail[i], trail_color, 2)
        
        # Vẽ thông tin text
        info_text = f"{direction_info.direction_text}"
        if not direction_info.is_stationary:
            info_text += f" {direction_info.speed_pixels_per_frame:.1f}px/f"
        
        # Background cho text
        text_size = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        text_bg_pt1 = (center_x - text_size[0]//2 - 5, center_y + 25)
        text_bg_pt2 = (center_x + text_size[0]//2 + 5, center_y + 25 + text_size[1] + 10)
        cv2.rectangle(frame, text_bg_pt1, text_bg_pt2, (0, 0, 0), -1)
        
        # Text
        cv2.putText(frame, info_text, (center_x - text_size[0]//2, center_y + 45),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return frame
    
    def draw_statistics_overlay(self, frame: np.ndarray, position: Tuple[int, int] = (10, 200)) -> np.ndarray:
        """Vẽ thống kê tracks theo class lên frame"""
        x_start, y_start = position
        
        # Title
        cv2.putText(frame, "ACTIVE TRACKS BY CLASS:", (x_start, y_start),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        y_offset = y_start + 30
        
        # Hiển thị từng class có tracks
        sorted_classes = sorted(self.stats.active_tracks_by_class.items())
        for class_id, count in sorted_classes:
            if count > 0:  # Chỉ hiển thị class có tracks
                class_name = self.get_class_name(class_id)
                text = f"{class_name}: {count}"
                
                # Màu sắc khác nhau cho từng class
                color = (
                    (class_id * 60) % 255,
                    (class_id * 100) % 255,
                    (class_id * 140) % 255
                )
                
                cv2.putText(frame, text, (x_start + 10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                y_offset += 25
        
        # Total tracks
        total_active = sum(self.stats.active_tracks_by_class.values())
        cv2.putText(frame, f"Total Active: {total_active}", 
                   (x_start + 10, y_offset + 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
