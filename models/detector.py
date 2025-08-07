import torch
from ultralytics import YOLO, YOLOWorld
from typing import Optional, Union, List, Dict, Any
import numpy as np
from enum import Enum


class YOLODetector:
    """
    Flexible YOLO detector supporting both regular YOLO and YOLO-World models.
    Because why limit yourself to just one flavor when you can have the whole menu?
    """
    
    def __init__(
        self, 
        model_name: str = "yolov8n.pt",
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        confidence_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        custom_classes: Optional[List[str]] = None
    ):
        """
        Initialize the detector with specified model type and configuration.
        
        Args:
            model_type: Type of YOLO model (YOLO or YOLO_WORLD)
            model_path: Path to model weights or model name
            device: Device to run inference on ('cpu', 'cuda', etc.)
            confidence_threshold: Minimum confidence for detections
            iou_threshold: IoU threshold for NMS
            custom_classes: Custom class names for YOLO-World
        """
        self.model_name = model_name
        self.model_type = 'yolo_world' if 'world' in model_name.lower() else 'yolo'
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.custom_classes = custom_classes
        
        # Auto-detect device if not specified
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize the model
        self.model = self._init_model(model_path)
        
        print(f"🚀 Detector initialized with {model_name} on {self.device}")
    
    def _init_model(self, model_path: Optional[str]) -> YOLO:
        """
        Initialize the appropriate YOLO model based on type.
        
        Args:
            model_path: Path to model or model identifier
            
        Returns:
            Initialized YOLO model
        """
        #check type of model to initialize
        if self.model_type == 'yolo_world':
            return self._init_yolo_world_model(model_path)
        else:
            return self._init_yolo_model(model_path)
    
    def _init_yolo_model(self, model_path: Optional[str]) -> YOLO:
        """Initialize regular YOLO model"""
        # Use model_name if model_path not specified
        model_path = model_path or self.model_name
        
        try:
            model = YOLO(model_path)
            model.to(self.device)
            return model
        except Exception as e:
            print(f"⚠️ Failed to load YOLO model: {e}")
            print("📥 Falling back to YOLOv8n...")
            model = YOLO("yolov8n.pt")
            model.to(self.device)
            return model
    
    def _init_yolo_world_model(self, model_path: Optional[str]) -> YOLO:
        """Initialize YOLO-World model"""
        # Use model_name if model_path not specified  
        model_path = model_path or self.model_name
        
        try:
            model = YOLO(model_path)
            model.to(self.device)
            
            # Set custom classes if provided
            if self.custom_classes:
                model.set_classes(self.custom_classes)
                print(f"🎯 Custom classes set: {self.custom_classes}")
            
            return model
        except Exception as e:
            print(f"⚠️ Failed to load YOLO-World model: {e}")
            raise RuntimeError(f"YOLO-World initialization failed: {e}")
    
    def detect(
        self, 
        source: Union[str, np.ndarray, List],
        save_results: bool = False,
        show_results: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Perform object detection on the input source.
        
        Args:
            source: Input image(s) - path, numpy array, or list
            save_results: Whether to save detection results
            show_results: Whether to display results
            
        Returns:
            List of detection results
        """
        try:
            results = self.model(
                source,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                device=self.device,
                save=save_results,
                show=show_results,
                verbose=False
            )
            
            return self._process_results(results)
            
        except Exception as e:
            print(f"💥 Detection failed: {e}")
            return []
    
    def _process_results(self, results) -> List[Dict[str, Any]]:
        """Process and format detection results"""
        processed_results = []
        
        for result in results:
            if result.boxes is not None:
                boxes = result.boxes
                detections = []
                
                for i in range(len(boxes)):
                    detection = {
                        'bbox': boxes.xyxy[i].cpu().numpy().tolist(),
                        'confidence': float(boxes.conf[i].cpu().numpy()),
                        'class_id': int(boxes.cls[i].cpu().numpy()),
                        'class_name': result.names[int(boxes.cls[i])]
                    }
                    detections.append(detection)
                
                processed_results.append({
                    'image_path': result.path if hasattr(result, 'path') else None,
                    'detections': detections,
                    'image_shape': result.orig_shape
                })
        
        return processed_results
    
    def update_classes(self, new_classes: List[str]) -> None:
        """
        Update custom classes for YOLO-World model.
        Regular YOLO models will just smile and nod.
        """
        if self.model_type == 'yolo_world':
            self.custom_classes = new_classes
            self.model.set_classes(new_classes)
            print(f"🔄 Classes updated: {new_classes}")
        else:
            print("🤷 Regular YOLO doesn't support dynamic class updates")
    
    def update_parameters(self, **kwargs) -> None:
        """
        Update detection parameters dynamically.
        Because who doesn't love a good parameter party? 🎉
        
        Args:
            confidence_threshold: New confidence threshold (0.0-1.0)
            iou_threshold: New IoU threshold (0.0-1.0)
            custom_classes: New custom classes for YOLO-World
        """
        updated = []
        
        if 'confidence_threshold' in kwargs:
            self.confidence_threshold = max(0.0, min(1.0, kwargs['confidence_threshold']))
            updated.append(f"confidence: {self.confidence_threshold}")
        
        if 'iou_threshold' in kwargs:
            self.iou_threshold = max(0.0, min(1.0, kwargs['iou_threshold']))
            updated.append(f"IoU: {self.iou_threshold}")
        
        if 'custom_classes' in kwargs and self.model_type == 'yolo_world':
            self.custom_classes = kwargs['custom_classes']
            self.model.set_classes(self.custom_classes)
            updated.append(f"classes: {self.custom_classes}")
        
        if updated:
            print(f"🔧 Parameters updated: {', '.join(updated)}")
        else:
            print("🤷 No valid parameters to update")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current model"""
        return {
            'model_type': self.model_type,
            'device': self.device,
            'confidence_threshold': self.confidence_threshold,
            'iou_threshold': self.iou_threshold,
            'custom_classes': self.custom_classes,
            'model_loaded': self.model is not None
        }

# Convenience factory functions because life's too short for verbose initialization

def create_yolo_detector(
    model_name: str = "yolov8n.pt",
    model_path: str = "yolov8n.pt",
    device: Optional[str] = None,
    **kwargs
) -> YOLODetector:
    """Create a regular YOLO detector"""
    return YOLODetector(
        model_name=model_name,
        model_path=model_path,
        device=device,
        **kwargs
    )

def create_yolo_world_detector(
    model_name: str = "yolov8s-world.pt",
    model_path: Optional[str] = None,
    custom_classes: Optional[List[str]] = None,
    device: Optional[str] = None,
    **kwargs
) -> YOLODetector:
    """Create a YOLO-World detector"""
    return YOLODetector(
        model_name=model_name,
        model_path=model_path,
        custom_classes=custom_classes,
        device=device,
        **kwargs
    )
