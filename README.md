# 🚦 Traffic Analysis System

Hệ thống phân tích giao thông thông minh sử dụng AI để phát hiện và theo dõi các phương tiện di chuyển trong video traffic. Powered by YOLO và các thuật toán tracking tiên tiến!

## ✨ Tính năng chính

- 🤖 **Phát hiện đa loại phương tiện**: Xe hơi, xe tải, xe buýt, người đi bộ
- 🎯 **Tracking thông minh**: Hỗ trợ SORT và ByteTrack algorithms  
- 🌍 **YOLO-World support**: Tùy chỉnh class detection với prompts
- ⚡ **Real-time processing**: Mô phỏng xử lý thời gian thực
- 📊 **Thống kê chi tiết**: FPS, số lượng phát hiện, thời gian xử lý
- 🎬 **Video output**: Xuất video với bounding boxes và tracking IDs
- 🔧 **Cấu hình linh hoạt**: Confidence, IoU threshold, frame skip...

## 🛠️ Cài đặt

### Yêu cầu hệ thống
- Python 3.8+
- CUDA-compatible GPU (tùy chọn, nhưng được khuyến nghị)
- video files để test

### Bước 1: Clone repository
```bash
git clone <repository-url>
cd traffic_analysis
```

### Bước 2: Cài đặt dependencies
```bash
pip install -r requirements.txt
```

### Bước 3: Download pre-trained models
Project đã bao gồm sẵn các model weights trong thư mục `weights/`:
- `multiple_vehicle_v8s.pt`: Model chuyên biệt cho phương tiện
- `yolov8s-worldv2.pt`: YOLO-World model cho custom classes

## 🚀 Sử dụng

### Cách sử dụng cơ bản

```bash
#chạy realtime analysis
python main.py -i data\Road_1.mp4 -o output/test.mp4 -m yolov8s-worldv2 -w  weights\yolov8s-worldv2.pt --fps 30 --tracker sort --realtime
```

### Các tham số command line

| Tham số | Viết tắt | Mô tả | Mặc định |
|---------|----------|-------|----------|
| `--input` | `-i` | Đường dẫn video đầu vào (bắt buộc) | - |
| `--output` | `-o` | Đường dẫn video đầu ra | None |
| `--model` | `-m` | Tên/đường dẫn model YOLO | `yolov8n.pt` |
| `--weights` | `-w` | Đường dẫn weights tùy chỉnh | None |
| `--confidence` | `-c` | Ngưỡng confidence | `0.5` |
| `--iou` | `-iou` | Ngưỡng IoU cho NMS | `0.45` |
| `--realtime` | `-rt` | Mô phỏng xử lý real-time | False |
| `--fps` | - | FPS target cho real-time | Auto |
| `--no-display` | - | Tắt cửa sổ hiển thị | False |
| `--frame-skip` | - | Xử lý mỗi n frame | `1` |
| `--max-frames` | - | Giới hạn số frame xử lý | None |
| `--tracker` | - | Thuật toán tracking | `sort` |

## 📁 Cấu trúc thư mục

```
traffic_analysis/
├── main.py                    # Entry point chính
├── requirements.txt           # Dependencies
├── README.md                 # Tài liệu này
├── test_detector.py          # Test scripts
├── data/                     # Video test data
│   ├── Road_1.mp4
│   ├── Road_2.mp4
│   └── Road_3.mp4
├── models/                   # AI Models
│   ├── detector.py          # YOLO detector implementation
│   └── tracker/             # Object tracking
│       ├── tracker.py       # Tracker factory
│       ├── bytetrack/       # ByteTrack implementation
│       └── sort/            # SORT tracker
├── utils/                   # Utilities
│   ├── video_processor.py  # Video I/O và processing
│   └── track_history.py    # Track history management
├── weights/                 # Pre-trained models
│   ├── multiple_vehicle_v8s.pt
│   └── yolov8s-worldv2.pt
└── output/                  # Kết quả đầu ra
```

## 🧪 Testing

Chạy test để kiểm tra detector:
```bash
python test_detector.py
```

## 🔧 Cấu hình nâng cao

### Custom Classes cho YOLO-World
Trong file `main.py`, bạn có thể tùy chỉnh `custom_prompts`:
```python
custom_prompts = ['person', 'car', 'truck', 'bus', 'motorcycle', 'bicycle']
```

### Tracker Configuration
- **SORT**: Đơn giản, nhanh, phù hợp real-time
- **ByteTrack**: Chính xác hơn, xử lý occlusion tốt
`

## 📊 Kết quả và Metrics

Hệ thống cung cấp các thống kê chi tiết:
- **Frames processed**: Số frame đã xử lý
- **Total detections**: Tổng số object được phát hiện
- **Processing FPS**: Tốc độ xử lý thực tế
- **Average processing time**: Thời gian xử lý trung bình mỗi frame

