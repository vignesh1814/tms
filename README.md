# Smart Traffic System

A computer vision-based traffic management system using YOLOv8 for vehicle detection and lane detection.

## Features

- Real-time vehicle detection using YOLOv8n model
- Lane detection and tracking
- Traffic video analysis
- Vision-only processing pipeline

## Project Structure

```
smart_traffic_system/
├── vision_only.py          # Main vision processing script
├── yolov8n.pt             # YOLOv8 nano model weights
├── data/                  # Data directory
│   └── yolov8n.pt        # Additional model weights
├── detectlane/            # Lane detection module
└── README.md
```

## Requirements

- Python 3.x
- YOLOv8
- OpenCV
- NumPy

## Setup

1. Clone the repository:
```bash
git clone https://github.com/vignesh1814/tms.git
cd tms
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Place your traffic video in the `data/` directory

## Usage

Run the vision processing pipeline:
```bash
python vision_only.py
```

## Model

Uses YOLOv8 Nano (yolov8n.pt) for efficient real-time object detection and vehicle tracking.

## License

MIT License

## Author

vignesh1814
