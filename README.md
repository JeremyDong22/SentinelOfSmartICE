# SentinelOfSmartICE

Face tracking and recognition system for SmartICE restaurant surveillance cameras.

## Features

- Real-time face detection and tracking from RTSP IP cameras
- Web-based monitoring interface
- Support for multiple camera streams
- OpenCV Cascade face detection
- Flask web server for live streaming

## Project Structure

```
SentinelOfSmartICE/
├── models/
│   ├── face_tracking_stable.py   # Main stable face tracking system
│   ├── face_tracking_real.py     # Advanced face tracking with Buffalo_L models
│   ├── camera_test_simple.py     # Simple camera stream test
│   └── config.yaml               # Model configuration
├── camera_view.py                # Camera configuration and viewer
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/[your-username]/SentinelOfSmartICE.git
cd SentinelOfSmartICE
```

2. Create virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Configuration

The system is configured to work with RTSP IP cameras. Camera URLs are defined in the scripts:
- Camera 2: `rtsp://admin:a12345678@202.168.40.24:554/Streaming/Channels/101`

## Usage

### Run the stable face tracking system (Camera 2 only):
```bash
cd models
python3 face_tracking_stable.py
```
Then open http://localhost:7777 in your browser.

### Test camera connections:
```bash
cd models
python3 camera_test_simple.py
```
Open http://localhost:8888 to view camera streams.

## Requirements

- Python 3.8+
- OpenCV with RTSP support
- Flask for web interface
- NumPy for image processing

## License

Proprietary - SmartICE Restaurant