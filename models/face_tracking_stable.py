#!/usr/bin/env python3
"""
Stable Face Tracking System with RTSP Camera 2 Only
Version 5.0 - 2025-09-18
Modified to only use Camera 2 (Media Presentation)
"""

from flask import Flask, Response, jsonify, render_template_string
import cv2
import numpy as np
import threading
import time
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# ============================================
# Simple Face Detection (Using OpenCV Cascade)
# ============================================

class SimpleFaceDetector:
    """Simple face detector using OpenCV Haar Cascade"""

    def __init__(self):
        # Use OpenCV's built-in face detector
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        logger.info("✅ Face detector initialized (OpenCV Cascade)")

    def detect(self, frame):
        """Detect faces in frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        detections = []
        for (x, y, w, h) in faces:
            detections.append({
                'bbox': [x, y, x+w, y+h],
                'score': 0.95  # Fixed confidence
            })

        return detections

# ============================================
# Camera Stream Handler
# ============================================

class RTSPCamera:
    """Handle RTSP camera stream with face detection"""

    def __init__(self, url, name, detector):
        self.url = url
        self.name = name
        self.detector = detector
        self.frame = None
        self.processed_frame = None
        self.is_running = False
        self.lock = threading.Lock()
        self.stats = {
            'fps': 0,
            'faces': 0,
            'status': 'connecting'
        }
        self.frame_count = 0
        self.fps_time = time.time()

    def start(self):
        """Start camera capture"""
        self.is_running = True
        self.thread = threading.Thread(target=self._capture_loop)
        self.thread.daemon = True
        self.thread.start()
        logger.info(f"📷 Starting {self.name}...")

    def _capture_loop(self):
        """Main capture and processing loop"""
        cap = cv2.VideoCapture(self.url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Wait for connection
        timeout = 10
        start = time.time()
        while not cap.isOpened() and time.time() - start < timeout:
            time.sleep(0.1)

        if not cap.isOpened():
            logger.error(f"❌ Failed to open {self.name}")
            self.stats['status'] = 'failed'
            return

        logger.info(f"✅ {self.name} connected!")
        self.stats['status'] = 'connected'

        while self.is_running:
            try:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.1)
                    continue

                # Process frame
                processed = self._process_frame(frame)

                # Store frames
                with self.lock:
                    self.frame = frame
                    self.processed_frame = processed

                # Update FPS
                self.frame_count += 1
                current = time.time()
                if current - self.fps_time >= 1.0:
                    self.stats['fps'] = round(self.frame_count / (current - self.fps_time), 1)
                    self.frame_count = 0
                    self.fps_time = current

            except Exception as e:
                logger.error(f"Error in {self.name}: {e}")
                time.sleep(0.1)

        cap.release()

    def _process_frame(self, frame):
        """Process frame with face detection"""
        try:
            # Detect faces
            detections = self.detector.detect(frame)
            self.stats['faces'] = len(detections)

            # Draw on frame
            processed = frame.copy()
            for det in detections:
                x1, y1, x2, y2 = det['bbox']
                cv2.rectangle(processed, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(processed, f"Face", (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Add camera info
            cv2.putText(processed, f"{self.name} | FPS: {self.stats['fps']} | Faces: {self.stats['faces']}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Add timestamp
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(processed, timestamp, (10, frame.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            return processed

        except Exception as e:
            logger.error(f"Processing error in {self.name}: {e}")
            return frame

    def get_frame(self):
        """Get current processed frame"""
        with self.lock:
            if self.processed_frame is not None:
                return self.processed_frame.copy()
            elif self.frame is not None:
                return self.frame.copy()
            else:
                # Return placeholder
                placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(placeholder, f"Waiting for {self.name}...",
                          (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (128, 128, 128), 2)
                return placeholder

    def get_stats(self):
        """Get camera statistics"""
        return self.stats.copy()

    def stop(self):
        """Stop camera"""
        self.is_running = False

# ============================================
# Initialize System
# ============================================

# Camera configurations - Only Camera 2 active
CAMERAS = {
    'camera2': {
        'url': 'rtsp://admin:a12345678@202.168.40.24:554/Streaming/Channels/101',
        'name': 'Camera 2 - Media Presentation'
    }
}

# Initialize detector
detector = SimpleFaceDetector()

# Initialize cameras
cameras = {}
for cam_id, config in CAMERAS.items():
    cameras[cam_id] = RTSPCamera(config['url'], config['name'], detector)
    cameras[cam_id].start()

# ============================================
# Web Interface
# ============================================

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Face Tracking System - Stable Version</title>
    <style>
        body {
            margin: 0;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            font-family: Arial, sans-serif;
            color: white;
        }

        h1 {
            text-align: center;
            margin-bottom: 30px;
        }

        .status {
            text-align: center;
            margin-bottom: 20px;
        }

        .status-badge {
            display: inline-block;
            padding: 8px 16px;
            background: #00ff88;
            color: #000;
            border-radius: 20px;
            font-weight: bold;
            margin: 0 5px;
        }

        .camera-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
            gap: 20px;
            margin-bottom: 20px;
        }

        .camera-card {
            background: white;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        }

        .camera-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px;
            font-weight: bold;
            display: flex;
            justify-content: space-between;
        }

        .camera-stats {
            font-size: 0.9em;
        }

        .camera-feed img {
            width: 100%;
            height: auto;
            display: block;
        }

        .stats-panel {
            background: white;
            color: #333;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        }

        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }

        .stat-item {
            text-align: center;
        }

        .stat-value {
            font-size: 2em;
            font-weight: bold;
            color: #667eea;
        }

        .stat-label {
            color: #666;
            margin-top: 5px;
        }
    </style>
</head>
<body>
    <h1>🎯 Face Tracking System - Stable Version</h1>

    <div class="status">
        <span class="status-badge">OpenCV Cascade Detector</span>
        <span class="status-badge" id="system-status">Running</span>
    </div>

    <div class="camera-grid">
        <div class="camera-card">
            <div class="camera-header">
                <span>Camera 2 - Media Presentation</span>
                <span class="camera-stats">
                    FPS: <span id="cam2-fps">0</span> |
                    Faces: <span id="cam2-faces">0</span>
                </span>
            </div>
            <div class="camera-feed">
                <img src="/video/camera2" alt="Camera 2">
            </div>
        </div>
    </div>

    <div class="stats-panel">
        <h3>System Statistics</h3>
        <div class="stats-grid">
            <div class="stat-item">
                <div class="stat-value" id="total-fps">0</div>
                <div class="stat-label">Average FPS</div>
            </div>
            <div class="stat-item">
                <div class="stat-value" id="total-faces">0</div>
                <div class="stat-label">Total Faces</div>
            </div>
            <div class="stat-item">
                <div class="stat-value" id="active-cameras">0</div>
                <div class="stat-label">Active Cameras</div>
            </div>
        </div>
    </div>

    <script>
        function updateStats() {
            fetch('/stats')
            .then(response => response.json())
            .then(data => {
                // Update camera 2 stats only
                const cam2 = data['camera2'];
                if (cam2) {
                    document.getElementById('cam2-fps').textContent = cam2.fps;
                    document.getElementById('cam2-faces').textContent = cam2.faces;

                    // Update global stats
                    document.getElementById('total-fps').textContent = cam2.fps;
                    document.getElementById('total-faces').textContent = cam2.faces;
                    document.getElementById('active-cameras').textContent = cam2.status === 'connected' ? 1 : 0;
                }
            })
            .catch(error => console.error('Error:', error));
        }

        // Update every second
        setInterval(updateStats, 1000);
        updateStats();
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return HTML_TEMPLATE

@app.route('/video/<cam_id>')
def video_feed(cam_id):
    """Video streaming route"""
    def generate():
        camera = cameras.get(cam_id)
        if not camera:
            return

        while True:
            frame = camera.get_frame()
            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.033)  # ~30 FPS

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stats')
def get_stats():
    """Get camera statistics"""
    stats = {}
    for cam_id, camera in cameras.items():
        stats[cam_id] = camera.get_stats()
    return jsonify(stats)

# ============================================
# Main Entry Point
# ============================================

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🎯 Face Tracking System - Stable Version")
    print("📷 Using OpenCV Cascade Detector")
    print("🌐 Open: http://localhost:7777")
    print("="*60 + "\n")

    try:
        app.run(host='0.0.0.0', port=7777, debug=False)
    finally:
        for camera in cameras.values():
            camera.stop()
        print("\n✨ System stopped")