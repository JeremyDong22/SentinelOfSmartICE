#!/usr/bin/env python3
"""
Real Face Tracking UI with Buffalo_L Models Integration
Version 3.0 - 2025-09-18
Combines real SCRFD/Buffalo_L models with web interface
"""

from flask import Flask, render_template, jsonify, Response, request
import cv2
import numpy as np
import json
import time
import threading
from pathlib import Path
import logging
from datetime import datetime

# Import our real face tracking system
from face_tracking_real import FaceTrackingSystem, SCRFDDetector, BuffaloRecognizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# ============================================
# Camera Management with Real Models
# ============================================

class CameraStreamWithTracking:
    """Camera stream with integrated face tracking"""

    def __init__(self, camera_id, name, tracking_system):
        self.camera_id = camera_id
        self.name = name
        self.tracking_system = tracking_system
        self.cap = None
        self.frame = None
        self.is_running = False
        self.lock = threading.Lock()
        self.fps = 0
        self.frame_count = 0
        self.fps_start_time = time.time()
        self.stats = {
            'faces_detected': 0,
            'unique_persons': 0,
            'avg_quality': 0,
            'model_status': 'Real'
        }

    def start(self):
        """Start camera capture"""
        if self.is_running:
            return

        # Set up video capture with RTSP-friendly settings
        self.cap = cv2.VideoCapture(self.camera_id)

        # Set buffer size to reduce latency for RTSP streams
        if 'rtsp://' in str(self.camera_id):
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            # Give RTSP streams more time to connect
            timeout = 5
            start_time = time.time()
            while not self.cap.isOpened() and time.time() - start_time < timeout:
                time.sleep(0.1)

        if not self.cap.isOpened():
            logger.error(f"Failed to open camera: {self.name}")
            return False

        self.is_running = True
        self.thread = threading.Thread(target=self._capture_loop)
        self.thread.daemon = True
        self.thread.start()

        logger.info(f"✅ Connected to {self.name}")
        return True

    def _capture_loop(self):
        """Capture loop with face tracking"""
        while self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            # Process frame with face tracking
            annotated_frame, stats = self.tracking_system.process_frame(frame)

            # Update stats
            with self.lock:
                self.frame = annotated_frame
                self.stats.update(stats)

                # Calculate FPS
                self.frame_count += 1
                current_time = time.time()
                if current_time - self.fps_start_time >= 1.0:
                    self.fps = self.frame_count / (current_time - self.fps_start_time)
                    self.frame_count = 0
                    self.fps_start_time = current_time

    def get_frame(self):
        """Get current processed frame"""
        with self.lock:
            if self.frame is None:
                return None
            return self.frame.copy()

    def get_stats(self):
        """Get current tracking stats"""
        with self.lock:
            return {
                'fps': round(self.fps, 1),
                'faces': self.stats.get('active_tracks', 0),
                'persons': self.stats.get('unique_persons', 0),
                'quality': round(self.stats.get('average_quality', 0), 2),
                'model': self.stats.get('model_status', 'Unknown')
            }

    def stop(self):
        """Stop camera capture"""
        self.is_running = False
        if self.thread:
            self.thread.join()
        if self.cap:
            self.cap.release()
        logger.info(f"Stopped camera {self.name}")

# ============================================
# Global State
# ============================================

# Initialize face tracking system with real models
tracking_config = {
    'detection_threshold': 0.3,
    'recognition_threshold': 0.4,
    'min_quality': 0.5
}

tracking_system = FaceTrackingSystem(tracking_config)

# Camera configurations - Using actual RTSP streams
CAMERA_CONFIGS = [
    {
        'id': 'rtsp://admin:123456@202.168.40.22:554/Streaming/Channels/101',
        'name': 'Camera 1 - VCP IPC',
        'key': 'camera1'
    },
    {
        'id': 'rtsp://admin:a12345678@202.168.40.24:554/Streaming/Channels/101',
        'name': 'Camera 2 - Media Presentation',
        'key': 'camera2'
    },
    {
        'id': 'rtsp://admin:a12345678@202.168.40.26:554/Streaming/Channels/101',
        'name': 'Camera 3 - Media Presentation',
        'key': 'camera3'
    }
]

# Initialize cameras
cameras = {}
for config in CAMERA_CONFIGS:
    camera = CameraStreamWithTracking(
        config['id'],
        config['name'],
        tracking_system
    )
    cameras[config['key']] = camera

# ============================================
# Flask Routes
# ============================================

@app.route('/')
def index():
    """Main UI page"""
    return render_template('face_tracking_real.html')

@app.route('/video_feed/<camera_id>')
def video_feed(camera_id):
    """Video streaming route"""
    def generate():
        camera = cameras.get(camera_id)
        if not camera:
            return

        while True:
            frame = camera.get_frame()
            if frame is None:
                # Send placeholder if no frame
                placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(placeholder, f"Waiting for {camera_id}...",
                          (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (128, 128, 128), 2)
                _, buffer = cv2.imencode('.jpg', placeholder)
            else:
                # Add timestamp
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                cv2.putText(frame, timestamp, (10, frame.shape[0] - 10),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

            time.sleep(0.033)  # ~30 FPS

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stats')
def get_stats():
    """Get current tracking statistics"""
    all_stats = {}
    total_faces = 0
    total_persons = set()

    for cam_id, camera in cameras.items():
        stats = camera.get_stats()
        all_stats[cam_id] = stats
        total_faces += stats['faces']
        # Note: This is simplified - in production you'd track unique persons across cameras
        if stats['persons'] > 0:
            total_persons.add(stats['persons'])

    return jsonify({
        'cameras': all_stats,
        'global': {
            'total_faces': total_faces,
            'unique_persons': len(total_persons),
            'model_status': tracking_system.detector is not None and 'Real' or 'Mock',
            'timestamp': datetime.now().isoformat()
        }
    })

@app.route('/update_params', methods=['POST'])
def update_params():
    """Update tracking parameters"""
    params = request.json

    # Update tracking system parameters
    if 'detection_threshold' in params:
        if tracking_system.detector:
            tracking_system.detector.conf_thresh = float(params['detection_threshold'])

    if 'recognition_threshold' in params:
        tracking_system.recognition_threshold = float(params['recognition_threshold'])

    if 'min_quality' in params:
        tracking_system.min_quality_for_recognition = float(params['min_quality'])

    return jsonify({'status': 'success', 'params': params})

@app.route('/reset_tracking', methods=['POST'])
def reset_tracking():
    """Reset tracking system"""
    # Clear all tracks
    tracking_system.tracks.clear()
    tracking_system.next_track_id = 1

    # Clear recognition database
    if tracking_system.recognizer:
        tracking_system.recognizer.embeddings_db.clear()
        tracking_system.recognizer.next_id = 1

    return jsonify({'status': 'success', 'message': 'Tracking system reset'})

# ============================================
# HTML Template
# ============================================

# Create templates directory and file
templates_dir = Path("templates")
templates_dir.mkdir(exist_ok=True)

html_content = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Face Tracking System - Real Models</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', system-ui, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }

        .container {
            max-width: 1400px;
            margin: 0 auto;
        }

        .header {
            text-align: center;
            color: white;
            margin-bottom: 30px;
            padding: 20px;
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
            border-radius: 15px;
        }

        .header h1 {
            font-size: 2.5rem;
            margin-bottom: 10px;
        }

        .status-badge {
            display: inline-block;
            padding: 5px 15px;
            background: #00ff88;
            color: #000;
            border-radius: 20px;
            font-weight: bold;
            margin: 10px 5px;
        }

        .controls {
            background: white;
            padding: 20px;
            border-radius: 15px;
            margin-bottom: 20px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }

        .control-group {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 20px;
        }

        .control-item {
            display: flex;
            flex-direction: column;
        }

        .control-item label {
            font-weight: 600;
            margin-bottom: 5px;
            color: #333;
        }

        .control-item input[type="range"] {
            width: 100%;
            height: 6px;
            border-radius: 3px;
            background: #ddd;
            outline: none;
        }

        .control-item input[type="range"]::-webkit-slider-thumb {
            -webkit-appearance: none;
            appearance: none;
            width: 20px;
            height: 20px;
            border-radius: 50%;
            background: #667eea;
            cursor: pointer;
        }

        .control-value {
            text-align: right;
            color: #667eea;
            font-weight: bold;
        }

        .button-group {
            display: flex;
            gap: 10px;
            justify-content: center;
        }

        button {
            padding: 10px 20px;
            border: none;
            border-radius: 8px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s;
        }

        .btn-primary {
            background: #667eea;
            color: white;
        }

        .btn-primary:hover {
            background: #5a67d8;
            transform: translateY(-2px);
        }

        .btn-danger {
            background: #e53e3e;
            color: white;
        }

        .btn-danger:hover {
            background: #c53030;
        }

        .camera-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 20px;
            margin-bottom: 20px;
        }

        .camera-feed {
            background: white;
            border-radius: 15px;
            overflow: hidden;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }

        .camera-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px;
            font-weight: 600;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .camera-status {
            display: flex;
            gap: 15px;
            font-size: 0.9rem;
        }

        .camera-feed img {
            width: 100%;
            height: auto;
            display: block;
        }

        .stats-panel {
            background: white;
            padding: 20px;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }

        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 20px;
            margin-top: 15px;
        }

        .stat-card {
            text-align: center;
            padding: 15px;
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            border-radius: 10px;
        }

        .stat-value {
            font-size: 2rem;
            font-weight: bold;
            color: #667eea;
        }

        .stat-label {
            color: #666;
            margin-top: 5px;
        }

        .model-status {
            background: #00ff88;
            color: #000;
            padding: 5px 10px;
            border-radius: 5px;
            font-size: 0.9rem;
            font-weight: bold;
        }

        @keyframes pulse {
            0% { opacity: 1; }
            50% { opacity: 0.5; }
            100% { opacity: 1; }
        }

        .loading {
            animation: pulse 1.5s infinite;
        }
    </style>
</head>
<body>
    <div class="container">
        <!-- Header -->
        <div class="header">
            <h1>🎯 Smart ICE Face Tracking System</h1>
            <div>
                <span class="status-badge">Buffalo_L Models Active</span>
                <span class="status-badge" id="model-status">SCRFD + Buffalo_L</span>
            </div>
        </div>

        <!-- Controls -->
        <div class="controls">
            <h3>Tracking Parameters</h3>
            <div class="control-group">
                <div class="control-item">
                    <label>Detection Threshold</label>
                    <input type="range" id="detection-threshold" min="0.1" max="0.9" step="0.1" value="0.3">
                    <span class="control-value" id="detection-value">0.3</span>
                </div>
                <div class="control-item">
                    <label>Recognition Threshold</label>
                    <input type="range" id="recognition-threshold" min="0.2" max="0.8" step="0.1" value="0.4">
                    <span class="control-value" id="recognition-value">0.4</span>
                </div>
                <div class="control-item">
                    <label>Min Quality</label>
                    <input type="range" id="min-quality" min="0.1" max="0.9" step="0.1" value="0.5">
                    <span class="control-value" id="quality-value">0.5</span>
                </div>
            </div>
            <div class="button-group">
                <button class="btn-primary" onclick="updateParams()">Apply Changes</button>
                <button class="btn-danger" onclick="resetTracking()">Reset Tracking</button>
            </div>
        </div>

        <!-- Camera Feeds -->
        <div class="camera-grid">
            <div class="camera-feed">
                <div class="camera-header">
                    <span>Camera 1 - VCP IPC</span>
                    <div class="camera-status">
                        <span>FPS: <span id="cam1-fps">0</span></span>
                        <span>Faces: <span id="cam1-faces">0</span></span>
                    </div>
                </div>
                <img src="/video_feed/camera1" alt="Camera 1">
            </div>

            <div class="camera-feed">
                <div class="camera-header">
                    <span>Camera 2 - Media Presentation</span>
                    <div class="camera-status">
                        <span>FPS: <span id="cam2-fps">0</span></span>
                        <span>Faces: <span id="cam2-faces">0</span></span>
                    </div>
                </div>
                <img src="/video_feed/camera2" alt="Camera 2">
            </div>

            <div class="camera-feed">
                <div class="camera-header">
                    <span>Camera 3 - Media Presentation</span>
                    <div class="camera-status">
                        <span>FPS: <span id="cam3-fps">0</span></span>
                        <span>Faces: <span id="cam3-faces">0</span></span>
                    </div>
                </div>
                <img src="/video_feed/camera3" alt="Camera 3">
            </div>
        </div>

        <!-- Stats Panel -->
        <div class="stats-panel">
            <h3>System Statistics</h3>
            <div class="stats-grid">
                <div class="stat-card">
                    <div class="stat-value" id="total-faces">0</div>
                    <div class="stat-label">Total Faces</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="unique-persons">0</div>
                    <div class="stat-label">Unique Persons</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="avg-fps">0</div>
                    <div class="stat-label">Avg FPS</div>
                </div>
                <div class="stat-card">
                    <div class="model-status" id="model-type">Loading...</div>
                    <div class="stat-label">Model Status</div>
                </div>
            </div>
        </div>
    </div>

    <script>
        // Update control values
        document.getElementById('detection-threshold').addEventListener('input', function(e) {
            document.getElementById('detection-value').textContent = e.target.value;
        });

        document.getElementById('recognition-threshold').addEventListener('input', function(e) {
            document.getElementById('recognition-value').textContent = e.target.value;
        });

        document.getElementById('min-quality').addEventListener('input', function(e) {
            document.getElementById('quality-value').textContent = e.target.value;
        });

        // Update parameters
        function updateParams() {
            const params = {
                detection_threshold: parseFloat(document.getElementById('detection-threshold').value),
                recognition_threshold: parseFloat(document.getElementById('recognition-threshold').value),
                min_quality: parseFloat(document.getElementById('min-quality').value)
            };

            fetch('/update_params', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(params)
            })
            .then(response => response.json())
            .then(data => {
                console.log('Parameters updated:', data);
                alert('Parameters updated successfully!');
            });
        }

        // Reset tracking
        function resetTracking() {
            if (confirm('Reset all tracking data?')) {
                fetch('/reset_tracking', {method: 'POST'})
                .then(response => response.json())
                .then(data => {
                    console.log('Tracking reset:', data);
                    alert('Tracking system reset!');
                });
            }
        }

        // Update stats periodically
        function updateStats() {
            fetch('/stats')
            .then(response => response.json())
            .then(data => {
                // Update camera stats
                for (let i = 1; i <= 3; i++) {
                    const camId = `camera${i}`;
                    if (data.cameras[camId]) {
                        document.getElementById(`cam${i}-fps`).textContent = data.cameras[camId].fps;
                        document.getElementById(`cam${i}-faces`).textContent = data.cameras[camId].faces;
                    }
                }

                // Update global stats
                document.getElementById('total-faces').textContent = data.global.total_faces;
                document.getElementById('unique-persons').textContent = data.global.unique_persons;

                // Calculate average FPS
                let totalFps = 0;
                let cameraCount = 0;
                for (let camId in data.cameras) {
                    totalFps += data.cameras[camId].fps;
                    cameraCount++;
                }
                const avgFps = cameraCount > 0 ? (totalFps / cameraCount).toFixed(1) : 0;
                document.getElementById('avg-fps').textContent = avgFps;

                // Update model status
                document.getElementById('model-type').textContent = data.global.model_status;
            })
            .catch(error => console.error('Error updating stats:', error));
        }

        // Update stats every second
        setInterval(updateStats, 1000);

        // Initial update
        updateStats();
    </script>
</body>
</html>'''

# Write HTML template
with open(templates_dir / "face_tracking_real.html", "w") as f:
    f.write(html_content)

# ============================================
# Main Entry Point
# ============================================

def main():
    """Start the face tracking UI server"""
    print("\n" + "="*60)
    print("🎯 Face Tracking System with Real Models Starting...")
    print("="*60)

    # Start all cameras
    print("📷 Initializing cameras...")
    for cam_id, camera in cameras.items():
        if camera.start():
            print(f"✅ {camera.name} connected")
        else:
            print(f"⚠️ {camera.name} failed to connect")

    # Check model status
    if tracking_system.detector:
        print("✅ SCRFD detector loaded")
    else:
        print("⚠️ SCRFD detector not available (using mock)")

    if tracking_system.recognizer:
        print("✅ Buffalo_L recognizer loaded")
    else:
        print("⚠️ Buffalo_L recognizer not available (using mock)")

    print("\n" + "="*60)
    print(f"🌐 Open browser: http://localhost:9999")
    print("Press Ctrl+C to stop")
    print("="*60 + "\n")

    # Start Flask server
    try:
        app.run(host='0.0.0.0', port=9999, debug=False, use_reloader=False)
    except KeyboardInterrupt:
        print("\n⏹️ Stopping server...")
    finally:
        # Stop all cameras
        for camera in cameras.values():
            camera.stop()
        print("✨ Server stopped")

if __name__ == "__main__":
    main()