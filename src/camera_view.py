#!/usr/bin/env python3
"""
Camera View Web Application - Version 1.0
Provides web interface to view multiple IP camera streams
Created: 2025-09-17
"""

from flask import Flask, render_template_string, Response, jsonify
import cv2
import threading
import time
from datetime import datetime
import signal
import sys

app = Flask(__name__)

# Camera configurations
CAMERAS = {
    'camera1': {
        'name': 'Camera 1 - VCP IPC',
        'url': 'rtsp://admin:123456@202.168.40.22:554/Streaming/Channels/101',
        'ip': '202.168.40.22'
    },
    'camera2': {
        'name': 'Camera 2 - Media Presentation',
        'url': 'rtsp://admin:a12345678@202.168.40.24:554/Streaming/Channels/101',
        'ip': '202.168.40.24'
    },
    'camera3': {
        'name': 'Camera 3 - Media Presentation',
        'url': 'rtsp://admin:a12345678@202.168.40.26:554/Streaming/Channels/101',
        'ip': '202.168.40.26'
    }
}

# Store camera capture objects and status
camera_captures = {}
camera_status = {}
camera_locks = {}

# HTML template for the main page
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Camera Monitoring System</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }

        .container {
            max-width: 1400px;
            margin: 0 auto;
        }

        h1 {
            text-align: center;
            color: white;
            margin-bottom: 30px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }

        .camera-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(600px, 1fr));
            gap: 20px;
            margin-bottom: 20px;
        }

        .camera-container {
            background: white;
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            transition: transform 0.3s ease;
        }

        .camera-container:hover {
            transform: translateY(-5px);
            box-shadow: 0 15px 40px rgba(0,0,0,0.3);
        }

        .camera-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .camera-title {
            font-size: 18px;
            font-weight: bold;
        }

        .camera-status {
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .status-indicator {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            animation: pulse 2s infinite;
        }

        .status-online {
            background: #4ade80;
        }

        .status-offline {
            background: #f87171;
        }

        @keyframes pulse {
            0% {
                box-shadow: 0 0 0 0 rgba(74, 222, 128, 0.7);
            }
            70% {
                box-shadow: 0 0 0 10px rgba(74, 222, 128, 0);
            }
            100% {
                box-shadow: 0 0 0 0 rgba(74, 222, 128, 0);
            }
        }

        .camera-view {
            position: relative;
            background: #000;
            min-height: 400px;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .camera-view img {
            width: 100%;
            height: auto;
            display: block;
        }

        .camera-info {
            background: #f3f4f6;
            padding: 15px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .info-item {
            color: #4b5563;
            font-size: 14px;
        }

        .controls {
            background: white;
            border-radius: 12px;
            padding: 20px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            text-align: center;
        }

        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 12px 30px;
            border-radius: 6px;
            font-size: 16px;
            cursor: pointer;
            transition: all 0.3s ease;
            margin: 0 10px;
        }

        .btn:hover {
            transform: scale(1.05);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }

        .loading {
            color: white;
            font-size: 18px;
        }

        .error-message {
            background: #fef2f2;
            color: #dc2626;
            padding: 10px;
            border-radius: 6px;
            margin: 10px 0;
            text-align: center;
        }

        .timestamp {
            position: absolute;
            bottom: 10px;
            right: 10px;
            background: rgba(0,0,0,0.7);
            color: white;
            padding: 5px 10px;
            border-radius: 4px;
            font-size: 12px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎥 Camera Monitoring System</h1>

        <div class="camera-grid">
            {% for camera_id, camera_info in cameras.items() %}
            <div class="camera-container">
                <div class="camera-header">
                    <span class="camera-title">{{ camera_info['name'] }}</span>
                    <div class="camera-status">
                        <span id="status-text-{{ camera_id }}">Connecting...</span>
                        <div class="status-indicator status-offline" id="status-{{ camera_id }}"></div>
                    </div>
                </div>
                <div class="camera-view">
                    <img id="video-{{ camera_id }}" src="{{ url_for('video_feed', camera_id=camera_id) }}"
                         onerror="handleStreamError('{{ camera_id }}')"
                         onload="handleStreamLoad('{{ camera_id }}')">
                    <div class="timestamp" id="timestamp-{{ camera_id }}"></div>
                </div>
                <div class="camera-info">
                    <span class="info-item">IP: {{ camera_info['ip'] }}</span>
                    <span class="info-item">Resolution: 1920x1080</span>
                    <span class="info-item" id="fps-{{ camera_id }}">FPS: --</span>
                </div>
            </div>
            {% endfor %}
        </div>

        <div class="controls">
            <button class="btn" onclick="refreshAll()">🔄 Refresh All Streams</button>
            <button class="btn" onclick="checkStatus()">📊 Check Status</button>
        </div>
    </div>

    <script>
        // Update timestamps
        setInterval(function() {
            const now = new Date().toLocaleTimeString();
            document.querySelectorAll('.timestamp').forEach(elem => {
                elem.textContent = now;
            });
        }, 1000);

        // Handle stream errors
        function handleStreamError(cameraId) {
            document.getElementById('status-' + cameraId).className = 'status-indicator status-offline';
            document.getElementById('status-text-' + cameraId).textContent = 'Offline';
        }

        // Handle stream load
        function handleStreamLoad(cameraId) {
            document.getElementById('status-' + cameraId).className = 'status-indicator status-online';
            document.getElementById('status-text-' + cameraId).textContent = 'Online';
        }

        // Refresh all streams
        function refreshAll() {
            document.querySelectorAll('[id^="video-"]').forEach(img => {
                const src = img.src;
                img.src = '';
                setTimeout(() => {
                    img.src = src + '?t=' + new Date().getTime();
                }, 100);
            });
        }

        // Check camera status
        function checkStatus() {
            fetch('/status')
                .then(response => response.json())
                .then(data => {
                    for (const [cameraId, status] of Object.entries(data)) {
                        if (status.connected) {
                            document.getElementById('fps-' + cameraId).textContent =
                                'FPS: ' + (status.fps || '--');
                        }
                    }
                })
                .catch(error => console.error('Error checking status:', error));
        }

        // Auto-refresh status every 5 seconds
        setInterval(checkStatus, 5000);
    </script>
</body>
</html>
"""

class CameraStream:
    """Handles individual camera stream"""

    def __init__(self, camera_id, camera_config):
        self.camera_id = camera_id
        self.config = camera_config
        self.capture = None
        self.thread = None
        self.frame = None
        self.lock = threading.Lock()
        self.connected = False
        self.fps = 0
        self.last_frame_time = time.time()

    def connect(self):
        """Connect to camera stream"""
        try:
            # Release any existing capture
            if self.capture:
                self.capture.release()

            # Create new capture with RTSP settings
            self.capture = cv2.VideoCapture(self.config['url'])
            # Buffer optimization to prevent HEVC corruption
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize buffer
            self.capture.set(cv2.CAP_PROP_FPS, 15)  # Reduce FPS demand

            # Set transport to TCP for reliability
            self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'H264'))

            if self.capture.isOpened():
                self.connected = True
                print(f"✅ Connected to {self.config['name']}")
                return True
            else:
                self.connected = False
                print(f"❌ Failed to connect to {self.config['name']}")
                return False

        except Exception as e:
            print(f"❌ Error connecting to {self.config['name']}: {e}")
            self.connected = False
            return False

    def start_capture(self):
        """Start capturing frames in a separate thread"""
        if self.thread is None or not self.thread.is_alive():
            self.thread = threading.Thread(target=self._capture_frames)
            self.thread.daemon = True
            self.thread.start()

    def _capture_frames(self):
        """Continuously capture frames from camera"""
        frame_count = 0
        start_time = time.time()

        while self.connected:
            if self.capture and self.capture.isOpened():
                ret, frame = self.capture.read()
                if ret:
                    with self.lock:
                        self.frame = frame
                        frame_count += 1

                        # Calculate FPS every second
                        current_time = time.time()
                        if current_time - start_time >= 1.0:
                            self.fps = frame_count
                            frame_count = 0
                            start_time = current_time
                else:
                    # Try to reconnect if frame capture fails
                    print(f"⚠️ Frame capture failed for {self.config['name']}, attempting reconnect...")
                    time.sleep(1)
                    self.connect()
            else:
                time.sleep(1)
                self.connect()

    def get_frame(self):
        """Get the latest frame"""
        with self.lock:
            if self.frame is not None:
                # Encode frame as JPEG
                ret, buffer = cv2.imencode('.jpg', self.frame,
                                         [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ret:
                    return buffer.tobytes()
        return None

    def stop(self):
        """Stop the camera stream"""
        self.connected = False
        if self.capture:
            self.capture.release()
        if self.thread:
            self.thread.join(timeout=2)

def initialize_cameras():
    """Initialize all camera streams"""
    global camera_captures, camera_status, camera_locks

    for camera_id, config in CAMERAS.items():
        stream = CameraStream(camera_id, config)
        camera_captures[camera_id] = stream
        camera_locks[camera_id] = threading.Lock()

        if stream.connect():
            stream.start_capture()
            camera_status[camera_id] = {'connected': True, 'fps': 0}
        else:
            camera_status[camera_id] = {'connected': False, 'fps': 0}

def generate_frames(camera_id):
    """Generate frames for video streaming"""
    while True:
        if camera_id in camera_captures:
            stream = camera_captures[camera_id]
            frame = stream.get_frame()

            if frame:
                # Update FPS in status
                camera_status[camera_id]['fps'] = stream.fps

                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            else:
                # Send a placeholder image or retry
                time.sleep(0.1)
        else:
            time.sleep(0.1)

@app.route('/')
def index():
    """Main page"""
    return render_template_string(HTML_TEMPLATE, cameras=CAMERAS)

@app.route('/video_feed/<camera_id>')
def video_feed(camera_id):
    """Video streaming route"""
    return Response(generate_frames(camera_id),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def status():
    """Get camera status"""
    status_info = {}
    for camera_id, stream in camera_captures.items():
        status_info[camera_id] = {
            'connected': stream.connected,
            'fps': stream.fps,
            'name': CAMERAS[camera_id]['name']
        }
    return jsonify(status_info)

def signal_handler(sig, frame):
    """Handle shutdown gracefully"""
    print("\n🛑 Shutting down camera streams...")
    for stream in camera_captures.values():
        stream.stop()
    sys.exit(0)

if __name__ == '__main__':
    # Set up signal handler for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)

    print("🚀 Starting Camera Monitoring System...")
    print("📷 Initializing camera connections...")

    # Initialize cameras
    initialize_cameras()

    print("\n" + "="*50)
    print("✨ Camera Monitoring System is running!")
    print("🌐 Open your browser and go to: http://localhost:8888")
    print("📊 Camera Status endpoint: http://localhost:8888/status")
    print("🛑 Press Ctrl+C to stop the server")
    print("="*50 + "\n")

    # Run Flask app
    app.run(host='0.0.0.0', port=8888, debug=False, threaded=True)