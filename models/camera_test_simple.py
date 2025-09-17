#!/usr/bin/env python3
"""
Simple Camera Test - Just display RTSP streams
Version 1.0 - 2025-09-18
"""

from flask import Flask, Response
import cv2
import threading
import time
import numpy as np

app = Flask(__name__)

# RTSP Camera URLs
CAMERAS = {
    'camera1': 'rtsp://admin:123456@202.168.40.22:554/Streaming/Channels/101',
    'camera2': 'rtsp://admin:a12345678@202.168.40.24:554/Streaming/Channels/101',
    'camera3': 'rtsp://admin:a12345678@202.168.40.26:554/Streaming/Channels/101'
}

class SimpleCamera:
    def __init__(self, url, name):
        self.url = url
        self.name = name
        self.frame = None
        self.is_running = False
        self.lock = threading.Lock()

    def start(self):
        self.is_running = True
        self.thread = threading.Thread(target=self._capture)
        self.thread.daemon = True
        self.thread.start()
        print(f"📷 Starting {self.name}...")

    def _capture(self):
        cap = cv2.VideoCapture(self.url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for lower latency

        print(f"✅ {self.name} connected!")

        while self.is_running:
            ret, frame = cap.read()
            if ret:
                # Just store the frame without processing
                with self.lock:
                    self.frame = frame
            else:
                print(f"⚠️ {self.name} - no frame")
                time.sleep(0.1)

        cap.release()

    def get_frame(self):
        with self.lock:
            if self.frame is None:
                # Return black frame if no data
                return np.zeros((480, 640, 3), dtype=np.uint8)
            return self.frame.copy()

    def stop(self):
        self.is_running = False

# Initialize cameras
cameras = {}
for cam_id, url in CAMERAS.items():
    cameras[cam_id] = SimpleCamera(url, cam_id)
    cameras[cam_id].start()

@app.route('/')
def index():
    return '''
    <html>
    <body style="background:#222; color:white; font-family:Arial;">
        <h1 style="text-align:center;">Camera Test - Simple Stream</h1>
        <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap:10px;">
            <div>
                <h3>Camera 1 - VCP IPC</h3>
                <img src="/video/camera1" width="100%">
            </div>
            <div>
                <h3>Camera 2 - Media Presentation</h3>
                <img src="/video/camera2" width="100%">
            </div>
            <div>
                <h3>Camera 3 - Media Presentation</h3>
                <img src="/video/camera3" width="100%">
            </div>
        </div>
    </body>
    </html>
    '''

@app.route('/video/<cam_id>')
def video_feed(cam_id):
    def generate():
        camera = cameras.get(cam_id)
        if not camera:
            return

        while True:
            frame = camera.get_frame()

            # Add timestamp
            cv2.putText(frame, time.strftime("%Y-%m-%d %H:%M:%S"),
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Encode frame
            _, buffer = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

            time.sleep(0.033)  # ~30 FPS

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🎥 Simple Camera Test")
    print("🌐 Open: http://localhost:8888")
    print("="*60 + "\n")

    try:
        app.run(host='0.0.0.0', port=8888, debug=False)
    finally:
        for camera in cameras.values():
            camera.stop()