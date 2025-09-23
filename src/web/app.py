# Created: 2025-09-23 - Flask web application extracted from monolithic architecture
# Feature: Web interface for face tracking with real-time parameter tuning

import logging
from flask import Flask, Response, render_template, jsonify
import cv2
import threading
import time
import os
from typing import Optional, Dict, Any

from ..shared.config.settings import get_settings
from ..shared.config.dependency_injection import get_container

logger = logging.getLogger(__name__)


class FaceTrackingWebApp:
    """Web application for face tracking interface"""

    def __init__(self, container=None, settings=None):
        self.container = container or get_container()
        self.settings = settings or get_settings()

        # Flask app
        self.app = Flask(__name__, template_folder='templates')
        self.app.secret_key = self.settings.web.secret_key

        # Current camera and manager
        self.current_camera = None
        self.camera_manager = None
        self.face_tracking_active = False

        # Performance metrics
        self.current_fps = 0.0
        self.detection_time_ms = 0.0
        self.faces_detected = 0
        self.performance_status = "Initializing"

        # Runtime parameters (start with default settings)
        self.runtime_params = {
            'face_threshold': self.settings.face_recognition.similarity_threshold,
            'detection_confidence_threshold': self.settings.face_recognition.confidence_threshold,
            'video_quality': self.settings.video.quality,
            'detection_frequency': self.settings.face_recognition.detection_frequency,
            'max_target_fps': self.settings.video.max_fps,
            'fps_sleep_time': self.settings.video.fps_sleep_time
        }

        self._setup_routes()

    def _setup_routes(self):
        """Setup Flask routes"""

        @self.app.route('/')
        def index():
            """Main dashboard"""
            return render_template('face_tracking.html')

        @self.app.route('/video_feed')
        def video_feed():
            """Video streaming route"""
            return Response(
                self._generate_video_stream(),
                mimetype='multipart/x-mixed-replace; boundary=frame'
            )

        @self.app.route('/api/stats')
        def api_stats():
            """Get current system statistics"""
            return jsonify(self._get_current_stats())

        @self.app.route('/api/parameters')
        def api_parameters():
            """Get current parameters"""
            return jsonify(self.runtime_params)

        # Parameter adjustment endpoints
        @self.app.route('/api/threshold/<float:value>')
        def api_threshold(value):
            """Update face similarity threshold"""
            return self._update_parameter('face_threshold', value, 0.3, 0.8)

        @self.app.route('/api/detection_confidence/<float:value>')
        def api_detection_confidence(value):
            """Update detection confidence threshold"""
            return self._update_parameter('detection_confidence_threshold', value, 0.5, 0.9)

        @self.app.route('/api/video_quality/<int:value>')
        def api_video_quality(value):
            """Update video quality"""
            return self._update_parameter('video_quality', value, 50, 100)

        @self.app.route('/api/detection_frequency/<int:value>')
        def api_detection_frequency(value):
            """Update detection frequency"""
            return self._update_parameter('detection_frequency', value, 1, 10)

        @self.app.route('/api/max_fps/<int:value>')
        def api_max_fps(value):
            """Update maximum FPS target"""
            return self._update_parameter('max_target_fps', value, 15, 60)

        @self.app.route('/api/fps_control/<float:value>')
        def api_fps_control(value):
            """Update FPS sleep time"""
            return self._update_parameter('fps_sleep_time', value, 0.001, 0.1)

        @self.app.route('/api/reset_database')
        def api_reset_database():
            """Reset the face database"""
            try:
                success = self.container.face_recognition_service.clear_customer_database()
                if success:
                    return jsonify({'success': True, 'message': 'Database reset successfully'})
                else:
                    return jsonify({'success': False, 'error': 'Database reset failed'})
            except Exception as e:
                logger.error(f"Database reset error: {e}")
                return jsonify({'success': False, 'error': str(e)})

        @self.app.route('/api/system_status')
        def api_system_status():
            """Get overall system status"""
            return jsonify(self.container.get_system_status())

        @self.app.route('/api/performance_metrics')
        def api_performance_metrics():
            """Get performance metrics"""
            return jsonify(self.container.get_performance_metrics())

    def _update_parameter(self, param_name: str, value, min_val, max_val):
        """Update a runtime parameter with validation"""
        try:
            # Validate range
            if not (min_val <= value <= max_val):
                return jsonify({
                    'success': False,
                    'error': f'Value must be between {min_val} and {max_val}'
                })

            # Update parameter
            old_value = self.runtime_params.get(param_name)
            self.runtime_params[param_name] = value

            # Apply parameter changes to services
            if param_name == 'face_threshold':
                self.container.face_recognition_service.update_similarity_threshold(value)

            logger.info(f"Parameter '{param_name}' updated from {old_value} to {value}")

            return jsonify({
                'success': True,
                'parameter': param_name,
                'old_value': old_value,
                'new_value': value
            })

        except Exception as e:
            logger.error(f"Error updating parameter {param_name}: {e}")
            return jsonify({'success': False, 'error': str(e)})

    def _get_current_stats(self) -> Dict[str, Any]:
        """Get current system statistics"""
        # Update GPU metrics first
        self.container.gpu_manager.update_gpu_metrics()

        # Get GPU metrics
        gpu_metrics = self.container.gpu_manager.get_metrics()

        # Get detection metrics
        detection_metrics = {}
        if self.container.face_detector.is_ready():
            detection_metrics = self.container.face_detector.get_detection_metrics()

        # Get recognition metrics
        recognition_metrics = {}
        try:
            recognition_metrics = self.container.face_recognition_service.get_recognition_metrics()
        except:
            pass

        return {
            'fps': round(self.current_fps, 1) if self.current_fps > 0 else 0,
            'detection_time_ms': round(self.detection_time_ms, 1),
            'faces_detected': self.faces_detected,
            'gpu_usage': round(gpu_metrics.get('gpu_usage_percent', 0), 1),
            'performance_status': self.performance_status,
            'capture_method': 'OpenCV',
            'gpu_enabled': gpu_metrics.get('gpu_enabled', False),
            'gpu_status': gpu_metrics.get('status', 'unknown'),
            'total_customers': recognition_metrics.get('database_stats', {}).get('face_count', 0),
            'returning_customers': recognition_metrics.get('returning_customers_identified', 0),
            'new_customers': recognition_metrics.get('new_customers_added', 0)
        }

    def _generate_video_stream(self):
        """Generate video stream with face detection"""
        frame_count = 0
        last_fps_time = time.time()
        fps_frame_count = 0

        while True:
            try:
                if not self.camera_manager or not self.camera_manager.is_healthy():
                    # Show "No Signal" frame
                    yield self._create_no_signal_frame()
                    time.sleep(0.1)
                    continue

                # Get frame from camera
                frame = self.camera_manager.get_frame(timeout=1.0)
                if frame is None:
                    continue

                frame_count += 1
                fps_frame_count += 1

                # Process frame for face detection (respecting detection frequency)
                if frame_count % self.runtime_params['detection_frequency'] == 0:
                    processed_frame, detection_results = self._process_frame_with_faces(frame)
                else:
                    processed_frame = frame

                # Update FPS calculation
                current_time = time.time()
                if current_time - last_fps_time >= 1.0:
                    self.current_fps = fps_frame_count / (current_time - last_fps_time)
                    fps_frame_count = 0
                    last_fps_time = current_time

                # Add performance overlay
                processed_frame = self._add_performance_overlay(processed_frame)

                # Encode frame as JPEG
                quality = self.runtime_params['video_quality']
                ret, buffer = cv2.imencode('.jpg', processed_frame,
                    [cv2.IMWRITE_JPEG_QUALITY, quality])

                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

                # FPS control
                time.sleep(self.runtime_params['fps_sleep_time'])

            except Exception as e:
                logger.error(f"Video stream error: {e}")
                yield self._create_error_frame(str(e))
                time.sleep(0.5)

    def _process_frame_with_faces(self, frame):
        """Process frame for face detection and recognition"""
        try:
            start_time = time.time()

            # Face detection and recognition
            faces, recognition_results = self.container.face_recognition_service.process_frame(
                frame,
                confidence_threshold=self.runtime_params['detection_confidence_threshold'],
                max_faces=10
            )

            # Update metrics
            self.detection_time_ms = (time.time() - start_time) * 1000
            self.faces_detected = len(faces)

            # Update performance status
            if self.detection_time_ms < 50:
                self.performance_status = "OPTIMAL"
            elif self.detection_time_ms < 100:
                self.performance_status = "GOOD"
            else:
                self.performance_status = "SLOW"

            # Draw face annotations
            processed_frame = self._draw_face_annotations(frame, recognition_results)

            return processed_frame, recognition_results

        except Exception as e:
            logger.error(f"Face processing error: {e}")
            self.detection_time_ms = 0
            self.faces_detected = 0
            self.performance_status = "ERROR"
            return frame, []

    def _draw_face_annotations(self, frame, recognition_results):
        """Draw face detection annotations on frame"""
        for result in recognition_results:
            bbox = result['bounding_box']
            face_id = result['face_id']
            is_returning = result['is_returning']
            confidence = result['confidence']

            # Determine color based on customer status
            if is_returning:
                color = (0, 165, 255)  # Orange for returning customer
                status_text = f"RETURNING: {face_id}"
            else:
                color = (0, 255, 0)  # Green for new customer
                status_text = f"NEW: {face_id}"

            # Draw bounding box
            cv2.rectangle(frame,
                (bbox['x'], bbox['y']),
                (bbox['x'] + bbox['width'], bbox['y'] + bbox['height']),
                color, 2)

            # Draw status text
            cv2.putText(frame, status_text,
                (bbox['x'], bbox['y'] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            # Draw confidence
            conf_text = f"Conf: {confidence:.2f}"
            cv2.putText(frame, conf_text,
                (bbox['x'], bbox['y'] + bbox['height'] + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        return frame

    def _add_performance_overlay(self, frame):
        """Add performance metrics overlay to frame"""
        # Create semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Performance metrics
        gpu_status = self.container.gpu_manager.get_status_string()
        metrics = [
            f"OPTIMIZED RTX 3060: {gpu_status}",
            f"FPS: {self.current_fps:.1f} | Detection: {self.detection_time_ms:.1f}ms",
            f"Faces: {self.faces_detected} | Status: {self.performance_status}",
            f"Quality: {self.runtime_params['video_quality']}% | Freq: 1/{self.runtime_params['detection_frequency']}"
        ]

        # Draw metrics
        for i, metric in enumerate(metrics):
            color = (0, 255, 0) if self.container.gpu_manager.is_gpu_available() else (0, 255, 255)
            cv2.putText(frame, metric, (15, 25 + i*15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        return frame

    def _create_no_signal_frame(self):
        """Create a 'No Signal' frame"""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(frame, "NO CAMERA SIGNAL", (150, 240),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 2)

        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ret:
            frame_bytes = buffer.tobytes()
            return (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    def _create_error_frame(self, error_message):
        """Create an error frame"""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(frame, "ERROR", (280, 200),
                   cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
        cv2.putText(frame, error_message[:40], (50, 280),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)

        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ret:
            frame_bytes = buffer.tobytes()
            return (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    async def initialize_camera(self):
        """Initialize camera connection"""
        try:
            self.current_camera = self.container.get_primary_camera()
            self.camera_manager = self.container.get_camera_manager(self.current_camera)

            if self.camera_manager.connect():
                logger.info("✅ Camera connected successfully")
                return True
            else:
                logger.error("❌ Failed to connect to camera")
                return False
        except Exception as e:
            logger.error(f"❌ Camera initialization error: {e}")
            return False

    def run(self, host=None, port=None, debug=None):
        """Run the Flask application"""
        host = host or self.settings.web.host
        port = port or self.settings.web.port
        debug = debug or self.settings.web.debug

        logger.info(f"🚀 Starting web server on {host}:{port}")
        self.app.run(host=host, port=port, debug=debug, threaded=True)

    def cleanup(self):
        """Clean up resources"""
        if self.camera_manager:
            self.camera_manager.disconnect()


# Add numpy import for the error frame functions
import numpy as np