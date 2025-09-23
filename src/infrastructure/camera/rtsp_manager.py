# Created: 2025-09-23 - RTSP camera management extracted from monolithic architecture
# Feature: RTSP stream connection and management with OpenCV optimization

import logging
import cv2
import threading
import time
import fcntl
import os
from typing import Optional, Generator, Dict, Any
import numpy as np

from ...core.domain.camera import Camera, CameraConfig, CameraStatus

logger = logging.getLogger(__name__)


class RTSPManager:
    """Manages RTSP camera connections and frame capture"""

    def __init__(self, camera: Camera):
        self.camera = camera
        self.capture: Optional[cv2.VideoCapture] = None
        self.thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()
        self.connected = False
        self.running = False

        # Frame storage
        self.current_frame: Optional[np.ndarray] = None
        self.frame_ready = threading.Event()

        # Performance metrics
        self.frame_count = 0
        self.fps = 0.0
        self.last_fps_time = time.time()
        self.fps_frame_count = 0

        # Camera lock file for exclusive access
        self.camera_lock_file = None
        self.camera_locked = False

    def acquire_camera_lock(self) -> bool:
        """Acquire exclusive lock on camera to prevent conflicts"""
        try:
            lock_dir = "/tmp/sentinel_camera_locks"
            os.makedirs(lock_dir, exist_ok=True)

            lock_filename = f"camera_{self.camera.config.id}.lock"
            lock_path = os.path.join(lock_dir, lock_filename)

            self.camera_lock_file = open(lock_path, 'w')
            fcntl.flock(self.camera_lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

            # Write process info
            self.camera_lock_file.write(f"{os.getpid()}\n")
            self.camera_lock_file.flush()

            self.camera_locked = True
            logger.info(f"✅ Camera lock acquired for {self.camera.config.id}")
            return True

        except (IOError, OSError) as e:
            logger.warning(f"⚠️ Cannot acquire camera lock: {e}")
            self.camera.update_status(CameraStatus.LOCKED, "Camera in use by another process")
            return False

    def release_camera_lock(self) -> None:
        """Release camera lock"""
        if self.camera_lock_file:
            try:
                fcntl.flock(self.camera_lock_file.fileno(), fcntl.LOCK_UN)
                self.camera_lock_file.close()
                self.camera_locked = False
                logger.info(f"🔓 Camera lock released for {self.camera.config.id}")
            except Exception as e:
                logger.warning(f"Error releasing camera lock: {e}")

    def connect(self) -> bool:
        """Connect to RTSP camera stream"""
        if not self.acquire_camera_lock():
            return False

        try:
            logger.info(f"🔗 Connecting to camera {self.camera.config.id}...")
            self.camera.update_status(CameraStatus.CONNECTING)

            # Create VideoCapture with optimized settings
            rtsp_url = self.camera.config.get_authenticated_url()
            self.capture = cv2.VideoCapture(rtsp_url)

            if not self.capture:
                raise Exception("Failed to create VideoCapture")

            # Set optimized properties for RTSP
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer to minimize latency
            self.capture.set(cv2.CAP_PROP_FPS, self.camera.config.fps)

            # Test connection by reading a frame
            for attempt in range(3):
                ret, frame = self.capture.read()
                if ret and frame is not None:
                    self.connected = True
                    self.camera.update_status(CameraStatus.CONNECTED)
                    self.camera.reset_connection_attempts()

                    logger.info(f"✅ Connected to camera {self.camera.config.id}")
                    logger.info(f"Frame size: {frame.shape}")

                    # Start capture thread
                    self._start_capture_thread()
                    return True

                time.sleep(1)

            raise Exception("No frames received after 3 attempts")

        except Exception as e:
            error_msg = f"Connection failed: {e}"
            logger.error(f"❌ Camera {self.camera.config.id}: {error_msg}")
            self.camera.update_status(CameraStatus.ERROR, error_msg)
            self.camera.increment_connection_attempts()
            self._cleanup_connection()
            return False

    def _start_capture_thread(self) -> None:
        """Start background thread for frame capture"""
        if self.thread and self.thread.is_alive():
            return

        self.running = True
        self.thread = threading.Thread(
            target=self._capture_frames,
            name=f"capture_{self.camera.config.id}",
            daemon=True
        )
        self.thread.start()
        logger.info(f"🎬 Started capture thread for {self.camera.config.id}")

    def _capture_frames(self) -> None:
        """Background frame capture loop"""
        consecutive_failures = 0
        max_failures = 10

        while self.running and self.capture and self.capture.isOpened():
            try:
                ret, frame = self.capture.read()

                if ret and frame is not None:
                    with self.lock:
                        self.current_frame = frame.copy()
                        self.camera.record_frame_received()
                        self._update_fps()

                    self.frame_ready.set()
                    consecutive_failures = 0

                else:
                    consecutive_failures += 1
                    if consecutive_failures > max_failures:
                        logger.warning(f"⚠️ Too many capture failures for {self.camera.config.id}")
                        break

                time.sleep(0.001)  # Small delay to prevent excessive CPU usage

            except Exception as e:
                logger.error(f"❌ Frame capture error for {self.camera.config.id}: {e}")
                consecutive_failures += 1
                if consecutive_failures > max_failures:
                    break
                time.sleep(0.1)

        # Update camera status if thread exits due to errors
        if consecutive_failures > max_failures:
            self.camera.update_status(CameraStatus.ERROR, "Frame capture failed")

        logger.info(f"🎬 Capture thread stopped for {self.camera.config.id}")

    def _update_fps(self) -> None:
        """Update FPS calculation"""
        self.fps_frame_count += 1
        current_time = time.time()

        if current_time - self.last_fps_time >= 1.0:  # Update every second
            self.fps = self.fps_frame_count / (current_time - self.last_fps_time)
            self.camera.fps_actual = self.fps
            self.fps_frame_count = 0
            self.last_fps_time = current_time

    def get_frame(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        """Get the latest frame"""
        if not self.connected:
            return None

        # Wait for frame to be ready
        if self.frame_ready.wait(timeout):
            with self.lock:
                if self.current_frame is not None:
                    return self.current_frame.copy()

        return None

    def get_frame_generator(self) -> Generator[np.ndarray, None, None]:
        """Get frame generator for streaming"""
        while self.connected:
            frame = self.get_frame(timeout=0.1)
            if frame is not None:
                yield frame
            else:
                time.sleep(0.01)

    def disconnect(self) -> None:
        """Disconnect from camera"""
        logger.info(f"🔌 Disconnecting camera {self.camera.config.id}")

        self.running = False
        self.connected = False

        # Stop capture thread
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)

        self._cleanup_connection()
        self.camera.update_status(CameraStatus.DISCONNECTED)

    def _cleanup_connection(self) -> None:
        """Clean up connection resources"""
        if self.capture:
            self.capture.release()
            self.capture = None

        self.release_camera_lock()

    def reconnect(self) -> bool:
        """Attempt to reconnect to camera"""
        if not self.camera.should_retry_connection():
            logger.warning(f"⚠️ Max reconnection attempts reached for {self.camera.config.id}")
            return False

        logger.info(f"🔄 Reconnecting camera {self.camera.config.id}...")
        self.disconnect()
        time.sleep(2)  # Wait before reconnecting
        return self.connect()

    def is_healthy(self) -> bool:
        """Check if camera connection is healthy"""
        return (
            self.connected and
            self.camera.is_healthy and
            self.thread and
            self.thread.is_alive()
        )

    def get_stream_info(self) -> Dict[str, Any]:
        """Get information about the video stream"""
        if not self.capture:
            return {"status": "not_connected"}

        try:
            return {
                "status": "connected" if self.connected else "disconnected",
                "fps_actual": self.fps,
                "fps_target": self.camera.config.fps,
                "frame_width": int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "frame_height": int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "frame_count": self.camera.frame_count,
                "buffer_size": int(self.capture.get(cv2.CAP_PROP_BUFFERSIZE)),
                "backend": self.capture.getBackendName(),
                "camera_locked": self.camera_locked
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}

    def __del__(self):
        """Cleanup on deletion"""
        self.disconnect()