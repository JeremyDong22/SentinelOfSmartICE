# Created: 2025-09-23 - Camera domain entity extracted from monolithic architecture
# Feature: Camera management and RTSP stream domain model

from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Dict, Any
from enum import Enum


class CameraStatus(Enum):
    """Camera connection status"""
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    ERROR = "error"
    LOCKED = "locked"


@dataclass
class CameraConfig:
    """Camera configuration value object"""
    id: str
    name: str
    rtsp_url: str
    username: Optional[str] = None
    password: Optional[str] = None
    resolution: tuple = (640, 480)
    fps: int = 30
    timeout: int = 10
    retry_attempts: int = 3

    def get_authenticated_url(self) -> str:
        """Get RTSP URL with authentication"""
        if self.username and self.password:
            # Extract protocol and rest of URL
            if "://" in self.rtsp_url:
                protocol, rest = self.rtsp_url.split("://", 1)
                return f"{protocol}://{self.username}:{self.password}@{rest}"
        return self.rtsp_url


@dataclass
class Camera:
    """Camera domain entity"""
    config: CameraConfig
    status: CameraStatus = CameraStatus.DISCONNECTED
    last_frame_time: Optional[datetime] = None
    error_message: Optional[str] = None
    connection_attempts: int = 0
    frame_count: int = 0
    fps_actual: float = 0.0

    @property
    def is_connected(self) -> bool:
        """Check if camera is connected"""
        return self.status == CameraStatus.CONNECTED

    @property
    def is_healthy(self) -> bool:
        """Check if camera is healthy (connected and receiving frames)"""
        if not self.is_connected:
            return False

        if self.last_frame_time is None:
            return False

        # Consider healthy if last frame was within 5 seconds
        seconds_since_frame = (datetime.now() - self.last_frame_time).total_seconds()
        return seconds_since_frame < 5.0

    def update_status(self, status: CameraStatus, error_message: Optional[str] = None) -> None:
        """Update camera status"""
        self.status = status
        self.error_message = error_message

    def record_frame_received(self) -> None:
        """Record that a frame was received"""
        self.last_frame_time = datetime.now()
        self.frame_count += 1

    def increment_connection_attempts(self) -> None:
        """Increment connection attempt counter"""
        self.connection_attempts += 1

    def reset_connection_attempts(self) -> None:
        """Reset connection attempt counter"""
        self.connection_attempts = 0

    def should_retry_connection(self) -> bool:
        """Check if should retry connection based on attempts"""
        return self.connection_attempts < self.config.retry_attempts

    def get_metrics(self) -> Dict[str, Any]:
        """Get camera metrics"""
        return {
            "id": self.config.id,
            "name": self.config.name,
            "status": self.status.value,
            "is_healthy": self.is_healthy,
            "frame_count": self.frame_count,
            "fps_actual": self.fps_actual,
            "connection_attempts": self.connection_attempts,
            "last_frame_time": self.last_frame_time.isoformat() if self.last_frame_time else None,
            "error_message": self.error_message
        }