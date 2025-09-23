# Created: 2025-09-23 - Configuration management extracted from monolithic architecture
# Feature: Centralized configuration with validation and type safety

from pydantic import Field, validator
from pydantic_settings import BaseSettings
from typing import List, Dict, Any, Optional
from enum import Enum
import os


class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class ProcessingDevice(str, Enum):
    CPU = "cpu"
    CUDA = "cuda"
    AUTO = "auto"


class CameraSettings(BaseSettings):
    """Camera configuration with validation"""
    primary_rtsp_url: str = "rtsp://admin:a12345678@202.168.40.26:554/Streaming/Channels/101"
    camera_1_url: str = "rtsp://admin:123456@202.168.40.22:554/Streaming/Channels/101"
    camera_2_url: str = "rtsp://admin:a12345678@202.168.40.24:554/Streaming/Channels/102"

    connection_timeout: int = Field(default=10, ge=1, le=60)
    retry_attempts: int = Field(default=3, ge=1, le=10)
    frame_buffer_size: int = Field(default=1, ge=1, le=10)

    class Config:
        env_prefix = "CAMERA_"


class FaceRecognitionSettings(BaseSettings):
    """Face recognition configuration"""
    # RESEARCH-OPTIMIZED DEFAULTS (2025-09-23)
    confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)  # Detection confidence
    similarity_threshold: float = Field(default=0.6, ge=0.0, le=1.0)  # Face matching threshold

    device: ProcessingDevice = ProcessingDevice.AUTO
    model_name: str = "buffalo_l"
    det_size: tuple = (640, 640)

    # Performance settings
    detection_frequency: int = Field(default=2, ge=1, le=10)  # Process every N frames
    max_faces_per_frame: int = Field(default=10, ge=1, le=50)

    class Config:
        env_prefix = "FACE_"


class VideoSettings(BaseSettings):
    """Video processing configuration"""
    # RESEARCH-OPTIMIZED DEFAULTS
    quality: int = Field(default=90, ge=1, le=100)  # JPEG quality
    max_fps: int = Field(default=30, ge=1, le=60)
    fps_sleep_time: float = Field(default=0.005, ge=0.001, le=0.1)  # 5ms

    # Frame processing
    resize_width: int = Field(default=640, ge=320, le=1920)
    resize_height: int = Field(default=480, ge=240, le=1080)

    class Config:
        env_prefix = "VIDEO_"


class DatabaseSettings(BaseSettings):
    """Database configuration"""
    db_path: str = "db/temp_faces.db"
    connection_timeout: float = Field(default=30.0, ge=1.0, le=300.0)
    enable_wal: bool = True  # Write-Ahead Logging for better performance

    class Config:
        env_prefix = "DB_"


class WebSettings(BaseSettings):
    """Web interface configuration"""
    host: str = "0.0.0.0"
    port: int = Field(default=3060, ge=1024, le=65535)
    debug: bool = False
    secret_key: str = "sentinel-smartice-key-2025"

    # CORS settings
    enable_cors: bool = True
    cors_origins: List[str] = ["*"]

    class Config:
        env_prefix = "WEB_"


class PerformanceSettings(BaseSettings):
    """Performance monitoring configuration"""
    enable_metrics: bool = True
    metrics_interval: float = Field(default=1.0, ge=0.1, le=10.0)  # seconds

    # Resource limits
    max_cpu_usage: float = Field(default=80.0, ge=10.0, le=100.0)
    max_memory_usage: float = Field(default=80.0, ge=10.0, le=100.0)

    class Config:
        env_prefix = "PERF_"


class LoggingSettings(BaseSettings):
    """Logging configuration"""
    level: LogLevel = LogLevel.INFO
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    enable_file_logging: bool = True
    log_file_path: str = "logs/sentinel.log"
    max_log_size: int = Field(default=10, ge=1, le=100)  # MB
    backup_count: int = Field(default=5, ge=1, le=20)

    class Config:
        env_prefix = "LOG_"


class Settings(BaseSettings):
    """Application-wide settings"""
    # Environment
    environment: str = Field(default="development")
    debug: bool = Field(default=False)

    # Feature flags
    enable_gpu_acceleration: bool = True
    enable_face_tracking: bool = True
    enable_customer_recognition: bool = True
    enable_performance_monitoring: bool = True

    # Component settings
    camera: CameraSettings = CameraSettings()
    face_recognition: FaceRecognitionSettings = FaceRecognitionSettings()
    video: VideoSettings = VideoSettings()
    database: DatabaseSettings = DatabaseSettings()
    web: WebSettings = WebSettings()
    performance: PerformanceSettings = PerformanceSettings()
    logging: LoggingSettings = LoggingSettings()

    @validator("environment")
    def validate_environment(cls, v):
        allowed_environments = ["development", "production", "testing"]
        if v not in allowed_environments:
            raise ValueError(f"Environment must be one of {allowed_environments}")
        return v

    def is_production(self) -> bool:
        """Check if running in production"""
        return self.environment == "production"

    def is_development(self) -> bool:
        """Check if running in development"""
        return self.environment == "development"

    class Config:
        case_sensitive = False
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global settings instance
def get_settings() -> Settings:
    """Get application settings singleton"""
    if not hasattr(get_settings, "_settings"):
        get_settings._settings = Settings()
    return get_settings._settings


# Convenience functions for common camera configurations
def get_camera_configs() -> List[Dict[str, Any]]:
    """Get camera configurations as list of dictionaries"""
    settings = get_settings()
    return [
        {
            "id": "primary",
            "name": "Primary Camera",
            "rtsp_url": settings.camera.primary_rtsp_url,
            "timeout": settings.camera.connection_timeout,
            "retry_attempts": settings.camera.retry_attempts
        },
        {
            "id": "camera1",
            "name": "Camera 1",
            "rtsp_url": settings.camera.camera_1_url,
            "timeout": settings.camera.connection_timeout,
            "retry_attempts": settings.camera.retry_attempts
        },
        {
            "id": "camera2",
            "name": "Camera 2",
            "rtsp_url": settings.camera.camera_2_url,
            "timeout": settings.camera.connection_timeout,
            "retry_attempts": settings.camera.retry_attempts
        }
    ]