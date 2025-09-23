# Created: 2025-09-23 - Dependency injection container for modular architecture
# Feature: IoC container for managing dependencies across the application

import logging
from typing import Optional, Dict, Any
from functools import lru_cache

from .settings import Settings, get_settings
from ...core.domain.camera import Camera, CameraConfig
from ...core.services.face_recognition_service import FaceRecognitionService
from ...infrastructure.ai.gpu_manager import GPUManager
from ...infrastructure.ai.insightface_detector import InsightFaceDetector
from ...infrastructure.database.face_repository import FaceRepository
from ...infrastructure.camera.rtsp_manager import RTSPManager

logger = logging.getLogger(__name__)


class Container:
    """Dependency injection container for SentinelOfSmartICE"""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._instances: Dict[str, Any] = {}
        self._initialized = False

    @property
    def gpu_manager(self) -> GPUManager:
        """Get GPU manager singleton"""
        if "gpu_manager" not in self._instances:
            self._instances["gpu_manager"] = GPUManager()
        return self._instances["gpu_manager"]

    @property
    def face_detector(self) -> InsightFaceDetector:
        """Get face detector singleton"""
        if "face_detector" not in self._instances:
            detector = InsightFaceDetector(self.gpu_manager)
            self._instances["face_detector"] = detector
        return self._instances["face_detector"]

    @property
    def face_repository(self) -> FaceRepository:
        """Get face repository singleton"""
        if "face_repository" not in self._instances:
            repository = FaceRepository(
                db_path=self.settings.database.db_path,
                enable_wal=self.settings.database.enable_wal
            )
            self._instances["face_repository"] = repository
        return self._instances["face_repository"]

    @property
    def face_recognition_service(self) -> FaceRecognitionService:
        """Get face recognition service singleton"""
        if "face_recognition_service" not in self._instances:
            service = FaceRecognitionService(
                face_detector=self.face_detector,
                face_repository=self.face_repository,
                similarity_threshold=self.settings.face_recognition.similarity_threshold
            )
            self._instances["face_recognition_service"] = service
        return self._instances["face_recognition_service"]

    def get_primary_camera(self) -> Camera:
        """Get primary camera instance"""
        config = CameraConfig(
            id="primary",
            name="Primary Camera",
            rtsp_url=self.settings.camera.primary_rtsp_url,
            timeout=self.settings.camera.connection_timeout,
            retry_attempts=self.settings.camera.retry_attempts
        )
        return Camera(config=config)

    def get_camera_manager(self, camera: Camera) -> RTSPManager:
        """Get camera manager for specific camera"""
        camera_key = f"camera_manager_{camera.config.id}"
        if camera_key not in self._instances:
            self._instances[camera_key] = RTSPManager(camera)
        return self._instances[camera_key]

    def get_all_cameras(self) -> Dict[str, Camera]:
        """Get all configured cameras"""
        cameras = {}

        # Primary camera
        cameras["primary"] = Camera(config=CameraConfig(
            id="primary",
            name="Primary Camera",
            rtsp_url=self.settings.camera.primary_rtsp_url,
            timeout=self.settings.camera.connection_timeout,
            retry_attempts=self.settings.camera.retry_attempts
        ))

        # Camera 1
        cameras["camera1"] = Camera(config=CameraConfig(
            id="camera1",
            name="Camera 1",
            rtsp_url=self.settings.camera.camera_1_url,
            timeout=self.settings.camera.connection_timeout,
            retry_attempts=self.settings.camera.retry_attempts
        ))

        # Camera 2
        cameras["camera2"] = Camera(config=CameraConfig(
            id="camera2",
            name="Camera 2",
            rtsp_url=self.settings.camera.camera_2_url,
            timeout=self.settings.camera.connection_timeout,
            retry_attempts=self.settings.camera.retry_attempts
        ))

        return cameras

    async def initialize(self) -> bool:
        """Initialize all components"""
        if self._initialized:
            return True

        try:
            logger.info("🚀 Initializing SentinelOfSmartICE container...")

            # Initialize GPU manager
            if not self.gpu_manager.initialize_gpu():
                logger.warning("⚠️ GPU manager initialization failed, continuing with CPU")

            # Initialize face detector
            if not self.face_detector.initialize(
                model_name=self.settings.face_recognition.model_name,
                det_size=self.settings.face_recognition.det_size
            ):
                logger.error("❌ Face detector initialization failed")
                return False

            # Initialize face repository
            if not self.face_repository.initialize():
                logger.error("❌ Face repository initialization failed")
                return False

            self._initialized = True
            logger.info("✅ Container initialized successfully")
            return True

        except Exception as e:
            logger.error(f"❌ Container initialization failed: {e}")
            return False

    def get_system_status(self) -> Dict[str, Any]:
        """Get overall system status"""
        status = {
            "initialized": self._initialized,
            "components": {}
        }

        # GPU status
        status["components"]["gpu"] = self.gpu_manager.get_metrics()

        # Face detector status
        if self.face_detector.is_ready():
            status["components"]["face_detector"] = self.face_detector.get_model_info()
        else:
            status["components"]["face_detector"] = {"status": "not_ready"}

        # Database status
        status["components"]["database"] = self.face_repository.get_database_stats()

        # Face recognition service status
        if "face_recognition_service" in self._instances:
            status["components"]["face_recognition"] = self.face_recognition_service.get_service_health()

        # Overall health
        status["healthy"] = (
            self._initialized and
            self.face_detector.is_ready() and
            self.face_repository._initialized
        )

        return status

    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get performance metrics for all components"""
        metrics = {}

        # GPU metrics
        metrics["gpu"] = self.gpu_manager.get_metrics()

        # Detection metrics
        if self.face_detector.is_ready():
            metrics["face_detection"] = self.face_detector.get_detection_metrics()

        # Recognition service metrics
        if "face_recognition_service" in self._instances:
            metrics["face_recognition"] = self.face_recognition_service.get_recognition_metrics()

        return metrics

    def update_settings(self, **kwargs) -> None:
        """Update settings and reconfigure components"""
        logger.info("🔄 Updating container settings...")

        # Update face recognition threshold
        if "similarity_threshold" in kwargs:
            threshold = kwargs["similarity_threshold"]
            if "face_recognition_service" in self._instances:
                self.face_recognition_service.update_similarity_threshold(threshold)

        # Update other settings as needed
        for key, value in kwargs.items():
            if hasattr(self.settings.face_recognition, key):
                setattr(self.settings.face_recognition, key, value)
            elif hasattr(self.settings.video, key):
                setattr(self.settings.video, key, value)

        logger.info("✅ Settings updated")

    def reset_all_metrics(self) -> None:
        """Reset metrics for all components"""
        self.face_detector.reset_metrics()
        if "face_recognition_service" in self._instances:
            self.face_recognition_service.reset_metrics()
        logger.info("📊 All metrics reset")

    def cleanup(self) -> None:
        """Clean up all resources"""
        logger.info("🧹 Cleaning up container resources...")

        # Close database connections
        if "face_repository" in self._instances:
            self.face_repository.close()

        # Stop camera managers
        for key, instance in self._instances.items():
            if key.startswith("camera_manager_"):
                instance.disconnect()

        self._instances.clear()
        self._initialized = False
        logger.info("✅ Container cleanup completed")

    def __del__(self):
        """Cleanup on deletion"""
        self.cleanup()


# Global container instance
_container: Optional[Container] = None


def get_container(settings: Optional[Settings] = None) -> Container:
    """Get global container instance"""
    global _container
    if _container is None:
        _container = Container(settings)
    return _container


def reset_container() -> None:
    """Reset global container (mainly for testing)"""
    global _container
    if _container:
        _container.cleanup()
    _container = None