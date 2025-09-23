# Created: 2025-09-23 - InsightFace detector extracted from monolithic architecture
# Feature: Face detection and recognition using InsightFace with GPU acceleration

import logging
from typing import List, Optional, Tuple, Dict, Any
import numpy as np
import cv2
import time
from dataclasses import dataclass

from ...core.domain.face import Face, BoundingBox
from .gpu_manager import GPUManager

logger = logging.getLogger(__name__)


@dataclass
class DetectionResult:
    """Face detection result"""
    faces: List[Face]
    detection_time_ms: float
    frame_processed: bool


class InsightFaceDetector:
    """InsightFace-based face detection and recognition"""

    def __init__(self, gpu_manager: GPUManager):
        self.gpu_manager = gpu_manager
        self.face_analyzer = None
        self.detection_count = 0
        self.total_detection_time = 0.0
        self.last_detection_time = 0.0

    def initialize(self, model_name: str = "buffalo_l", det_size: Tuple[int, int] = (640, 640)) -> bool:
        """Initialize the InsightFace analyzer"""
        try:
            logger.info(f"🚀 Initializing InsightFace detector with model: {model_name}")

            import insightface

            # Get providers from GPU manager
            providers = self.gpu_manager.get_gpu_providers()
            context_id = self.gpu_manager.get_context_id()

            logger.info(f"Using providers: {providers}")

            self.face_analyzer = insightface.app.FaceAnalysis(
                providers=providers
            )
            self.face_analyzer.prepare(ctx_id=context_id, det_size=det_size)

            if self.gpu_manager.is_gpu_available():
                logger.info("🚀 GPU-accelerated InsightFace initialized!")
            else:
                logger.info("✅ CPU-only InsightFace initialized")

            return True

        except Exception as e:
            logger.error(f"❌ InsightFace initialization failed: {e}")
            return False

    def detect_faces(
        self,
        frame: np.ndarray,
        confidence_threshold: float = 0.7,
        max_faces: int = 10
    ) -> DetectionResult:
        """Detect faces in frame and return Face objects"""

        if not self.face_analyzer:
            logger.warning("Face analyzer not initialized")
            return DetectionResult([], 0.0, False)

        try:
            start_time = time.time()

            # Perform face detection
            detected_faces = self.face_analyzer.get(frame)
            detection_time_ms = (time.time() - start_time) * 1000

            # Update metrics
            self.detection_count += 1
            self.total_detection_time += detection_time_ms
            self.last_detection_time = detection_time_ms

            # Convert to domain objects
            faces = []
            for i, detected_face in enumerate(detected_faces[:max_faces]):

                # Filter by confidence threshold
                if detected_face.det_score < confidence_threshold:
                    continue

                # Extract bounding box
                bbox_coords = detected_face.bbox.astype(int)
                bounding_box = BoundingBox(
                    x=bbox_coords[0],
                    y=bbox_coords[1],
                    width=bbox_coords[2] - bbox_coords[0],
                    height=bbox_coords[3] - bbox_coords[1]
                )

                # Extract embedding (use normed_embedding if available)
                embedding = (
                    detected_face.normed_embedding
                    if hasattr(detected_face, 'normed_embedding')
                    else detected_face.embedding
                )

                # Create Face domain object
                face = Face(
                    id=f"detected_{i}_{int(time.time() * 1000)}",  # Unique ID
                    embedding=embedding,
                    confidence=float(detected_face.det_score),
                    bounding_box=bounding_box,
                    timestamp=time.time()
                )

                faces.append(face)

            logger.debug(f"Detected {len(faces)} faces in {detection_time_ms:.1f}ms")

            return DetectionResult(
                faces=faces,
                detection_time_ms=detection_time_ms,
                frame_processed=True
            )

        except Exception as e:
            logger.error(f"❌ Face detection error: {e}")
            return DetectionResult([], 0.0, False)

    def get_average_detection_time(self) -> float:
        """Get average detection time in milliseconds"""
        if self.detection_count == 0:
            return 0.0
        return self.total_detection_time / self.detection_count

    def get_detection_metrics(self) -> Dict[str, Any]:
        """Get face detection performance metrics"""
        avg_time = self.get_average_detection_time()

        return {
            "detection_count": self.detection_count,
            "last_detection_time_ms": self.last_detection_time,
            "average_detection_time_ms": avg_time,
            "total_detection_time_ms": self.total_detection_time,
            "detections_per_second": 1000 / avg_time if avg_time > 0 else 0,
            "gpu_enabled": self.gpu_manager.is_gpu_available(),
            "status": "optimal" if avg_time < 50 else "slow" if avg_time < 100 else "very_slow"
        }

    def reset_metrics(self) -> None:
        """Reset detection metrics"""
        self.detection_count = 0
        self.total_detection_time = 0.0
        self.last_detection_time = 0.0
        logger.info("Detection metrics reset")

    def is_ready(self) -> bool:
        """Check if detector is ready for processing"""
        return self.face_analyzer is not None

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        if not self.face_analyzer:
            return {"status": "not_initialized"}

        return {
            "status": "ready",
            "gpu_enabled": self.gpu_manager.is_gpu_available(),
            "providers": self.gpu_manager.get_gpu_providers(),
            "context_id": self.gpu_manager.get_context_id(),
            "detection_count": self.detection_count
        }

    def benchmark_performance(self, frame: np.ndarray, iterations: int = 10) -> Dict[str, float]:
        """Benchmark detection performance"""
        logger.info(f"Running performance benchmark with {iterations} iterations...")

        if not self.is_ready():
            return {"error": "Detector not ready"}

        times = []
        for i in range(iterations):
            start = time.time()
            result = self.detect_faces(frame)
            times.append((time.time() - start) * 1000)

        return {
            "min_time_ms": min(times),
            "max_time_ms": max(times),
            "avg_time_ms": sum(times) / len(times),
            "std_time_ms": np.std(times),
            "fps_estimate": 1000 / (sum(times) / len(times)),
            "iterations": iterations
        }