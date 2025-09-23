# Created: 2025-09-23 - Face recognition service extracted from monolithic architecture
# Feature: Core face recognition and customer tracking business logic

import logging
from typing import List, Optional, Tuple, Dict, Any
import numpy as np
import time
from datetime import datetime

from ..domain.face import Face, FaceMatch
from ..domain.customer import Customer
from ...infrastructure.ai.insightface_detector import InsightFaceDetector, DetectionResult
from ...infrastructure.database.face_repository import FaceRepository

logger = logging.getLogger(__name__)


class FaceRecognitionService:
    """Core service for face recognition and customer tracking"""

    def __init__(
        self,
        face_detector: InsightFaceDetector,
        face_repository: FaceRepository,
        similarity_threshold: float = 0.6
    ):
        self.face_detector = face_detector
        self.face_repository = face_repository
        self.similarity_threshold = similarity_threshold

        # Service metrics
        self.total_faces_processed = 0
        self.total_customers_identified = 0
        self.new_customers_added = 0
        self.returning_customers_identified = 0

    def process_frame(
        self,
        frame: np.ndarray,
        confidence_threshold: float = 0.7,
        max_faces: int = 10
    ) -> Tuple[List[Face], List[Dict[str, Any]]]:
        """Process frame for face detection and recognition"""

        # Detect faces in frame
        detection_result = self.face_detector.detect_faces(
            frame, confidence_threshold, max_faces
        )

        if not detection_result.frame_processed:
            return [], []

        recognition_results = []

        for face in detection_result.faces:
            self.total_faces_processed += 1

            # Find matching customer
            match, similarity = self.face_repository.find_matching_face(
                face.embedding, self.similarity_threshold
            )

            if match and match.is_confident_match(self.similarity_threshold):
                # Existing customer
                face_id = match.face_id
                is_returning = True
                self.returning_customers_identified += 1

                # Update existing customer record
                updated_face = Face(
                    id=face_id,
                    embedding=face.embedding,
                    confidence=face.confidence,
                    bounding_box=face.bounding_box,
                    timestamp=datetime.now()
                )

                self.face_repository.update_existing_face(face_id, updated_face, similarity)

            else:
                # New customer
                face_id = self.face_repository.add_new_face(face)
                is_returning = False
                similarity = 0.0
                self.new_customers_added += 1
                self.total_customers_identified += 1

            # Create result
            result = {
                'face_id': face_id,
                'similarity': float(similarity),
                'is_returning': is_returning,
                'confidence': float(face.confidence),
                'bounding_box': {
                    'x': face.bounding_box.x,
                    'y': face.bounding_box.y,
                    'width': face.bounding_box.width,
                    'height': face.bounding_box.height
                },
                'timestamp': face.timestamp
            }
            recognition_results.append(result)

            # Update face ID in the Face object
            face.id = face_id

        return detection_result.faces, recognition_results

    def identify_customer(self, face: Face) -> Tuple[Optional[str], float, bool]:
        """Identify a customer from a face"""
        match, similarity = self.face_repository.find_matching_face(
            face.embedding, self.similarity_threshold
        )

        if match and match.is_confident_match(self.similarity_threshold):
            return match.face_id, similarity, True
        else:
            # Add as new customer
            face_id = self.face_repository.add_new_face(face)
            return face_id, 0.0, False

    def get_customer_by_id(self, face_id: str) -> Optional[Customer]:
        """Get customer information by face ID"""
        return self.face_repository.get_customer_by_face_id(face_id)

    def get_all_customers(self) -> List[Customer]:
        """Get all known customers"""
        return self.face_repository.get_all_customers()

    def get_frequent_customers(self, min_visits: int = 3) -> List[Customer]:
        """Get customers with minimum number of visits"""
        all_customers = self.get_all_customers()
        return [c for c in all_customers if c.is_frequent_visitor(min_visits)]

    def get_recent_customers(self, days: int = 7) -> List[Customer]:
        """Get customers seen within the last N days"""
        all_customers = self.get_all_customers()
        recent = []

        for customer in all_customers:
            days_since_visit = customer.days_since_last_visit()
            if days_since_visit is not None and days_since_visit <= days:
                recent.append(customer)

        return recent

    def update_similarity_threshold(self, threshold: float) -> None:
        """Update the similarity threshold for face matching"""
        if 0.0 <= threshold <= 1.0:
            self.similarity_threshold = threshold
            logger.info(f"Updated similarity threshold to {threshold}")
        else:
            logger.warning(f"Invalid threshold value: {threshold}")

    def get_recognition_metrics(self) -> Dict[str, Any]:
        """Get face recognition service metrics"""
        detector_metrics = self.face_detector.get_detection_metrics()
        db_stats = self.face_repository.get_database_stats()

        return {
            # Service metrics
            "total_faces_processed": self.total_faces_processed,
            "total_customers_identified": self.total_customers_identified,
            "new_customers_added": self.new_customers_added,
            "returning_customers_identified": self.returning_customers_identified,

            # Configuration
            "similarity_threshold": self.similarity_threshold,

            # Detector metrics
            "detection_metrics": detector_metrics,

            # Database stats
            "database_stats": db_stats,

            # Performance ratios
            "return_customer_ratio": (
                self.returning_customers_identified / max(self.total_faces_processed, 1)
            ),
            "new_customer_ratio": (
                self.new_customers_added / max(self.total_faces_processed, 1)
            )
        }

    def reset_metrics(self) -> None:
        """Reset service metrics"""
        self.total_faces_processed = 0
        self.total_customers_identified = 0
        self.new_customers_added = 0
        self.returning_customers_identified = 0
        self.face_detector.reset_metrics()
        logger.info("Face recognition service metrics reset")

    def clear_customer_database(self) -> bool:
        """Clear all customer data"""
        success = self.face_repository.clear_database()
        if success:
            self.reset_metrics()
            logger.info("Customer database cleared")
        return success

    def benchmark_recognition(self, frame: np.ndarray, iterations: int = 10) -> Dict[str, Any]:
        """Benchmark face recognition performance"""
        logger.info(f"Running recognition benchmark with {iterations} iterations...")

        times = []
        face_counts = []

        for i in range(iterations):
            start_time = time.time()
            faces, results = self.process_frame(frame)
            processing_time = (time.time() - start_time) * 1000  # ms

            times.append(processing_time)
            face_counts.append(len(faces))

        avg_time = sum(times) / len(times)
        avg_faces = sum(face_counts) / len(face_counts)

        return {
            "iterations": iterations,
            "avg_processing_time_ms": avg_time,
            "min_processing_time_ms": min(times),
            "max_processing_time_ms": max(times),
            "avg_faces_per_frame": avg_faces,
            "estimated_fps": 1000 / avg_time if avg_time > 0 else 0,
            "detector_benchmark": self.face_detector.benchmark_performance(frame, iterations)
        }

    def get_service_health(self) -> Dict[str, Any]:
        """Get service health status"""
        health = {
            "healthy": True,
            "issues": [],
            "recommendations": []
        }

        # Check detector readiness
        if not self.face_detector.is_ready():
            health["healthy"] = False
            health["issues"].append("Face detector not ready")
            health["recommendations"].append("Initialize face detector")

        # Check database connection
        if not self.face_repository._initialized:
            health["healthy"] = False
            health["issues"].append("Database not initialized")
            health["recommendations"].append("Initialize database connection")

        # Check performance
        detector_metrics = self.face_detector.get_detection_metrics()
        if detector_metrics.get("status") == "very_slow":
            health["issues"].append("Slow face detection performance")
            health["recommendations"].append("Check GPU acceleration or reduce detection frequency")

        return health