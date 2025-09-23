# Created: 2025-09-23 - Customer domain entity extracted from monolithic architecture
# Feature: Customer tracking and recognition domain model

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional
import numpy as np
from .face import Face


@dataclass
class Customer:
    """Customer tracking domain entity"""
    id: str
    face_embeddings: List[np.ndarray] = field(default_factory=list)
    visit_count: int = 0
    confidence_sum: float = 0.0
    first_seen: Optional[datetime] = None
    last_seen: Optional[datetime] = None

    @property
    def avg_confidence(self) -> float:
        """Calculate average confidence for this customer"""
        if self.visit_count == 0:
            return 0.0
        return self.confidence_sum / self.visit_count

    def add_face_detection(self, face: Face) -> None:
        """Add a new face detection for this customer"""
        if self.first_seen is None:
            self.first_seen = face.timestamp

        self.last_seen = face.timestamp
        self.visit_count += 1
        self.confidence_sum += face.confidence
        self.face_embeddings.append(face.embedding)

    def update_visit(self, detection_confidence: float, timestamp: datetime) -> None:
        """Update customer visit information"""
        self.visit_count += 1
        self.confidence_sum += detection_confidence
        self.last_seen = timestamp

    def get_best_embedding(self) -> Optional[np.ndarray]:
        """Get the face embedding with highest confidence"""
        if not self.face_embeddings:
            return None
        # For now, return the most recent embedding
        # Could be enhanced to return the one with highest confidence
        return self.face_embeddings[-1]

    def is_frequent_visitor(self, threshold: int = 3) -> bool:
        """Check if this customer is a frequent visitor"""
        return self.visit_count >= threshold

    def days_since_last_visit(self) -> Optional[int]:
        """Calculate days since last visit"""
        if self.last_seen is None:
            return None
        return (datetime.now() - self.last_seen).days