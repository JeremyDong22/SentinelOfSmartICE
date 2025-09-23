# Created: 2025-09-23 - Face domain entity extracted from monolithic architecture
# Feature: Core face detection and recognition domain model

from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class BoundingBox:
    """Value object representing a face bounding box"""
    x: int
    y: int
    width: int
    height: int

    def center(self) -> Tuple[int, int]:
        """Get the center point of the bounding box"""
        return (self.x + self.width // 2, self.y + self.height // 2)

    def area(self) -> int:
        """Get the area of the bounding box"""
        return self.width * self.height


@dataclass
class Face:
    """Face detection domain entity"""
    id: str
    embedding: np.ndarray
    confidence: float
    bounding_box: BoundingBox
    timestamp: datetime

    def similarity_to(self, other: 'Face') -> float:
        """Calculate cosine similarity between faces"""
        dot_product = np.dot(self.embedding, other.embedding)
        norm1 = np.linalg.norm(self.embedding)
        norm2 = np.linalg.norm(other.embedding)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)

    def is_similar_to(self, other: 'Face', threshold: float = 0.6) -> bool:
        """Check if this face is similar to another face"""
        return self.similarity_to(other) >= threshold

    def normalize_embedding(self) -> 'Face':
        """Return a new Face with normalized embedding"""
        normalized_embedding = self.embedding / np.linalg.norm(self.embedding)
        return Face(
            id=self.id,
            embedding=normalized_embedding,
            confidence=self.confidence,
            bounding_box=self.bounding_box,
            timestamp=self.timestamp
        )


@dataclass
class FaceMatch:
    """Value object representing a face matching result"""
    face_id: str
    similarity: float
    avg_confidence: float
    visit_count: int

    def is_confident_match(self, threshold: float = 0.6) -> bool:
        """Check if this is a confident match"""
        return self.similarity >= threshold