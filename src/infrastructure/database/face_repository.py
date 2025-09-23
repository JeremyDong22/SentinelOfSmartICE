# Created: 2025-09-23 - Face database repository extracted from monolithic architecture
# Feature: SQLite database operations for face recognition and customer tracking

import logging
import sqlite3
import threading
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime
import numpy as np
import os

from ...core.domain.face import Face, FaceMatch
from ...core.domain.customer import Customer

logger = logging.getLogger(__name__)


class FaceRepository:
    """Repository for face data storage and retrieval"""

    def __init__(self, db_path: str = "db/temp_faces.db", enable_wal: bool = True):
        self.db_path = db_path
        self.enable_wal = enable_wal
        self.conn: Optional[sqlite3.Connection] = None
        self.db_lock = threading.Lock()
        self._initialized = False

    def initialize(self) -> bool:
        """Initialize the database and create tables"""
        try:
            # Ensure database directory exists
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

            self.conn = sqlite3.connect(
                self.db_path,
                check_same_thread=False,
                timeout=30.0
            )

            # Enable WAL mode for better concurrency
            if self.enable_wal:
                self.conn.execute("PRAGMA journal_mode=WAL")
                logger.info("✅ WAL mode enabled for database")

            # Set other performance optimizations
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.execute("PRAGMA cache_size=10000")
            self.conn.execute("PRAGMA temp_store=MEMORY")

            # Create tables
            self._create_tables()
            self._initialized = True

            logger.info(f"✅ Face database initialized at {self.db_path}")
            return True

        except Exception as e:
            logger.error(f"❌ Database initialization error: {e}")
            return False

    def _create_tables(self) -> None:
        """Create database tables"""
        with self.db_lock:
            cursor = self.conn.cursor()

            # Faces table for storing face embeddings and metadata
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS faces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    face_id TEXT UNIQUE NOT NULL,
                    embedding BLOB NOT NULL,
                    first_seen TIMESTAMP NOT NULL,
                    last_seen TIMESTAMP NOT NULL,
                    visit_count INTEGER DEFAULT 1,
                    confidence_sum REAL DEFAULT 0.0,
                    avg_confidence REAL DEFAULT 0.0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            # Create indexes for better performance
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_faces_face_id ON faces(face_id)
            ''')
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_faces_last_seen ON faces(last_seen)
            ''')

            # Detections table for storing individual detection events
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    face_id TEXT NOT NULL,
                    detection_confidence REAL NOT NULL,
                    similarity_score REAL,
                    bounding_box_x INTEGER,
                    bounding_box_y INTEGER,
                    bounding_box_width INTEGER,
                    bounding_box_height INTEGER,
                    detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (face_id) REFERENCES faces(face_id)
                )
            ''')

            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_detections_face_id ON detections(face_id)
            ''')
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_detections_detected_at ON detections(detected_at)
            ''')

            self.conn.commit()

    def cosine_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate cosine similarity between two embeddings"""
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(dot_product / (norm1 * norm2))

    def find_matching_face(self, embedding: np.ndarray, threshold: float = 0.6) -> Tuple[Optional[FaceMatch], float]:
        """Find if face matches any known face in database"""
        if not self._initialized:
            return None, 0.0

        try:
            with self.db_lock:
                cursor = self.conn.cursor()
                cursor.execute('''
                    SELECT face_id, embedding, avg_confidence, visit_count
                    FROM faces
                    ORDER BY last_seen DESC
                ''')
                results = cursor.fetchall()

                best_match = None
                best_similarity = 0.0

                for face_id, stored_embedding_blob, avg_conf, visit_count in results:
                    stored_embedding = np.frombuffer(stored_embedding_blob, dtype=np.float32)
                    similarity = self.cosine_similarity(embedding, stored_embedding)

                    if similarity > threshold and similarity > best_similarity:
                        best_similarity = similarity
                        best_match = FaceMatch(
                            face_id=face_id,
                            similarity=similarity,
                            avg_confidence=avg_conf,
                            visit_count=visit_count
                        )

                return best_match, best_similarity

        except Exception as e:
            logger.error(f"❌ Face matching error: {e}")
            return None, 0.0

    def add_new_face(self, face: Face) -> str:
        """Add a new face to the database"""
        if not self._initialized:
            return ""

        try:
            face_id = f"CUSTOMER_{int(face.timestamp * 1000)}"
            embedding_blob = face.embedding.tobytes()

            with self.db_lock:
                cursor = self.conn.cursor()
                cursor.execute('''
                    INSERT INTO faces (
                        face_id, embedding, first_seen, last_seen,
                        visit_count, confidence_sum, avg_confidence
                    ) VALUES (?, ?, ?, ?, 1, ?, ?)
                ''', (
                    face_id, embedding_blob, face.timestamp, face.timestamp,
                    face.confidence, face.confidence
                ))

                # Add detection record
                self._add_detection_record(cursor, face_id, face, 0.0)

                self.conn.commit()

            logger.debug(f"✅ Added new face: {face_id}")
            return face_id

        except Exception as e:
            logger.error(f"❌ Error adding new face: {e}")
            return ""

    def update_existing_face(self, face_id: str, face: Face, similarity: float) -> bool:
        """Update an existing face with new detection"""
        if not self._initialized:
            return False

        try:
            with self.db_lock:
                cursor = self.conn.cursor()

                # Update face record
                cursor.execute('''
                    UPDATE faces
                    SET last_seen = ?,
                        visit_count = visit_count + 1,
                        confidence_sum = confidence_sum + ?,
                        avg_confidence = (confidence_sum + ?) / (visit_count + 1)
                    WHERE face_id = ?
                ''', (face.timestamp, face.confidence, face.confidence, face_id))

                # Add detection record
                self._add_detection_record(cursor, face_id, face, similarity)

                self.conn.commit()

            logger.debug(f"✅ Updated face: {face_id}")
            return True

        except Exception as e:
            logger.error(f"❌ Error updating face: {e}")
            return False

    def _add_detection_record(self, cursor: sqlite3.Cursor, face_id: str, face: Face, similarity: float) -> None:
        """Add a detection record"""
        cursor.execute('''
            INSERT INTO detections (
                face_id, detection_confidence, similarity_score,
                bounding_box_x, bounding_box_y, bounding_box_width, bounding_box_height
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            face_id, face.confidence, similarity,
            face.bounding_box.x, face.bounding_box.y,
            face.bounding_box.width, face.bounding_box.height
        ))

    def get_customer_by_face_id(self, face_id: str) -> Optional[Customer]:
        """Get customer data by face ID"""
        if not self._initialized:
            return None

        try:
            with self.db_lock:
                cursor = self.conn.cursor()
                cursor.execute('''
                    SELECT face_id, embedding, first_seen, last_seen,
                           visit_count, confidence_sum, avg_confidence
                    FROM faces WHERE face_id = ?
                ''', (face_id,))

                result = cursor.fetchone()
                if not result:
                    return None

                face_id, embedding_blob, first_seen, last_seen, visit_count, conf_sum, avg_conf = result
                embedding = np.frombuffer(embedding_blob, dtype=np.float32)

                return Customer(
                    id=face_id,
                    face_embeddings=[embedding],
                    visit_count=visit_count,
                    confidence_sum=conf_sum,
                    first_seen=datetime.fromisoformat(first_seen) if isinstance(first_seen, str) else first_seen,
                    last_seen=datetime.fromisoformat(last_seen) if isinstance(last_seen, str) else last_seen
                )

        except Exception as e:
            logger.error(f"❌ Error getting customer: {e}")
            return None

    def get_all_customers(self) -> List[Customer]:
        """Get all customers from database"""
        if not self._initialized:
            return []

        try:
            with self.db_lock:
                cursor = self.conn.cursor()
                cursor.execute('''
                    SELECT face_id, embedding, first_seen, last_seen,
                           visit_count, confidence_sum, avg_confidence
                    FROM faces ORDER BY last_seen DESC
                ''')

                customers = []
                for row in cursor.fetchall():
                    face_id, embedding_blob, first_seen, last_seen, visit_count, conf_sum, avg_conf = row
                    embedding = np.frombuffer(embedding_blob, dtype=np.float32)

                    customer = Customer(
                        id=face_id,
                        face_embeddings=[embedding],
                        visit_count=visit_count,
                        confidence_sum=conf_sum,
                        first_seen=datetime.fromisoformat(first_seen) if isinstance(first_seen, str) else first_seen,
                        last_seen=datetime.fromisoformat(last_seen) if isinstance(last_seen, str) else last_seen
                    )
                    customers.append(customer)

                return customers

        except Exception as e:
            logger.error(f"❌ Error getting all customers: {e}")
            return []

    def get_database_stats(self) -> Dict[str, Any]:
        """Get database statistics"""
        if not self._initialized:
            return {"error": "Database not initialized"}

        try:
            with self.db_lock:
                cursor = self.conn.cursor()

                # Get face count
                cursor.execute("SELECT COUNT(*) FROM faces")
                face_count = cursor.fetchone()[0]

                # Get detection count
                cursor.execute("SELECT COUNT(*) FROM detections")
                detection_count = cursor.fetchone()[0]

                # Get most recent detection
                cursor.execute("SELECT MAX(detected_at) FROM detections")
                last_detection = cursor.fetchone()[0]

                return {
                    "face_count": face_count,
                    "detection_count": detection_count,
                    "last_detection": last_detection,
                    "db_path": self.db_path,
                    "wal_enabled": self.enable_wal
                }

        except Exception as e:
            logger.error(f"❌ Error getting database stats: {e}")
            return {"error": str(e)}

    def clear_database(self) -> bool:
        """Clear all data from database"""
        if not self._initialized:
            return False

        try:
            with self.db_lock:
                cursor = self.conn.cursor()
                cursor.execute("DELETE FROM detections")
                cursor.execute("DELETE FROM faces")
                self.conn.commit()

            logger.info("✅ Database cleared")
            return True

        except Exception as e:
            logger.error(f"❌ Error clearing database: {e}")
            return False

    def close(self) -> None:
        """Close database connection"""
        if self.conn:
            self.conn.close()
            self._initialized = False
            logger.info("Database connection closed")