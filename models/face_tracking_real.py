#!/usr/bin/env python3
"""
Real Face Tracking System with Buffalo_L Models
Version 2.0 - 2025-09-18
Implements SCRFD detection and Buffalo_L recognition using downloaded ONNX models
"""

import cv2
import numpy as np
import onnxruntime as ort
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
from collections import defaultdict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Model paths configuration
MODEL_BASE = Path(".")  # Current directory since we're in models/
BUFFALO_L_PATH = MODEL_BASE / "insightface" / "models" / "buffalo_l"
BUFFALO_L_COMPLETE = MODEL_BASE / "buffalo_l_complete"

# ============================================
# Face Detection with SCRFD
# ============================================

class SCRFDDetector:
    """SCRFD Face Detector using ONNX Runtime"""

    def __init__(self, model_path: Optional[Path] = None, conf_thresh: float = 0.3):
        """Initialize SCRFD detector

        Args:
            model_path: Path to SCRFD ONNX model
            conf_thresh: Confidence threshold for detection
        """
        if model_path is None:
            # Try multiple possible locations
            possible_paths = [
                BUFFALO_L_PATH / "det" / "det_10g.onnx",
                BUFFALO_L_COMPLETE / "det_10g.onnx",
                MODEL_BASE / "scrfd" / "scrfd_10g.onnx"
            ]
            for path in possible_paths:
                if path.exists():
                    model_path = path
                    break

            if model_path is None or not model_path.exists():
                raise FileNotFoundError(f"SCRFD model not found. Tried: {possible_paths}")

        self.model_path = model_path
        self.conf_thresh = conf_thresh

        # Initialize ONNX Runtime session
        logger.info(f"Loading SCRFD model from {model_path}")
        self.session = ort.InferenceSession(str(model_path))

        # Get input/output info
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_names = [o.name for o in self.session.get_outputs()]

        logger.info(f"SCRFD initialized - Input shape: {self.input_shape}")

        # Standard anchors for SCRFD
        self.center_cache = {}
        self._init_anchors()

    def _init_anchors(self):
        """Initialize detection anchors"""
        self.fmc = 3  # Feature map count
        self._feat_stride_fpn = [8, 16, 32]
        self._num_anchors = 2

    def detect(self, image: np.ndarray) -> List[Dict]:
        """Detect faces in image

        Args:
            image: BGR image array

        Returns:
            List of face detections with bboxes and landmarks
        """
        # Prepare input
        img_height, img_width = image.shape[:2]
        input_size = (640, 640)  # Standard SCRFD input

        # Resize and normalize
        resized = cv2.resize(image, input_size)
        blob = cv2.dnn.blobFromImage(resized, 1.0/128, input_size, (127.5, 127.5, 127.5), swapRB=True)

        # Run inference
        outputs = self.session.run(self.output_names, {self.input_name: blob})

        # Process outputs
        detections = self._process_outputs(outputs, img_width, img_height, input_size)

        return detections

    def _process_outputs(self, outputs, img_width, img_height, input_size):
        """Process SCRFD outputs to get face detections"""
        detections = []

        # SCRFD outputs: scores, bboxes, landmarks (for each FPN level)
        # Simplified processing for demo
        scores_list = outputs[::3]  # Every 3rd output is scores
        bboxes_list = outputs[1::3]  # Every 3rd+1 output is bboxes
        kpss_list = outputs[2::3] if len(outputs) > 2 else []  # Landmarks if available

        scale_w = img_width / input_size[0]
        scale_h = img_height / input_size[1]

        for idx, scores in enumerate(scores_list):
            if idx >= len(bboxes_list):
                break

            bboxes = bboxes_list[idx]

            # Flatten arrays if needed
            if scores.ndim > 1:
                scores = scores.flatten()
            if bboxes.ndim > 2:
                bboxes = bboxes.reshape(-1, 4)

            # Get valid detections
            pos_indices = np.where(scores >= self.conf_thresh)[0]

            for i in pos_indices:
                # Ensure index is within bounds
                if i >= len(bboxes):
                    continue

                score = float(scores[i].item() if hasattr(scores[i], 'item') else scores[i])
                bbox = bboxes[i]

                # Scale bbox to original image size
                x1 = int(bbox[0] * scale_w)
                y1 = int(bbox[1] * scale_h)
                x2 = int(bbox[2] * scale_w)
                y2 = int(bbox[3] * scale_h)

                # Ensure bbox is within image bounds
                x1 = max(0, min(x1, img_width))
                y1 = max(0, min(y1, img_height))
                x2 = max(0, min(x2, img_width))
                y2 = max(0, min(y2, img_height))

                detection = {
                    'bbox': [x1, y1, x2, y2],
                    'score': score,
                    'landmarks': None
                }

                # Add landmarks if available
                if idx < len(kpss_list) and kpss_list[idx] is not None:
                    kpss = kpss_list[idx]
                    if kpss.ndim > 2:
                        kpss = kpss.reshape(-1, 5, 2)
                    if i < len(kpss):
                        kps = kpss[i].reshape(-1, 2)
                        kps[:, 0] *= scale_w
                        kps[:, 1] *= scale_h
                        detection['landmarks'] = kps.astype(int).tolist()

                detections.append(detection)

        # Non-maximum suppression
        detections = self._nms(detections, 0.4)

        return detections

    def _nms(self, detections, iou_thresh):
        """Apply Non-Maximum Suppression"""
        if not detections:
            return []

        # Sort by score
        detections = sorted(detections, key=lambda x: x['score'], reverse=True)

        keep = []
        while detections:
            current = detections.pop(0)
            keep.append(current)

            # Remove overlapping detections
            detections = [d for d in detections
                         if self._compute_iou(current['bbox'], d['bbox']) < iou_thresh]

        return keep

    def _compute_iou(self, box1, box2):
        """Compute IoU between two boxes"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0

# ============================================
# Face Recognition with Buffalo_L
# ============================================

class BuffaloRecognizer:
    """Buffalo_L Face Recognition using ONNX Runtime"""

    def __init__(self, model_path: Optional[Path] = None):
        """Initialize Buffalo recognizer

        Args:
            model_path: Path to Buffalo recognition ONNX model
        """
        if model_path is None:
            # Try multiple possible locations
            possible_paths = [
                BUFFALO_L_PATH / "rec" / "w600k_r50.onnx",
                BUFFALO_L_COMPLETE / "w600k_r50.onnx",
                MODEL_BASE / "buffalo" / "w600k_r50.onnx"
            ]
            for path in possible_paths:
                if path.exists():
                    model_path = path
                    break

            if model_path is None or not model_path.exists():
                raise FileNotFoundError(f"Buffalo recognition model not found. Tried: {possible_paths}")

        self.model_path = model_path

        # Initialize ONNX Runtime session
        logger.info(f"Loading Buffalo recognition model from {model_path}")
        self.session = ort.InferenceSession(str(model_path))

        # Get input/output info
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape  # Usually (1, 3, 112, 112)
        self.output_names = [o.name for o in self.session.get_outputs()]

        logger.info(f"Buffalo recognizer initialized - Input shape: {self.input_shape}")

        # Embedding database
        self.embeddings_db = {}
        self.next_id = 1

    def extract_embedding(self, image: np.ndarray, face_bbox: List[int]) -> np.ndarray:
        """Extract face embedding from image

        Args:
            image: BGR image array
            face_bbox: Face bounding box [x1, y1, x2, y2]

        Returns:
            Face embedding vector
        """
        # Crop face
        x1, y1, x2, y2 = face_bbox
        face = image[y1:y2, x1:x2]

        # Resize to model input size
        input_size = (self.input_shape[3], self.input_shape[2])  # (width, height)
        face_resized = cv2.resize(face, input_size)

        # Normalize and prepare input
        face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
        face_norm = (face_rgb.astype(np.float32) - 127.5) / 127.5
        face_input = np.transpose(face_norm, (2, 0, 1))  # HWC to CHW
        face_input = np.expand_dims(face_input, axis=0)  # Add batch dimension

        # Run inference
        embeddings = self.session.run(self.output_names, {self.input_name: face_input})
        embedding = embeddings[0][0]  # Get first output, first batch

        # L2 normalize
        embedding = embedding / np.linalg.norm(embedding)

        return embedding

    def match_face(self, embedding: np.ndarray, threshold: float = 0.4) -> Optional[int]:
        """Match face embedding against database

        Args:
            embedding: Face embedding vector
            threshold: Similarity threshold (lower is stricter)

        Returns:
            Person ID if match found, None otherwise
        """
        best_match_id = None
        best_distance = float('inf')

        for person_id, stored_embeddings in self.embeddings_db.items():
            for stored_emb in stored_embeddings:
                # Cosine distance
                distance = 1 - np.dot(embedding, stored_emb)

                if distance < best_distance:
                    best_distance = distance
                    best_match_id = person_id

        if best_distance < threshold:
            return best_match_id

        return None

    def add_face(self, embedding: np.ndarray, person_id: Optional[int] = None) -> int:
        """Add face embedding to database

        Args:
            embedding: Face embedding vector
            person_id: Optional person ID, will generate if not provided

        Returns:
            Person ID
        """
        if person_id is None:
            person_id = self.next_id
            self.next_id += 1

        if person_id not in self.embeddings_db:
            self.embeddings_db[person_id] = []

        self.embeddings_db[person_id].append(embedding)

        return person_id

# ============================================
# Face Quality Assessment
# ============================================

class FaceQualityAssessor:
    """Assess face quality for recognition"""

    @staticmethod
    def assess(image: np.ndarray, face_bbox: List[int], landmarks: Optional[List] = None) -> Dict:
        """Assess face quality

        Args:
            image: BGR image
            face_bbox: Face bounding box
            landmarks: Optional facial landmarks

        Returns:
            Quality assessment dict
        """
        x1, y1, x2, y2 = face_bbox

        # Ensure bbox is within image bounds
        img_h, img_w = image.shape[:2]
        x1 = max(0, min(x1, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        x2 = max(x1 + 1, min(x2, img_w))
        y2 = max(y1 + 1, min(y2, img_h))

        face_width = x2 - x1
        face_height = y2 - y1

        # Size quality
        face_area = face_width * face_height
        size_score = min(1.0, face_area / 10000)  # Normalize to 100x100 as reference

        # Aspect ratio quality
        aspect_ratio = face_width / max(face_height, 1)
        aspect_score = 1.0 - abs(aspect_ratio - 1.0) * 0.5

        # Position quality (distance from image edge)
        edge_dist = min(x1, y1, img_w - x2, img_h - y2)
        position_score = min(1.0, max(0, edge_dist) / 20)

        # Blur detection (Laplacian variance)
        blur_score = 0.5  # Default if can't compute
        if face_width > 0 and face_height > 0:
            try:
                face_img = image[y1:y2, x1:x2]
                if face_img.size > 0:
                    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
                    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
                    blur_score = min(1.0, laplacian_var / 100)
            except:
                pass  # Keep default blur_score

        # Overall quality score
        overall_score = (size_score * 0.3 +
                        aspect_score * 0.2 +
                        position_score * 0.2 +
                        blur_score * 0.3)

        return {
            'overall': overall_score,
            'size': size_score,
            'aspect': aspect_score,
            'position': position_score,
            'blur': blur_score,
            'face_pixels': face_area
        }

# ============================================
# Main Face Tracking System
# ============================================

@dataclass
class TrackedFace:
    """Tracked face information"""
    track_id: int
    person_id: Optional[int]
    bbox: List[int]
    embedding: Optional[np.ndarray]
    quality: Dict
    last_seen: float
    confidence: float
    history: List[List[int]]  # Bbox history for smoothing

class FaceTrackingSystem:
    """Complete face tracking system with Buffalo_L models"""

    def __init__(self, config: Optional[Dict] = None):
        """Initialize face tracking system

        Args:
            config: Configuration dictionary
        """
        self.config = config or {}

        # Initialize components
        logger.info("Initializing Face Tracking System with Buffalo_L models...")

        try:
            self.detector = SCRFDDetector(
                conf_thresh=self.config.get('detection_threshold', 0.3)
            )
            self.recognizer = BuffaloRecognizer()
            self.quality_assessor = FaceQualityAssessor()

            logger.info("✅ All models loaded successfully!")

        except FileNotFoundError as e:
            logger.error(f"❌ Model loading failed: {e}")
            logger.info("Falling back to mock mode...")
            self.detector = None
            self.recognizer = None
            self.quality_assessor = FaceQualityAssessor()

        # Tracking state
        self.tracks = {}
        self.next_track_id = 1
        self.frame_count = 0

        # Recognition settings
        self.recognition_threshold = self.config.get('recognition_threshold', 0.4)
        self.min_quality_for_recognition = self.config.get('min_quality', 0.5)

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Process a single frame

        Args:
            frame: BGR image

        Returns:
            Annotated frame and tracking statistics
        """
        self.frame_count += 1
        current_time = time.time()

        # Detect faces
        if self.detector:
            detections = self.detector.detect(frame)
        else:
            # Mock detection for testing
            detections = self._mock_detect(frame)

        # Update tracks
        self._update_tracks(detections, frame, current_time)

        # Draw annotations
        annotated = self._draw_annotations(frame.copy())

        # Generate statistics
        stats = self._generate_stats()

        return annotated, stats

    def _mock_detect(self, frame):
        """Mock detection for testing when models aren't loaded"""
        h, w = frame.shape[:2]
        # Generate random face detection
        if self.frame_count % 30 < 15:  # Simulate periodic detection
            return [{
                'bbox': [w//3, h//3, 2*w//3, 2*h//3],
                'score': 0.95,
                'landmarks': None
            }]
        return []

    def _update_tracks(self, detections, frame, current_time):
        """Update face tracks with new detections"""
        # Match detections to existing tracks
        matched_tracks = set()

        for detection in detections:
            bbox = detection['bbox']

            # Find best matching track
            best_track_id = None
            best_iou = 0.3  # Minimum IoU threshold

            for track_id, track in self.tracks.items():
                iou = self._compute_iou(bbox, track.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_track_id = track_id

            # Quality assessment
            quality = self.quality_assessor.assess(frame, bbox, detection.get('landmarks'))

            if best_track_id:
                # Update existing track
                track = self.tracks[best_track_id]
                track.bbox = bbox
                track.quality = quality
                track.last_seen = current_time
                track.confidence = detection['score']
                track.history.append(bbox)
                if len(track.history) > 5:
                    track.history.pop(0)

                matched_tracks.add(best_track_id)

                # Try recognition if quality is good
                if (self.recognizer and
                    quality['overall'] > self.min_quality_for_recognition and
                    track.person_id is None):

                    embedding = self.recognizer.extract_embedding(frame, bbox)
                    person_id = self.recognizer.match_face(embedding, self.recognition_threshold)

                    if person_id is None:
                        # New person
                        person_id = self.recognizer.add_face(embedding)

                    track.person_id = person_id
                    track.embedding = embedding
            else:
                # Create new track
                track = TrackedFace(
                    track_id=self.next_track_id,
                    person_id=None,
                    bbox=bbox,
                    embedding=None,
                    quality=quality,
                    last_seen=current_time,
                    confidence=detection['score'],
                    history=[bbox]
                )

                self.tracks[self.next_track_id] = track
                self.next_track_id += 1

                # Try recognition for new track
                if (self.recognizer and
                    quality['overall'] > self.min_quality_for_recognition):

                    embedding = self.recognizer.extract_embedding(frame, bbox)
                    person_id = self.recognizer.match_face(embedding, self.recognition_threshold)

                    if person_id is None:
                        person_id = self.recognizer.add_face(embedding)

                    track.person_id = person_id
                    track.embedding = embedding

        # Remove old tracks
        tracks_to_remove = []
        for track_id, track in self.tracks.items():
            if track_id not in matched_tracks:
                if current_time - track.last_seen > 2.0:  # 2 second timeout
                    tracks_to_remove.append(track_id)

        for track_id in tracks_to_remove:
            del self.tracks[track_id]

    def _compute_iou(self, box1, box2):
        """Compute IoU between two boxes"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0

    def _draw_annotations(self, frame):
        """Draw tracking annotations on frame"""
        for track in self.tracks.values():
            x1, y1, x2, y2 = track.bbox

            # Color based on person ID
            if track.person_id:
                # Generate consistent color for person
                np.random.seed(track.person_id)
                color = tuple(np.random.randint(100, 255, 3).tolist())
            else:
                color = (128, 128, 128)  # Gray for unknown

            # Draw bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Draw track info
            label = f"Track {track.track_id}"
            if track.person_id:
                label = f"Person {track.person_id}"

            quality_text = f"Q: {track.quality['overall']:.2f}"
            conf_text = f"C: {track.confidence:.2f}"

            cv2.putText(frame, label, (x1, y1-25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, quality_text, (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            cv2.putText(frame, conf_text, (x1, y2+15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            # Draw quality bar
            bar_width = int((x2 - x1) * track.quality['overall'])
            cv2.rectangle(frame, (x1, y2+5), (x1+bar_width, y2+8), color, -1)

        # Draw stats
        stats_text = f"Tracks: {len(self.tracks)} | Frame: {self.frame_count}"
        cv2.putText(frame, stats_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        return frame

    def _generate_stats(self):
        """Generate tracking statistics"""
        unique_persons = set()
        for track in self.tracks.values():
            if track.person_id:
                unique_persons.add(track.person_id)

        avg_quality = 0
        if self.tracks:
            avg_quality = sum(t.quality['overall'] for t in self.tracks.values()) / len(self.tracks)

        return {
            'frame_count': self.frame_count,
            'active_tracks': len(self.tracks),
            'unique_persons': len(unique_persons),
            'average_quality': avg_quality,
            'model_status': 'Real' if self.detector else 'Mock'
        }

# ============================================
# Testing and Demo
# ============================================

def test_tracking_system():
    """Test the face tracking system with camera"""
    print("\n" + "="*60)
    print("🎯 Testing Real Face Tracking System")
    print("="*60)

    # Initialize system
    config = {
        'detection_threshold': 0.3,
        'recognition_threshold': 0.4,
        'min_quality': 0.5
    }

    tracker = FaceTrackingSystem(config)

    # Open camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Failed to open camera")
        return

    print("✅ Camera opened successfully")
    print("Press 'q' to quit, 's' to save screenshot")
    print("="*60)

    frame_times = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Process frame
        start_time = time.time()
        annotated, stats = tracker.process_frame(frame)
        process_time = time.time() - start_time
        frame_times.append(process_time)

        # Calculate FPS
        if len(frame_times) > 30:
            frame_times.pop(0)
        avg_time = sum(frame_times) / len(frame_times)
        fps = 1.0 / avg_time if avg_time > 0 else 0

        # Draw FPS
        cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Show frame
        cv2.imshow('Face Tracking - Real Models', annotated)

        # Handle keys
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            filename = f"screenshot_{int(time.time())}.png"
            cv2.imwrite(filename, annotated)
            print(f"📸 Saved screenshot: {filename}")

    cap.release()
    cv2.destroyAllWindows()

    print("\n" + "="*60)
    print("✨ Test completed!")
    if 'stats' in locals():
        print(f"Final stats: {stats}")
    print("="*60)

if __name__ == "__main__":
    test_tracking_system()