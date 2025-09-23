# Database Infrastructure Agent
# Updated: 2025-09-23 - SQLite face recognition database with WAL optimization

## Responsibilities
This module manages the SQLite database for face embeddings and customer tracking data.

### Key Components
- **FaceRepository**: Repository pattern for face data persistence
- **SQLite with WAL**: Write-Ahead Logging for better concurrency
- **Face Embeddings**: 512-dimensional vector storage as BLOB
- **Customer Tracking**: Visit counts, timestamps, confidence metrics

## Database Schema
### faces Table
- `id`: Primary key (auto-increment)
- `face_id`: Unique customer identifier
- `embedding`: Face vector as BLOB (512 float32 values)
- `first_seen`: First detection timestamp
- `last_seen`: Most recent detection timestamp
- `visit_count`: Number of visits
- `confidence_sum`: Sum of detection confidences
- `avg_confidence`: Average confidence score

### detections Table
- `id`: Primary key (auto-increment)
- `face_id`: Foreign key to faces table
- `detection_confidence`: Individual detection confidence
- `similarity_score`: Face matching similarity
- `bounding_box_*`: Face location coordinates
- `detected_at`: Detection timestamp

## Performance Optimizations
### WAL Mode Benefits
- Better concurrency for read/write operations
- Reduced blocking between detection and web interface
- Improved reliability and crash recovery
- Better performance for frequent writes

### Indexing Strategy
- `idx_faces_face_id`: Fast customer lookup
- `idx_faces_last_seen`: Recent customer queries
- `idx_detections_face_id`: Detection history lookup
- `idx_detections_detected_at`: Time-based queries

## Common Tasks
- Adding new face embeddings and customer records
- Implementing efficient similarity search algorithms
- Optimizing database queries for better performance
- Managing database growth and archival strategies

## Similarity Search
### Cosine Similarity
- Primary metric for face matching
- Computed in-memory using numpy operations
- Threshold-based filtering (default: 0.6)
- Best match selection from all stored embeddings

### Performance Considerations
- Linear search through all embeddings (O(n))
- Consider vector databases for larger datasets
- Embedding normalization for consistent similarity
- Caching frequently accessed embeddings

## Data Management
### Customer Lifecycle
1. **New Detection**: Create new face record with embedding
2. **Matching**: Compare against existing embeddings
3. **Update**: Increment visit count and update timestamps
4. **Maintenance**: Archive old data and optimize database

### Data Integrity
- Unique constraints on face_id
- Foreign key relationships between tables
- Transaction management for consistency
- Error handling and rollback strategies

## Monitoring and Metrics
- Database size and growth tracking
- Query performance monitoring
- Connection pool utilization
- WAL checkpoint frequency

## Example Usage
```python
from src.infrastructure.database.face_repository import FaceRepository

# Initialize repository
repo = FaceRepository(db_path="db/temp_faces.db", enable_wal=True)
repo.initialize()

# Find matching face
match, similarity = repo.find_matching_face(embedding, threshold=0.6)

# Add new face
if match:
    repo.update_existing_face(match.face_id, face, similarity)
else:
    face_id = repo.add_new_face(face)
```

## Configuration
- Database path and filename
- WAL mode enabling/disabling
- Connection timeout settings
- Cache size and memory optimization

## Backup and Recovery
- WAL files and main database backup
- Point-in-time recovery capabilities
- Database integrity checking
- Migration strategies for schema updates

## Troubleshooting
### Common Issues
1. **Database Locked**: Check for competing connections
2. **Slow Queries**: Analyze query plans and add indexes
3. **Large Database**: Implement archival and cleanup strategies
4. **Corruption**: Use SQLite integrity checks and repair tools

### Performance Tuning
- PRAGMA settings optimization
- Connection pooling strategies
- Query optimization techniques
- Index usage analysis