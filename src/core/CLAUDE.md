# Core Domain Agent Instructions
# Updated: 2025-09-23 - Face tracking domain models and business logic

## Responsibilities
This module contains the core business logic and domain models for SentinelOfSmartICE face tracking system.

### Domain Models
- **Face**: Face detection entity with embeddings and metadata
- **Customer**: Customer tracking with visit counts and recognition data
- **Camera**: Camera configuration and status management

### Business Services
- **FaceRecognitionService**: Core face recognition and customer tracking logic
- Orchestrates face detection, customer identification, and database operations
- Handles similarity thresholds and recognition parameters

## Key Patterns
- **Domain-Driven Design**: Business rules enforced in domain services
- **Immutable Entities**: Face and Customer entities are designed to be immutable where possible
- **Value Objects**: BoundingBox, FaceMatch provide structured data without identity
- **No External Dependencies**: Domain layer is pure business logic

## Common Tasks
- Implementing new face recognition algorithms
- Adding customer behavior tracking features
- Optimizing face similarity calculations
- Enhancing recognition accuracy with new metrics

## Architecture Rules
1. Domain entities should not depend on infrastructure
2. Business rules belong in domain services, not entities
3. Use value objects for complex data without identity
4. Keep domain models focused on business concepts

## Performance Considerations
- Face embeddings are 512-dimensional numpy arrays
- Cosine similarity calculations are CPU-intensive
- Customer recognition requires database lookups
- Consider caching for frequently accessed customers

## Testing Guidelines
- Unit test all business logic in isolation
- Mock infrastructure dependencies
- Test edge cases for similarity thresholds
- Verify customer tracking accuracy

## Example Usage
```python
from src.core.domain.face import Face, BoundingBox
from src.core.services.face_recognition_service import FaceRecognitionService

# Create face entity
face = Face(
    id="customer_123",
    embedding=np.random.rand(512),
    confidence=0.85,
    bounding_box=BoundingBox(10, 10, 100, 100),
    timestamp=datetime.now()
)

# Use recognition service
service = FaceRecognitionService(detector, repository)
faces, results = service.process_frame(frame)
```