# Web Interface Agent
# Updated: 2025-09-23 - Real-time face tracking dashboard and API

## Responsibilities
This module provides the web interface for SentinelOfSmartICE face tracking system with real-time parameter tuning capabilities.

### Key Components
- **FaceTrackingWebApp**: Flask application for web dashboard
- **Real-time Video Streaming**: MJPEG stream with face detection overlays
- **Parameter Tuning API**: REST endpoints for live parameter adjustment
- **Performance Dashboard**: Real-time metrics and system status

## Web Interface Features
### Real-time Dashboard
- **Live Video Feed**: MJPEG streaming with face detection annotations
- **Performance Metrics**: FPS, detection time, GPU usage, face counts
- **Parameter Controls**: Collapsible panel with live adjustment sliders
- **System Status**: GPU status, camera health, recognition statistics

### Parameter Tuning
- **Face Recognition**: Similarity threshold and detection confidence
- **Video Processing**: Quality, detection frequency, performance settings
- **Real-time Updates**: 500ms debounced parameter changes
- **Research-Optimized Defaults**: Pre-configured optimal settings

## API Endpoints
### Core Endpoints
- `GET /`: Main dashboard interface
- `GET /video_feed`: MJPEG video stream
- `GET /api/stats`: Current system statistics
- `GET /api/parameters`: Current parameter values

### Parameter Adjustment
- `GET /api/threshold/<float>`: Update face similarity threshold (0.3-0.8)
- `GET /api/detection_confidence/<float>`: Update detection confidence (0.5-0.9)
- `GET /api/video_quality/<int>`: Update video quality (50-100%)
- `GET /api/detection_frequency/<int>`: Update detection frequency (1-10 frames)
- `GET /api/max_fps/<int>`: Update max FPS target (15-60)
- `GET /api/fps_control/<float>`: Update FPS sleep time (0.001-0.1s)

### System Management
- `GET /api/reset_database`: Clear face database
- `GET /api/system_status`: Overall system health
- `GET /api/performance_metrics`: Detailed performance data

## Technology Stack
### Frontend
- **HTML5/CSS3**: Modern responsive design with gradients and animations
- **JavaScript**: Real-time parameter updates and metrics polling
- **MJPEG Streaming**: Efficient video streaming for real-time display
- **Mobile Responsive**: Grid layout that adapts to screen size

### Backend
- **Flask**: Lightweight web framework with threading support
- **OpenCV Integration**: Direct frame processing and annotation
- **Real-time Metrics**: 1-second interval performance updates
- **Parameter Validation**: Range checking and error handling

## Performance Optimization
### Video Streaming
- **MJPEG Format**: Efficient streaming for web browsers
- **Quality Control**: Adjustable JPEG compression (50-100%)
- **Frame Rate Control**: Sleep time adjustment for CPU management
- **Detection Frequency**: Process every N frames to balance performance

### Real-time Updates
- **Debounced Parameters**: 500ms delay to prevent excessive API calls
- **Async Metrics**: Non-blocking statistics updates
- **WebSocket Alternative**: Consider for future real-time improvements
- **Browser Caching**: Optimized static resource delivery

## User Interface Design
### Research-Optimized Layout
- **Professional Theme**: Blue gradient background with glass-morphism effects
- **Collapsible Panel**: Space-efficient parameter controls
- **Color-Coded Status**: Green/yellow/red indicators for performance
- **Tooltip Descriptions**: User guidance for parameter meanings

### Responsive Design
- **Desktop**: Side-by-side video and parameter panel
- **Tablet**: Stacked layout with parameter panel on top
- **Mobile**: Single-column layout with touch-friendly controls

## Common Tasks
- Implementing new parameter controls and validation
- Adding real-time charts and visualizations
- Optimizing video streaming performance
- Creating new API endpoints for system control

## Integration Points
### Dependency Injection
- **Container Access**: Uses global DI container for service access
- **Service Integration**: Direct access to face recognition and camera services
- **Configuration**: Runtime parameter management and updates
- **Resource Management**: Proper cleanup and connection handling

### System Services
- **Face Recognition Service**: Parameter updates and metrics
- **GPU Manager**: Hardware status and performance monitoring
- **Camera Manager**: Video stream source and health status
- **Database Repository**: Customer statistics and management

## Example Usage
```python
from src.web.app import FaceTrackingWebApp
from src.shared.config.dependency_injection import get_container

# Initialize web application
container = get_container()
await container.initialize()

app = FaceTrackingWebApp(container)
await app.initialize_camera()

# Run web server
app.run(host="0.0.0.0", port=3060)
```

## Configuration
- **Host/Port**: Web server binding configuration
- **Secret Key**: Flask session management
- **CORS Settings**: Cross-origin request handling
- **Debug Mode**: Development vs production settings

## Security Considerations
- **Input Validation**: Parameter range checking and sanitization
- **Authentication**: Consider adding user authentication for production
- **CORS Policy**: Restrict cross-origin access as needed
- **Rate Limiting**: Prevent excessive parameter changes

## Performance Monitoring
### Client-Side Metrics
- **Video Frame Rate**: Browser-displayed FPS
- **Parameter Response Time**: API endpoint latency
- **Connection Health**: Stream connectivity status
- **User Interaction**: Parameter change frequency

### Server-Side Metrics
- **Request Processing**: API endpoint performance
- **Video Encoding**: JPEG compression performance
- **Memory Usage**: Frame buffer and processing memory
- **Thread Performance**: Background processing efficiency

## Future Enhancements
- **WebSocket Integration**: Real-time bidirectional communication
- **Chart Visualizations**: Historical performance graphs
- **Multi-Camera Support**: Camera switching and management
- **Advanced Analytics**: Customer behavior insights and reporting