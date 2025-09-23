# Camera Infrastructure Agent
# Updated: 2025-09-23 - RTSP camera management with OpenCV optimization

## Responsibilities
This module manages RTSP camera connections and video stream processing using OpenCV for optimal performance.

### Key Components
- **RTSPManager**: RTSP stream connection and frame capture
- **Camera Domain Integration**: Works with Camera domain objects
- **OpenCV Optimization**: Direct HEVC decoding for 25+ FPS
- **Resource Management**: Exclusive camera locking and cleanup

## Camera Configuration
### Supported Cameras
- **Primary**: `rtsp://admin:a12345678@202.168.40.26:554/Streaming/Channels/101` ⭐
- **Camera 1**: `rtsp://admin:123456@202.168.40.22:554/Streaming/Channels/101`
- **Camera 2**: `rtsp://admin:a12345678@202.168.40.24:554/Streaming/Channels/102`

### OpenCV Settings
- **Buffer Size**: 1 frame (minimal latency)
- **Target FPS**: 30 FPS
- **Resolution**: Auto-detected from camera
- **Format**: Direct HEVC decoding

## Performance Achievements
### Current Status (2025-09-23)
- **Frame Rate**: 25+ FPS with OpenCV direct processing
- **Latency**: <100ms from camera to processing
- **Stability**: 0% corruption rate (HEVC issues resolved)
- **Resource Usage**: Efficient memory management

### OpenCV vs FFmpeg
- **Previous**: FFmpeg solution (5.7 FPS, corruption issues)
- **Current**: OpenCV direct processing (25.7 FPS, stable)
- **Result**: 450% performance improvement

## Camera Management
### Connection Lifecycle
1. **Lock Acquisition**: Exclusive access to prevent conflicts
2. **RTSP Connection**: Authenticated URL connection
3. **Stream Validation**: Test frame capture
4. **Background Capture**: Threaded frame acquisition
5. **Health Monitoring**: Continuous status checking

### Error Handling
- **Connection Failures**: Automatic retry with backoff
- **Stream Interruption**: Reconnection attempts
- **Resource Conflicts**: Lock-based exclusive access
- **Frame Drop Detection**: Quality monitoring

## Thread Safety
### Concurrent Operations
- **Background Capture**: Dedicated thread for frame acquisition
- **Frame Access**: Thread-safe current frame storage
- **Status Updates**: Atomic status and metrics updates
- **Resource Cleanup**: Proper thread termination

### Locking Strategy
- **Camera Locks**: File-based exclusive access locks
- **Frame Locks**: In-memory threading locks
- **Process Isolation**: Prevent multiple instance conflicts

## Common Tasks
- Connecting to new RTSP camera streams
- Troubleshooting connection and performance issues
- Implementing camera failover and redundancy
- Optimizing frame capture for specific camera models

## Camera Health Monitoring
### Health Indicators
- **Connection Status**: Connected, disconnected, error states
- **Frame Rate**: Actual vs target FPS monitoring
- **Last Frame Time**: Freshness of video data
- **Error Counts**: Connection attempt tracking

### Performance Metrics
- **FPS Calculation**: Real-time frame rate measurement
- **Latency Tracking**: Time from capture to processing
- **Connection Stability**: Uptime and error rates
- **Resource Utilization**: Memory and CPU usage

## Troubleshooting Guide
### Connection Issues
1. **Network Connectivity**: Ping camera IP address
2. **Authentication**: Verify username/password
3. **RTSP URL Format**: Check stream endpoint
4. **Firewall**: Ensure RTSP ports (554) are open

### Performance Issues
1. **Network Bandwidth**: Check available bandwidth
2. **Camera Settings**: Verify resolution and frame rate
3. **Buffer Management**: Adjust OpenCV buffer size
4. **System Resources**: Monitor CPU and memory usage

## Example Usage
```python
from src.infrastructure.camera.rtsp_manager import RTSPManager
from src.core.domain.camera import Camera, CameraConfig

# Create camera configuration
config = CameraConfig(
    id="primary",
    name="Primary Camera",
    rtsp_url="rtsp://admin:password@192.168.1.100:554/stream",
    timeout=10,
    retry_attempts=3
)

# Create camera and manager
camera = Camera(config=config)
manager = RTSPManager(camera)

# Connect and start capture
if manager.connect():
    for frame in manager.get_frame_generator():
        # Process frame
        pass
```

## Configuration Parameters
- **Connection Timeout**: Maximum time to wait for connection
- **Retry Attempts**: Number of reconnection tries
- **Buffer Size**: Frame buffer size (recommend 1 for minimal latency)
- **FPS Target**: Desired frame rate from camera

## Integration Points
- **Domain Models**: Camera, CameraConfig, CameraStatus enums
- **Container**: Managed through dependency injection
- **Web Interface**: Provides frames for video streaming
- **Face Recognition**: Supplies frames for AI processing

## Future Enhancements
- Multi-camera support with load balancing
- Adaptive quality based on network conditions
- Camera discovery and auto-configuration
- Advanced error recovery strategies