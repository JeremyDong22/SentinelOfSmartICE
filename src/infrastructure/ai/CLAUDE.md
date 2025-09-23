# AI/ML Infrastructure Agent
# Updated: 2025-09-23 - GPU-accelerated face recognition infrastructure

## Responsibilities
This module manages AI/ML infrastructure for face detection and recognition using RTX 3060 GPU acceleration.

### Key Components
- **GPUManager**: RTX 3060 GPU initialization and monitoring
- **InsightFaceDetector**: Face detection using InsightFace library
- Hardware acceleration management and performance optimization

## GPU Management
### RTX 3060 Optimization
- CUDA acceleration with fallback to CPU
- ONNX Runtime provider management
- GPU memory monitoring and utilization tracking
- Performance benchmarking and health checks

### Optimal Settings
- **Detection Size**: (640, 640) for accuracy vs speed balance
- **Context ID**: 0 for GPU, -1 for CPU
- **Providers**: ['CUDAExecutionProvider', 'CPUExecutionProvider']

## Performance Targets
- **Detection Time**: <50ms per frame (GPU-accelerated)
- **Frame Rate**: 25+ FPS processing capability
- **GPU Memory**: <2GB usage for sustainable operation
- **GPU Utilization**: 20-30% during active processing

## Model Management
- **InsightFace Buffalo_L**: Primary face recognition model
- **Model Loading**: Automatic GPU/CPU provider selection
- **Performance Monitoring**: Real-time detection time tracking
- **Benchmarking**: Built-in performance testing capabilities

## Common Tasks
- Optimizing GPU utilization for better performance
- Implementing new face detection models
- Monitoring and troubleshooting GPU issues
- Benchmarking different model configurations

## GPU Troubleshooting
### Common Issues
1. **CUDA Not Available**: Check `nvidia-smi` and driver installation
2. **Low Performance**: Verify GPU acceleration is enabled
3. **Memory Issues**: Monitor GPU memory usage and optimize batch sizes
4. **Driver Problems**: Update NVIDIA drivers and CUDA toolkit

### Health Checks
- GPU availability and status monitoring
- Memory usage tracking and alerts
- Performance degradation detection
- Automatic fallback to CPU when needed

## Architecture Integration
- **Container Pattern**: Managed through dependency injection
- **Service Layer**: Provides detection services to business logic
- **Metrics Collection**: Performance and utilization monitoring
- **Error Handling**: Graceful degradation and recovery

## Example Usage
```python
from src.infrastructure.ai.gpu_manager import GPUManager
from src.infrastructure.ai.insightface_detector import InsightFaceDetector

# Initialize GPU and detector
gpu_manager = GPUManager()
gpu_manager.initialize_gpu()

detector = InsightFaceDetector(gpu_manager)
detector.initialize(model_name="buffalo_l")

# Detect faces
result = detector.detect_faces(frame, confidence_threshold=0.7)
print(f"Detected {len(result.faces)} faces in {result.detection_time_ms:.1f}ms")
```

## Performance Monitoring
- Real-time detection time tracking
- GPU utilization and memory monitoring
- FPS calculation and optimization
- Automatic performance status reporting

## Configuration
- Model selection and parameters
- GPU device selection and context management
- Performance thresholds and optimization settings
- Monitoring intervals and alert thresholds