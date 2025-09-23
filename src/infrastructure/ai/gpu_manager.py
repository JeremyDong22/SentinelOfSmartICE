# Created: 2025-09-23 - GPU management extracted from monolithic architecture
# Feature: RTX 3060 GPU initialization and monitoring for face recognition

import logging
from typing import Optional, Dict, Any, List
from enum import Enum
import time

logger = logging.getLogger(__name__)


class GPUStatus(Enum):
    """GPU availability status"""
    INITIALIZING = "initializing"
    GPU_READY = "gpu_ready"
    CPU_ONLY = "cpu_only"
    FAILED = "failed"


class GPUManager:
    """Manages GPU resources and monitoring for face recognition"""

    def __init__(self):
        self.status = GPUStatus.INITIALIZING
        self.error_message: Optional[str] = None
        self.cuda_available = False
        self.gpu_enabled = False
        self.gpu_usage = 0.0
        self.gpu_memory_used = 0.0
        self.gpu_memory_total = 0.0
        self._gpu_utils = None

    def initialize_gpu(self) -> bool:
        """Initialize GPU for face recognition processing"""
        try:
            logger.info("🚀 Initializing RTX 3060 GPU...")

            # Check PyTorch CUDA availability
            import torch
            self.cuda_available = torch.cuda.is_available()

            # Check ONNX Runtime providers
            import onnxruntime as ort
            providers = ort.get_available_providers()

            logger.info(f"🔍 CUDA Available: {self.cuda_available}")
            logger.info(f"🔍 ONNX Providers: {providers}")

            if self.cuda_available and 'CUDAExecutionProvider' in providers:
                logger.info("✅ RTX 3060 GPU acceleration enabled!")
                self.gpu_enabled = True
                self.status = GPUStatus.GPU_READY

                # Initialize GPU monitoring
                self._initialize_gpu_monitoring()

                return True
            else:
                logger.warning("⚠️ GPU acceleration not available - using CPU fallback")
                self.gpu_enabled = False
                self.status = GPUStatus.CPU_ONLY
                return True

        except Exception as e:
            error_msg = f"GPU initialization failed: {e}"
            logger.error(f"❌ {error_msg}")
            self.status = GPUStatus.FAILED
            self.error_message = str(e)[:50]
            self.gpu_enabled = False
            return False

    def _initialize_gpu_monitoring(self) -> None:
        """Initialize GPU monitoring utilities"""
        try:
            import GPUtil
            self._gpu_utils = GPUtil
            logger.info("✅ GPU monitoring initialized")
        except ImportError:
            logger.warning("⚠️ GPUtil not available - GPU monitoring disabled")
            self._gpu_utils = None

    def update_gpu_metrics(self) -> None:
        """Update GPU usage metrics"""
        if not self.gpu_enabled or not self._gpu_utils:
            return

        try:
            gpus = self._gpu_utils.getGPUs()
            if gpus:
                gpu = gpus[0]  # Primary GPU
                self.gpu_usage = gpu.load * 100
                self.gpu_memory_used = gpu.memoryUsed
                self.gpu_memory_total = gpu.memoryTotal
        except Exception as e:
            logger.warning(f"Failed to update GPU metrics: {e}")

    def get_gpu_providers(self) -> List[str]:
        """Get appropriate providers for ONNX Runtime"""
        if self.gpu_enabled:
            return ['CUDAExecutionProvider', 'CPUExecutionProvider']
        return ['CPUExecutionProvider']

    def get_context_id(self) -> int:
        """Get context ID for face analyzer"""
        return 0 if self.gpu_enabled else -1

    def is_gpu_available(self) -> bool:
        """Check if GPU is available and ready"""
        return self.status == GPUStatus.GPU_READY

    def get_status_string(self) -> str:
        """Get human-readable status string"""
        if self.status == GPUStatus.GPU_READY:
            return "GPU Ready"
        elif self.status == GPUStatus.CPU_ONLY:
            return "CPU Only"
        elif self.status == GPUStatus.FAILED:
            return f"Failed: {self.error_message}"
        else:
            return "Initializing..."

    def get_metrics(self) -> Dict[str, Any]:
        """Get GPU metrics dictionary"""
        return {
            "status": self.status.value,
            "gpu_enabled": self.gpu_enabled,
            "cuda_available": self.cuda_available,
            "gpu_usage_percent": self.gpu_usage,
            "gpu_memory_used_mb": self.gpu_memory_used,
            "gpu_memory_total_mb": self.gpu_memory_total,
            "gpu_memory_usage_percent": (
                (self.gpu_memory_used / self.gpu_memory_total * 100)
                if self.gpu_memory_total > 0 else 0
            ),
            "error_message": self.error_message
        }

    def check_gpu_health(self) -> Dict[str, Any]:
        """Perform GPU health check"""
        health = {
            "healthy": False,
            "issues": [],
            "recommendations": []
        }

        if self.status == GPUStatus.FAILED:
            health["issues"].append("GPU initialization failed")
            health["recommendations"].append("Check CUDA drivers and NVIDIA modules")
            return health

        if not self.gpu_enabled:
            health["issues"].append("GPU acceleration disabled")
            health["recommendations"].append("Check CUDA and ONNX Runtime installation")

        # Check GPU utilization if available
        if self.gpu_enabled and self.gpu_usage > 95:
            health["issues"].append("High GPU utilization")
            health["recommendations"].append("Consider reducing detection frequency")

        # Check GPU memory if available
        if self.gpu_memory_total > 0:
            memory_usage_percent = self.gpu_memory_used / self.gpu_memory_total * 100
            if memory_usage_percent > 90:
                health["issues"].append("High GPU memory usage")
                health["recommendations"].append("Consider reducing batch size or model size")

        health["healthy"] = len(health["issues"]) == 0
        return health

    def reset_gpu(self) -> bool:
        """Reset GPU state and reinitialize"""
        logger.info("🔄 Resetting GPU...")
        self.status = GPUStatus.INITIALIZING
        self.error_message = None
        return self.initialize_gpu()