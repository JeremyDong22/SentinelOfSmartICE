# Created: 2025-09-23 - Main face tracking application with modular architecture
# Feature: Entry point for RTX 3060 optimized face tracking system

import asyncio
import logging
import signal
import sys
from typing import Optional
import time

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.shared.config.settings import get_settings
from src.shared.config.dependency_injection import get_container
from src.web.app import FaceTrackingWebApp

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SentinelFaceTrackingApplication:
    """Main application class for SentinelOfSmartICE face tracking system"""

    def __init__(self):
        self.settings = get_settings()
        self.container = get_container(self.settings)
        self.web_app: Optional[FaceTrackingWebApp] = None
        self.running = False
        self._setup_signal_handlers()

    def _setup_signal_handlers(self):
        """Setup signal handlers for graceful shutdown"""
        def signal_handler(signum, frame):
            logger.info(f"Received signal {signum}, initiating shutdown...")
            self.running = False

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

    async def initialize(self) -> bool:
        """Initialize all application components"""
        try:
            logger.info("🚀 Initializing SentinelOfSmartICE Face Tracking System...")
            logger.info(f"Environment: {self.settings.environment}")
            logger.info(f"Debug mode: {self.settings.debug}")

            # Initialize container and all services
            if not await self.container.initialize():
                logger.error("❌ Failed to initialize service container")
                return False

            # Initialize web application
            self.web_app = FaceTrackingWebApp(self.container, self.settings)

            # Initialize camera connection
            if not await self.web_app.initialize_camera():
                logger.error("❌ Failed to initialize camera connection")
                return False

            logger.info("✅ Application initialization completed successfully")
            return True

        except Exception as e:
            logger.error(f"❌ Application initialization failed: {e}")
            return False

    async def run(self):
        """Run the main application"""
        try:
            if not await self.initialize():
                logger.error("❌ Application initialization failed")
                return False

            self.running = True
            logger.info("🎬 Starting SentinelOfSmartICE Face Tracking System...")

            # Display system status
            self._display_system_status()

            # Start web server
            host = self.settings.web.host
            port = self.settings.web.port
            logger.info(f"🌐 Web interface starting on http://{host}:{port}")
            logger.info("📊 Dashboard: Real-time face tracking with parameter tuning")
            logger.info("🎥 Video feed: Live camera stream with face detection")

            # Run Flask app (this will block)
            self.web_app.run(
                host=host,
                port=port,
                debug=self.settings.web.debug
            )

        except KeyboardInterrupt:
            logger.info("⚡ Received keyboard interrupt")
        except Exception as e:
            logger.error(f"❌ Application runtime error: {e}")
            return False
        finally:
            await self.shutdown()

        return True

    def _display_system_status(self):
        """Display current system status and configuration"""
        try:
            # Get system status
            status = self.container.get_system_status()
            gpu_info = status.get('components', {}).get('gpu', {})

            logger.info("=" * 60)
            logger.info("🎯 SYSTEM STATUS")
            logger.info("=" * 60)

            # GPU Status
            gpu_enabled = gpu_info.get('gpu_enabled', False)
            gpu_status = gpu_info.get('status', 'unknown')
            logger.info(f"🔥 GPU Acceleration: {'✅ ENABLED' if gpu_enabled else '❌ DISABLED'}")
            logger.info(f"🎮 GPU Status: {gpu_status}")

            # Camera Configuration
            logger.info(f"📹 Primary Camera: {self.settings.camera.primary_rtsp_url}")

            # Recognition Settings
            logger.info(f"🔍 Face Similarity Threshold: {self.settings.face_recognition.similarity_threshold}")
            logger.info(f"🎯 Detection Confidence: {self.settings.face_recognition.confidence_threshold}")
            logger.info(f"⚡ Detection Frequency: Every {self.settings.face_recognition.detection_frequency} frames")

            # Performance Settings
            logger.info(f"🎥 Video Quality: {self.settings.video.quality}%")
            logger.info(f"📺 Target FPS: {self.settings.video.max_fps}")
            logger.info(f"⏱️ FPS Sleep Time: {self.settings.video.fps_sleep_time}s")

            # Database
            logger.info(f"💾 Database: {self.settings.database.db_path}")
            logger.info(f"📝 WAL Mode: {'✅ ENABLED' if self.settings.database.enable_wal else '❌ DISABLED'}")

            logger.info("=" * 60)

            # Performance expectations
            if gpu_enabled:
                logger.info("🚀 EXPECTED PERFORMANCE:")
                logger.info("   • Frame Rate: 25+ FPS")
                logger.info("   • Detection Time: <50ms per frame")
                logger.info("   • GPU Utilization: ~23%")
            else:
                logger.info("⚠️ CPU-ONLY MODE:")
                logger.info("   • Frame Rate: 5-10 FPS")
                logger.info("   • Detection Time: 100-200ms per frame")
                logger.info("   • Consider enabling GPU acceleration")

            logger.info("=" * 60)

        except Exception as e:
            logger.error(f"Failed to display system status: {e}")

    async def shutdown(self):
        """Graceful application shutdown"""
        logger.info("🛑 Shutting down SentinelOfSmartICE...")

        try:
            # Cleanup web application
            if self.web_app:
                self.web_app.cleanup()

            # Cleanup container and services
            self.container.cleanup()

            logger.info("✅ Shutdown completed successfully")

        except Exception as e:
            logger.error(f"❌ Error during shutdown: {e}")

    def run_sync(self):
        """Synchronous wrapper for running the application"""
        if sys.platform == 'win32':
            # Windows-specific event loop policy
            asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

        return asyncio.run(self.run())


def main():
    """Main entry point"""
    try:
        logger.info("🎬 Starting SentinelOfSmartICE Face Tracking System")
        logger.info("🤖 Powered by RTX 3060 GPU Acceleration")
        logger.info("🔬 Research-Optimized for Restaurant Surveillance")

        app = SentinelFaceTrackingApplication()
        success = app.run_sync()

        if success:
            logger.info("👋 Application exited successfully")
            sys.exit(0)
        else:
            logger.error("💥 Application exited with errors")
            sys.exit(1)

    except KeyboardInterrupt:
        logger.info("⚡ Application interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"💥 Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()