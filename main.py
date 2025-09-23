#!/usr/bin/env python3
# Created: 2025-09-23 - New main entry point for modular SentinelOfSmartICE
# Feature: Entry point for the restructured face tracking system

"""
SentinelOfSmartICE - Face Tracking and Recognition System
========================================================

Main entry point for the restructured, modular face tracking system.

Features:
- GPU-accelerated face detection with RTX 3060
- Real-time customer recognition and tracking
- Web interface with live parameter tuning
- Research-optimized settings for surveillance
- Modular architecture with clean separation of concerns

Usage:
    python main.py              # Run with default settings
    uv run python main.py       # Run with uv package manager

Web Interface:
    http://localhost:3060        # Main dashboard
    http://202.168.40.151:3060   # Network access

Environment Variables:
    Set in .env file or environment:
    - CAMERA_PRIMARY_RTSP_URL: Primary camera RTSP URL
    - FACE_CONFIDENCE_THRESHOLD: Detection confidence (0.0-1.0)
    - FACE_SIMILARITY_THRESHOLD: Face matching threshold (0.0-1.0)
    - VIDEO_QUALITY: Video quality percentage (50-100)
    - WEB_HOST: Web server host (default: 0.0.0.0)
    - WEB_PORT: Web server port (default: 3060)
"""

import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.applications.face_tracking_app import main

if __name__ == "__main__":
    main()
