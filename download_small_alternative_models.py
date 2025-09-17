#!/usr/bin/env python3
"""
Small & Lightweight Model Alternatives for Face Tracking System
All models under 50MB for faster downloads on slow connections
Version 1.0 - 2025-09-17
"""

import os
import sys
import requests
import zipfile
import json
from pathlib import Path
from tqdm import tqdm
import subprocess

# ============================================
# Small Model Configurations (<50MB each)
# ============================================

MODEL_BASE_DIR = Path("models_small")

SMALL_MODELS = {
    # ===== FACE DETECTION (Small) =====
    "detection": {
        "scrfd_500m": {
            "description": "SCRFD-500MF: Smallest, fastest detection (2.5MB)",
            "url": "https://github.com/deepinsight/insightface/releases/download/v0.7/scrfd_500m_bnkps.onnx",
            "alternative_url": "https://onedrive.live.com/?authkey=%21ADFVBmqoP8p7LqM&cid=4A83B6B633B029CC&id=4A83B6B633B029CC%215845",
            "path": MODEL_BASE_DIR / "detection" / "scrfd_500m.onnx",
            "size_mb": 2.5,
            "speed": "30+ FPS on CPU",
            "accuracy": "85% mAP"
        },

        "scrfd_1g": {
            "description": "SCRFD-1GF: Good balance (4MB)",
            "url": "https://github.com/deepinsight/insightface/releases/download/v0.7/scrfd_1g.onnx",
            "path": MODEL_BASE_DIR / "detection" / "scrfd_1g.onnx",
            "size_mb": 4,
            "speed": "25+ FPS on CPU",
            "accuracy": "88% mAP"
        },

        "yunet": {
            "description": "YuNet: OpenCV built-in detector (340KB!)",
            "url": "https://github.com/opencv/opencv_zoo/raw/master/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "path": MODEL_BASE_DIR / "detection" / "yunet.onnx",
            "size_mb": 0.34,
            "speed": "50+ FPS on CPU",
            "accuracy": "81% mAP"
        },

        "blazeface": {
            "description": "BlazeFace: MediaPipe lightweight (450KB)",
            "url": "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite",
            "path": MODEL_BASE_DIR / "detection" / "blazeface.tflite",
            "size_mb": 0.45,
            "speed": "60+ FPS on CPU",
            "accuracy": "80% mAP"
        },

        "retinaface_mobile": {
            "description": "RetinaFace Mobile: Lightweight version (1.7MB)",
            "url": "https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/raw/master/models/onnx/version-RFB/RFB-320.onnx",
            "path": MODEL_BASE_DIR / "detection" / "retinaface_mobile.onnx",
            "size_mb": 1.7,
            "speed": "40+ FPS on CPU",
            "accuracy": "83% mAP"
        }
    },

    # ===== FACE RECOGNITION (Small) =====
    "recognition": {
        "mobilefacenet": {
            "description": "MobileFaceNet: Ultra-light recognition (4MB)",
            "url": "https://github.com/deepinsight/insightface/releases/download/v0.7/mobilefacenet.onnx",
            "path": MODEL_BASE_DIR / "recognition" / "mobilefacenet.onnx",
            "size_mb": 4,
            "embedding_size": 128,
            "accuracy": "99.2% LFW"
        },

        "arcface_mobilefacenet": {
            "description": "ArcFace MobileFaceNet: Better accuracy (12MB)",
            "url": "https://onedrive.live.com/?authkey=%21APwoe4TWB3ZXRGw&cid=4A83B6B633B029CC&id=4A83B6B633B029CC%215844",
            "path": MODEL_BASE_DIR / "recognition" / "arcface_mobilenet.onnx",
            "size_mb": 12,
            "embedding_size": 512,
            "accuracy": "99.5% LFW"
        },

        "facenet_mobilenet": {
            "description": "FaceNet MobileNet V1: Google's lightweight (23MB)",
            "url": "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt",
            "path": MODEL_BASE_DIR / "recognition" / "facenet_mobile.pt",
            "size_mb": 23,
            "embedding_size": 512,
            "accuracy": "99.4% LFW"
        },

        "sphereface_mobile": {
            "description": "SphereFace Mobile: Compact model (28MB)",
            "url": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip",
            "path": MODEL_BASE_DIR / "recognition" / "sphereface_mobile.zip",
            "size_mb": 28,
            "extract": True,
            "embedding_size": 512,
            "accuracy": "99.3% LFW"
        },

        "cosface_mobile": {
            "description": "CosFace MobileNet: Alternative to ArcFace (15MB)",
            "path": MODEL_BASE_DIR / "recognition" / "cosface_mobile.onnx",
            "size_mb": 15,
            "embedding_size": 256,
            "accuracy": "99.1% LFW"
        }
    },

    # ===== TRACKING (Lightweight) =====
    "tracking": {
        "nanotrack": {
            "description": "NanoTrack: Ultra-light tracking (1.9MB)",
            "url": "https://github.com/HonglinChu/NanoTrack/raw/master/models/nanotrackv2.onnx",
            "path": MODEL_BASE_DIR / "tracking" / "nanotrack.onnx",
            "size_mb": 1.9,
            "fps": "150+ FPS",
            "accuracy": "Good for simple tracking"
        },

        "sort": {
            "description": "SORT: Simple Online Tracking (No model needed)",
            "implementation": "python_only",
            "size_mb": 0,
            "fps": "260+ FPS",
            "accuracy": "Basic but fast"
        },

        "deepsort_reid": {
            "description": "DeepSORT ReID: Lightweight person re-id (6MB)",
            "url": "https://github.com/ZQPei/deep_sort_pytorch/raw/master/deep_sort/deep/checkpoint/ckpt.t7",
            "path": MODEL_BASE_DIR / "tracking" / "deepsort_reid.pth",
            "size_mb": 6,
            "fps": "30+ FPS",
            "accuracy": "Good re-identification"
        },

        "strongsort_osnet": {
            "description": "StrongSORT OSNet: Better tracking (8MB)",
            "url": "https://github.com/mikel-brostrom/yolo_tracking/releases/download/v9.0/osnet_x0_25_msmt17.pt",
            "path": MODEL_BASE_DIR / "tracking" / "osnet_x0_25.pt",
            "size_mb": 8,
            "fps": "25+ FPS",
            "accuracy": "State-of-art lightweight"
        }
    },

    # ===== QUALITY ASSESSMENT (Tiny) =====
    "quality": {
        "face_quality_assessment": {
            "description": "FQA: Lightweight quality scorer (2.3MB)",
            "url": "https://github.com/VITA-Group/FaceQAN/raw/main/pretrained/FaceQAN.pth",
            "path": MODEL_BASE_DIR / "quality" / "fqa.pth",
            "size_mb": 2.3,
            "metrics": "blur, pose, occlusion"
        },

        "serfiq": {
            "description": "SER-FIQ: Quality for recognition (5MB)",
            "url": "https://github.com/pterhoer/FaceImageQuality/raw/master/models/serfiq.onnx",
            "path": MODEL_BASE_DIR / "quality" / "serfiq.onnx",
            "size_mb": 5,
            "metrics": "recognition suitability"
        }
    },

    # ===== ALTERNATIVE: ALL-IN-ONE SOLUTIONS =====
    "all_in_one": {
        "mediapipe_face": {
            "description": "MediaPipe Face: Complete solution (30MB total)",
            "components": [
                "face_detection.tflite",  # 450KB
                "face_landmark.tflite",    # 3MB
                "face_recognition.tflite"  # 6MB
            ],
            "pip_install": "mediapipe",
            "size_mb": 10,
            "accuracy": "Good for real-time"
        },

        "dlib_models": {
            "description": "Dlib: Classic CV approach (40MB total)",
            "components": [
                "shape_predictor_5_face_landmarks.dat",  # 9MB
                "dlib_face_recognition_resnet_model_v1.dat"  # 22MB
            ],
            "pip_install": "dlib",
            "size_mb": 31,
            "accuracy": "Robust, CPU-friendly"
        },

        "opencv_dnn": {
            "description": "OpenCV DNN: Built-in models (25MB)",
            "components": [
                "yunet.onnx",  # 340KB detection
                "sface.onnx"   # 24MB recognition
            ],
            "pip_install": "opencv-contrib-python",
            "size_mb": 25,
            "accuracy": "Good, no extra dependencies"
        }
    }
}

# ============================================
# Download Functions
# ============================================

def download_file(url, dest_path, chunk_size=8192):
    """Download with progress bar"""
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        print(f"📥 Downloading: {dest_path.name}")
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()

        total_size = int(response.headers.get('content-length', 0))

        with open(dest_path, 'wb') as f:
            with tqdm(total=total_size, unit='iB', unit_scale=True, desc=dest_path.name) as pbar:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        size = f.write(chunk)
                        pbar.update(size)

        print(f"✅ Downloaded: {dest_path.name}")
        return True

    except Exception as e:
        print(f"❌ Failed: {e}")
        # Try alternative URL if available
        if 'alternative_url' in url:
            print("🔄 Trying alternative source...")
            return download_file(url['alternative_url'], dest_path)
        return False

def install_pip_package(package_name):
    """Install pip package"""
    print(f"📦 Installing {package_name}...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
        print(f"✅ Installed {package_name}")
        return True
    except:
        print(f"❌ Failed to install {package_name}")
        return False

# ============================================
# Setup Functions
# ============================================

def setup_minimal():
    """Setup minimal face tracking with smallest models"""
    print("\n" + "="*60)
    print("🚀 Minimal Setup - Smallest Models Only")
    print("="*60)
    print("\nTotal download: ~10MB")

    models_to_download = [
        ("detection", "yunet"),        # 340KB
        ("recognition", "mobilefacenet"),  # 4MB
        ("tracking", "nanotrack"),     # 1.9MB
        ("quality", "face_quality_assessment")  # 2.3MB
    ]

    success_count = 0
    for category, model_name in models_to_download:
        model = SMALL_MODELS[category][model_name]
        print(f"\n📦 {model['description']}")
        print(f"   Size: {model['size_mb']}MB")

        if "url" in model:
            if download_file(model["url"], model["path"]):
                success_count += 1
        elif model.get("implementation") == "python_only":
            print("   ✅ No download needed (Python implementation)")
            success_count += 1

    print(f"\n✅ Setup complete! {success_count}/{len(models_to_download)} models ready")

def setup_balanced():
    """Setup with balanced performance/size models"""
    print("\n" + "="*60)
    print("⚖️ Balanced Setup - Good Performance, Small Size")
    print("="*60)
    print("\nTotal download: ~30MB")

    models_to_download = [
        ("detection", "scrfd_1g"),      # 4MB
        ("recognition", "arcface_mobilefacenet"),  # 12MB
        ("tracking", "deepsort_reid"),  # 6MB
        ("quality", "serfiq")           # 5MB
    ]

    success_count = 0
    for category, model_name in models_to_download:
        model = SMALL_MODELS[category][model_name]
        print(f"\n📦 {model['description']}")
        print(f"   Size: {model['size_mb']}MB")

        if "url" in model:
            if download_file(model["url"], model["path"]):
                success_count += 1

    print(f"\n✅ Setup complete! {success_count}/{len(models_to_download)} models ready")

def setup_mediapipe():
    """Setup using MediaPipe (Google's solution)"""
    print("\n" + "="*60)
    print("🎯 MediaPipe Setup - Google's All-in-One Solution")
    print("="*60)

    print("\n📦 Installing MediaPipe...")
    if install_pip_package("mediapipe"):
        print("✅ MediaPipe installed successfully")
        print("\n📝 MediaPipe provides:")
        print("   - Face Detection")
        print("   - Face Landmarks (468 points)")
        print("   - Face Recognition")
        print("   - All models included in package")
        print("\n✨ Ready to use!")
        return True
    return False

def setup_opencv_only():
    """Setup using only OpenCV built-in models"""
    print("\n" + "="*60)
    print("🎯 OpenCV-Only Setup - No Extra Dependencies")
    print("="*60)

    print("\n📦 Installing OpenCV...")
    if install_pip_package("opencv-contrib-python"):
        # Download YuNet and SFace models
        models = [
            {
                "name": "YuNet Detection",
                "url": "https://github.com/opencv/opencv_zoo/raw/master/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                "path": MODEL_BASE_DIR / "opencv" / "yunet.onnx"
            },
            {
                "name": "SFace Recognition",
                "url": "https://github.com/opencv/opencv_zoo/raw/master/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
                "path": MODEL_BASE_DIR / "opencv" / "sface.onnx"
            }
        ]

        for model in models:
            print(f"\n📥 Downloading {model['name']}...")
            download_file(model["url"], model["path"])

        print("\n✅ OpenCV setup complete!")
        return True
    return False

# ============================================
# Interactive Selection
# ============================================

def interactive_selection():
    """Let user choose setup type"""
    print("\n" + "="*60)
    print("🎯 Small Model Selector for Face Tracking")
    print("="*60)

    print("\n📋 Setup Options:")
    print("\n1. MINIMAL (10MB)")
    print("   - Fastest download")
    print("   - Basic accuracy")
    print("   - Good for testing")

    print("\n2. BALANCED (30MB)")
    print("   - Good accuracy")
    print("   - Reasonable download")
    print("   - Recommended")

    print("\n3. MEDIAPIPE (Auto)")
    print("   - Google's solution")
    print("   - Auto-download")
    print("   - Very easy to use")

    print("\n4. OPENCV-ONLY (25MB)")
    print("   - OpenCV built-in")
    print("   - No extra deps")
    print("   - Good compatibility")

    print("\n5. CUSTOM")
    print("   - Choose each model")
    print("   - Full control")

    choice = input("\n🔹 Select option (1-5, default=2): ").strip() or "2"

    if choice == "1":
        setup_minimal()
    elif choice == "2":
        setup_balanced()
    elif choice == "3":
        setup_mediapipe()
    elif choice == "4":
        setup_opencv_only()
    elif choice == "5":
        custom_selection()
    else:
        print("Invalid choice, using balanced setup")
        setup_balanced()

def custom_selection():
    """Custom model selection"""
    print("\n📋 Custom Model Selection")

    selected = []

    # Detection
    print("\n🎯 DETECTION MODELS:")
    det_models = list(SMALL_MODELS["detection"].keys())
    for i, name in enumerate(det_models, 1):
        model = SMALL_MODELS["detection"][name]
        print(f"{i}. {model['description']}")

    choice = input("Select detection model (1-5): ").strip()
    if choice.isdigit() and 1 <= int(choice) <= len(det_models):
        selected.append(("detection", det_models[int(choice)-1]))

    # Recognition
    print("\n🎯 RECOGNITION MODELS:")
    rec_models = list(SMALL_MODELS["recognition"].keys())
    for i, name in enumerate(rec_models, 1):
        model = SMALL_MODELS["recognition"][name]
        print(f"{i}. {model['description']}")

    choice = input("Select recognition model (1-5): ").strip()
    if choice.isdigit() and 1 <= int(choice) <= len(rec_models):
        selected.append(("recognition", rec_models[int(choice)-1]))

    # Download selected
    print("\n📥 Downloading selected models...")
    for category, model_name in selected:
        model = SMALL_MODELS[category][model_name]
        if "url" in model:
            download_file(model["url"], model["path"])

    print("\n✅ Custom setup complete!")

# ============================================
# Create Config File
# ============================================

def create_config():
    """Create configuration for small models"""
    config = {
        "models": {
            "detection": {
                "type": "yunet",
                "path": str(MODEL_BASE_DIR / "detection" / "yunet.onnx"),
                "threshold": 0.3
            },
            "recognition": {
                "type": "mobilefacenet",
                "path": str(MODEL_BASE_DIR / "recognition" / "mobilefacenet.onnx"),
                "embedding_size": 128
            },
            "tracking": {
                "type": "sort",
                "max_age": 30,
                "min_hits": 3
            }
        },
        "performance": {
            "target_fps": 30,
            "max_faces": 10,
            "device": "cpu"
        }
    }

    config_path = MODEL_BASE_DIR / "config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)

    print(f"✅ Config saved to {config_path}")

# ============================================
# Main Entry Point
# ============================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download small models for face tracking")
    parser.add_argument("--minimal", action="store_true", help="Minimal setup (10MB)")
    parser.add_argument("--balanced", action="store_true", help="Balanced setup (30MB)")
    parser.add_argument("--mediapipe", action="store_true", help="Use MediaPipe")
    parser.add_argument("--opencv", action="store_true", help="Use OpenCV only")
    parser.add_argument("--list", action="store_true", help="List all models")

    args = parser.parse_args()

    if args.list:
        print("\n📋 Available Small Models:")
        print("="*60)
        for category, models in SMALL_MODELS.items():
            if category != "all_in_one":
                print(f"\n🎯 {category.upper()}:")
                for name, info in models.items():
                    print(f"   - {info['description']}")
                    print(f"     Size: {info.get('size_mb', 0)}MB")
    elif args.minimal:
        setup_minimal()
        create_config()
    elif args.balanced:
        setup_balanced()
        create_config()
    elif args.mediapipe:
        setup_mediapipe()
    elif args.opencv:
        setup_opencv_only()
        create_config()
    else:
        interactive_selection()
        create_config()

    print("\n" + "="*60)
    print("💡 Next Steps:")
    print("1. Models are in:", MODEL_BASE_DIR)
    print("2. Config file:", MODEL_BASE_DIR / "config.json")
    print("3. Ready to use in your face tracking system!")
    print("="*60)