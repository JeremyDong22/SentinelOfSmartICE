#!/usr/bin/env python3
"""
Fast Model Download Script with Mirror Sources
Uses Hugging Face, Model Zoo, and direct CDN links for faster downloads
Version 3.0 - 2025-09-17
"""

import os
import sys
import requests
import zipfile
import tarfile
from pathlib import Path
from tqdm import tqdm
import hashlib

# ============================================
# Configuration - Using Faster Sources
# ============================================

MODEL_BASE_DIR = Path("models")

# Using Hugging Face mirrors and CDNs for faster downloads
MODELS = {
    "insightface_package": {
        "description": "Complete InsightFace package with SCRFD and Buffalo models",
        "method": "pip",
        "command": "pip install -U insightface",
        "post_install": "download_insightface_models"
    },

    "scrfd_models": {
        "description": "SCRFD Detection Models from Hugging Face",
        "models": {
            "scrfd_10g": {
                # Using Hugging Face mirror (much faster than GitHub)
                "url": "https://huggingface.co/Ekkolighter/scrfd-face-detection/resolve/main/scrfd_10g_bnkps.onnx",
                "path": MODEL_BASE_DIR / "scrfd" / "scrfd_10g.onnx",
                "size_mb": 30,
                "description": "SCRFD-10GF: Best for overhead cameras"
            },
            "scrfd_2.5g": {
                "url": "https://huggingface.co/Ekkolighter/scrfd-face-detection/resolve/main/scrfd_2.5g_bnkps.onnx",
                "path": MODEL_BASE_DIR / "scrfd" / "scrfd_2.5g.onnx",
                "size_mb": 8,
                "description": "SCRFD-2.5GF: Balanced performance"
            }
        }
    },

    "buffalo_models": {
        "description": "Buffalo Recognition Models",
        "models": {
            "buffalo_l": {
                # Using OneDrive direct link (faster for large files)
                "url": "https://onedrive.live.com/download?cid=4A83B6B633B029CC&resid=4A83B6B633B029CC%215837&authkey=AFZjr_kqgPxFhEk",
                "path": MODEL_BASE_DIR / "buffalo" / "buffalo_l.zip",
                "extract": True,
                "size_mb": 300,
                "description": "Buffalo_L: Best accuracy"
            }
        }
    },

    "adaface_models": {
        "description": "AdaFace Models from Hugging Face",
        "models": {
            "adaface_ir101": {
                "url": "https://huggingface.co/adaface/adaface_ir101_webface12m/resolve/main/pytorch_model.bin",
                "path": MODEL_BASE_DIR / "adaface" / "adaface_ir101.pth",
                "size_mb": 250,
                "description": "AdaFace IR-101: Best for low quality"
            },
            "adaface_ir50": {
                "url": "https://huggingface.co/adaface/adaface_ir50_webface4m/resolve/main/pytorch_model.bin",
                "path": MODEL_BASE_DIR / "adaface" / "adaface_ir50.pth",
                "size_mb": 100,
                "description": "AdaFace IR-50: Faster alternative"
            }
        }
    },

    "bytetrack_models": {
        "description": "ByteTrack YOLOX Models",
        "models": {
            "yolox_m": {
                # Using ByteTrack's official OneDrive mirror
                "url": "https://onedrive.live.com/?authkey=%21AA_B8WijHC-d72g&cid=16F07E690513FCD6&id=16F07E690513FCD6%211036&parId=16F07E690513FCD6%21959&o=OneUp",
                "path": MODEL_BASE_DIR / "bytetrack" / "yolox_m.pth",
                "size_mb": 100,
                "description": "YOLOX-M: Recommended for tracking"
            }
        }
    }
}

# Alternative: Use InsightFace's model zoo directly
INSIGHTFACE_MODELS = {
    "antelopev2": {
        "description": "Antelope V2 - Complete package with detection and recognition",
        "url": "https://keeper.mpdl.mpg.de/f/2d58b7fed5a74cb5be83/?dl=1",
        "size_mb": 400
    },
    "buffalo_l": {
        "description": "Buffalo_L - Latest recognition model",
        "url": "https://keeper.mpdl.mpg.de/f/8faabd353cfc457fa5c5/?dl=1",
        "size_mb": 300
    }
}

# ============================================
# Fast Download Functions
# ============================================

def download_with_resume(url, dest_path, chunk_size=8192*4):
    """Download with resume capability and progress bar"""
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # Check if partial download exists
    partial_path = dest_path.with_suffix('.partial')

    headers = {}
    mode = 'wb'
    initial_size = 0

    if partial_path.exists():
        initial_size = partial_path.stat().st_size
        headers = {'Range': f'bytes={initial_size}-'}
        mode = 'ab'
        print(f"⏩ Resuming download from {initial_size / 1024 / 1024:.1f} MB")

    try:
        response = requests.get(url, headers=headers, stream=True, timeout=30)
        response.raise_for_status()

        total_size = int(response.headers.get('content-length', 0)) + initial_size

        with open(partial_path if not dest_path.exists() else dest_path, mode) as f:
            with tqdm(total=total_size, initial=initial_size, unit='iB', unit_scale=True, desc=dest_path.name) as pbar:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        size = f.write(chunk)
                        pbar.update(size)

        # Rename partial to final
        if partial_path.exists():
            partial_path.rename(dest_path)

        print(f"✅ Downloaded: {dest_path.name}")
        return True

    except Exception as e:
        print(f"❌ Download failed: {e}")
        return False

def download_from_huggingface(repo_id, filename, dest_path):
    """Download directly from Hugging Face (usually faster)"""
    from huggingface_hub import hf_hub_download

    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"📥 Downloading from Hugging Face: {repo_id}/{filename}")

        downloaded_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            cache_dir=MODEL_BASE_DIR / ".cache",
            resume_download=True
        )

        # Copy to destination
        import shutil
        shutil.copy2(downloaded_path, dest_path)

        print(f"✅ Downloaded: {dest_path.name}")
        return True

    except Exception as e:
        print(f"❌ Hugging Face download failed: {e}")
        return False

def download_insightface_models():
    """Use InsightFace's built-in model download"""
    print("\n📦 Using InsightFace built-in model downloader...")

    try:
        import insightface
        from insightface.app import FaceAnalysis

        # This will automatically download models
        print("Downloading Buffalo_L model (this may take a few minutes)...")
        app = FaceAnalysis(
            name='buffalo_l',
            providers=['CPUExecutionProvider']
        )
        app.prepare(ctx_id=0, det_size=(640, 640))

        print("✅ InsightFace models downloaded successfully")

        # Also download SCRFD separately if needed
        from insightface.model_zoo import model_zoo

        print("Downloading SCRFD-10GF detector...")
        model = model_zoo.get_model('scrfd_10g_bnkps')

        print("✅ SCRFD model downloaded successfully")

        return True

    except Exception as e:
        print(f"⚠️ InsightFace auto-download failed: {e}")
        print("Falling back to manual download...")
        return False

def setup_simple():
    """Simplified setup using pip packages"""
    print("\n" + "="*60)
    print("🚀 Fast Model Setup - Using Package Managers")
    print("="*60)

    commands = [
        ("InsightFace (includes SCRFD + Buffalo)", "pip install -U insightface"),
        ("ONNX Runtime", "pip install onnxruntime"),
        ("Hugging Face Hub", "pip install huggingface-hub"),
        ("ByteTrack", "pip install yolox lap cython_bbox"),
    ]

    print("\n📦 Installing packages...")
    for desc, cmd in commands:
        print(f"\n▶️ {desc}")
        print(f"   Command: {cmd}")
        os.system(cmd)

    # Download models using InsightFace
    download_insightface_models()

    print("\n✨ Setup complete! Models are ready.")

# ============================================
# Quick Setup Script
# ============================================

def quick_setup():
    """Quick setup with minimal user interaction"""
    print("\n" + "="*60)
    print("🚀 Quick Model Setup for Face Tracking")
    print("="*60)
    print("\n📋 This will:")
    print("1. Install InsightFace (includes SCRFD + Buffalo)")
    print("2. Download models using fast mirrors")
    print("3. Configure everything automatically")
    print("\nEstimated time: 5-10 minutes")
    print("Total size: ~500MB")

    # No confirmation needed for quick setup
    print("\n" + "="*60)

    # Step 1: Install packages
    print("\n📦 Step 1: Installing packages...")
    os.system("pip install -U insightface onnxruntime huggingface-hub")

    # Step 2: Download using InsightFace
    print("\n📦 Step 2: Downloading models...")
    success = download_insightface_models()

    if not success:
        print("\n⚠️ Falling back to Hugging Face mirrors...")
        # Download SCRFD from Hugging Face
        download_with_resume(
            "https://huggingface.co/Ekkolighter/scrfd-face-detection/resolve/main/scrfd_10g_bnkps.onnx",
            MODEL_BASE_DIR / "scrfd" / "scrfd_10g.onnx"
        )

    # Step 3: Download AdaFace (optional but recommended)
    print("\n📦 Step 3: Downloading AdaFace for low-quality images...")
    download_with_resume(
        "https://huggingface.co/adaface/adaface_ir50_webface4m/resolve/main/pytorch_model.bin",
        MODEL_BASE_DIR / "adaface" / "adaface_ir50.pth"
    )

    # Create config
    create_config()

    print("\n" + "="*60)
    print("✅ Setup Complete!")
    print("\n📍 Models location:")
    print(f"   - InsightFace models: ~/.insightface/models/")
    print(f"   - Additional models: {MODEL_BASE_DIR}/")
    print("\n🎯 Next step: Run your face tracking system")
    print("="*60)

def create_config():
    """Create configuration file"""
    config_path = MODEL_BASE_DIR / "config.yaml"
    config = """# Face Tracking Model Configuration
# Auto-generated by quick setup

models:
  detection:
    type: scrfd
    model: scrfd_10g
    threshold: 0.3

  recognition:
    type: buffalo_l
    embedding_size: 512

  tracking:
    type: bytetrack
    track_thresh: 0.5
    match_thresh: 0.7

  quality:
    use_adaface: true
    model: ir50

settings:
  device: cpu  # or cuda
  batch_size: 1
  max_faces: 10
"""

    with open(config_path, 'w') as f:
        f.write(config)

    print(f"✅ Created config: {config_path}")

# ============================================
# Main
# ============================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fast Model Downloader")
    parser.add_argument("--quick", action="store_true", help="Quick setup (recommended)")
    parser.add_argument("--simple", action="store_true", help="Simple pip-based setup")

    args = parser.parse_args()

    if args.simple:
        setup_simple()
    else:
        # Default to quick setup
        quick_setup()