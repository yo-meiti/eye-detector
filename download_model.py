#!/usr/bin/env python3
"""
Download MediaPipe Face Landmarker model.

This script downloads the face_landmarker.task model file from Google's MediaPipe
model repository. The model is required for the eye detector to function.

Usage:
    python download_model.py
"""

import os
import sys
import urllib.request
from pathlib import Path


MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_DIR = Path(__file__).parent / "assets"
MODEL_PATH = MODEL_DIR / "face_landmarker.task"
EXPECTED_SIZE = 3758596  # bytes (~3.6 MB)


def download_model():
    """Download the MediaPipe face landmarker model."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if MODEL_PATH.exists():
        size = MODEL_PATH.stat().st_size
        if size == EXPECTED_SIZE:
            print(f"✓ Model already exists at {MODEL_PATH} ({size:,} bytes)")
            return True
        else:
            print(f"⚠ Model exists but size mismatch ({size:,} vs {EXPECTED_SIZE:,} bytes)")
            print("  Re-downloading...")
            MODEL_PATH.unlink()

    print(f"Downloading MediaPipe face landmarker model...")
    print(f"  URL: {MODEL_URL}")
    print(f"  Destination: {MODEL_PATH}")

    try:
        # Download with progress
        def progress_hook(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                percent = min(100, downloaded * 100 // total_size)
                bar_len = 40
                filled = bar_len * downloaded // total_size
                bar = '█' * filled + '░' * (bar_len - filled)
                sys.stdout.write(f'\r  Progress: |{bar}| {percent}% ({downloaded:,}/{total_size:,} bytes)')
                sys.stdout.flush()

        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, reporthook=progress_hook)
        print()  # New line after progress bar

        # Verify download
        size = MODEL_PATH.stat().st_size
        if size == EXPECTED_SIZE:
            print(f"✓ Download complete! ({size:,} bytes)")
            return True
        else:
            print(f"✗ Download failed: size mismatch ({size:,} vs {EXPECTED_SIZE:,} bytes)")
            MODEL_PATH.unlink(missing_ok=True)
            return False

    except Exception as e:
        print(f"\n✗ Download failed: {e}")
        MODEL_PATH.unlink(missing_ok=True)
        return False


def main():
    """Main entry point."""
    print("=" * 60)
    print("MediaPipe Face Landmarker Model Downloader")
    print("=" * 60)

    success = download_model()

    print("=" * 60)
    if success:
        print("✓ Model ready for use!")
        print(f"  Location: {MODEL_PATH}")
        print("\nYou can now run the eye detector:")
        print("  python main.py")
    else:
        print("✗ Failed to download model")
        print("\nTroubleshooting:")
        print("  1. Check internet connection")
        print("  2. Try manual download:")
        print(f"     wget {MODEL_URL} -O {MODEL_PATH}")
        print("  3. Check if assets/ directory is writable")
        sys.exit(1)


if __name__ == "__main__":
    main()