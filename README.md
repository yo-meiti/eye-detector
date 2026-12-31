# Eye Detector

![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)

[🇮🇷 **فارسی**](README_fa.md) | **English**

Real-time eye state detection using webcam, MediaPipe Face Landmarker, and PySide6 GUI.

## Features

- **Real-time eye detection**: Detects whether left/right eyes are OPEN or CLOSED independently
- **Eye Aspect Ratio (EAR) calculation**: Precise measurement using 6 facial landmarks per eye
- **Blink counting**: Tracks total blinks during session
- **Eye closure duration**: Measures how long eyes stay closed (useful for drowsiness detection)
- **Adaptive calibration**: Calibrates thresholds to your specific eye characteristics
- **Modern GUI**: Clean PySide6 interface with live webcam preview
- **Multiple cameras**: Supports switching between available cameras
- **Adjustable sensitivity**: Fine-tune detection thresholds in real-time
- **Keyboard shortcuts**: Quick access to common functions
- **Cross-platform**: Works on Linux, macOS, and Windows

## Screenshots

![GUI Preview](docs/gui-preview.png) <!-- Add screenshot if available -->

## Requirements

- Python 3.11+
- Webcam
- CPU-based processing (no GPU required)

### System Dependencies (Debian/Ubuntu)
```bash
sudo apt-get update && sudo apt-get install -y \
    python3-venv \
    python3-dev \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-glx \
    v4l-utils
```

## Installation

### 1. Clone Repository
```bash
git clone https://github.com/yourusername/eye-detector.git
cd eye-detector
```

### 2. Create Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Download MediaPipe Model
The face landmarker model (~3.7MB) will be downloaded automatically on first run, or you can download it manually:

```bash
mkdir -p assets
wget https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
  -O assets/face_landmarker.task
```

## Usage

### GUI Mode (Default)
```bash
python main.py
```

### Command Line Mode
```bash
# Run in CLI mode (no GUI)
python main.py --cli

# Run with video window in CLI mode
python main.py --cli --show

# Use specific camera
python main.py --cli --camera 1

# Run calibration only
python main.py --calibrate

# List available cameras
python main.py --list-cameras
```

### Keyboard Shortcuts (GUI Mode)

| Key | Action |
|-----|--------|
| `ESC` | Exit application |
| `C` | Start/Stop calibration |
| `S` | Save current frame |
| `F11` | Toggle fullscreen |

## Calibration

Calibration adapts detection thresholds to your specific eyes for best accuracy:

1. Press `C` to start calibration (or run `python main.py --calibrate`)
2. **Phase 1 (5 seconds)**: Keep eyes **OPEN** and look at the camera
3. **Phase 2 (5 seconds)**: Keep eyes **CLOSED**
4. Calibration completes automatically and saves optimal thresholds

Calibration data is stored in `~/.config/eye_detector/calibration.json`

## Configuration

Settings are stored in `~/.config/eye_detector/config.json`:

- Camera device index, resolution, FPS
- Detection thresholds (EAR closed/open)
- Smoothing window size
- Blink detection sensitivity
- UI display options

## Project Structure

```
eye_detector/
├── main.py              # Application entry point
├── config.py            # Configuration management
├── eye_metrics.py       # EAR calculation & eye classification
├── calibration.py       # Adaptive threshold calibration
├── detector.py          # MediaPipe Face Landmarker integration
├── ui.py                # PySide6 GUI
├── requirements.txt     # Python dependencies
├── README.md            # This file
├── LICENSE              # MIT License
├── .gitignore           # Git ignore rules
├── TODO.md              # Development task tracking
├── assets/
│   └── face_landmarker.task  # MediaPipe model (downloaded)
└── tests/
    ├── test_eye_metrics.py
    └── test_calibration.py
```

## Architecture

### Core Modules

1. **config.py** - Centralized configuration with JSON persistence
2. **eye_metrics.py** - EAR calculation, temporal smoothing, blink detection
3. **calibration.py** - Two-phase calibration (open/closed eyes)
4. **detector.py** - MediaPipe Face Landmarker wrapper with frame processing
5. **ui.py** - PySide6 GUI with video feed, status panels, settings

### Detection Pipeline

```
Webcam Frame → MediaPipe Face Landmarker → 468 Facial Landmarks
    → Extract 6 landmarks per eye → Calculate EAR
    → Temporal smoothing (moving average)
    → Hysteresis classification (OPEN/CLOSED/UNKNOWN)
    → Blink detection & closure duration tracking
```

### Eye Aspect Ratio (EAR)

```
EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

Where:
- p1, p4: Horizontal eye corners
- p2, p6: Upper eyelid landmarks
- p3, p5: Lower eyelid landmarks
```

## Testing

Run unit tests:
```bash
python -m pytest tests/ -v
```

Run with coverage:
```bash
python -m pytest tests/ --cov=. --cov-report=html
```

## Performance Optimization

For low-end laptops:
- Reduce camera resolution in settings (640x480 default)
- Decrease smoothing window (default: 5 frames)
- Disable face mesh overlay in settings
- Close other applications

Typical CPU usage: 15-30% on modern laptops, 30-50% on older hardware.

## Troubleshooting

### Camera not detected
```bash
# List video devices
ls /dev/video*

# Check camera permissions
sudo usermod -a -G video $USER
# Log out and back in
```

### Low detection rate
- Ensure good lighting on face
- Position face centrally in frame
- Run calibration (`C` key)
- Adjust sensitivity in settings panel

### Model not found
```bash
# Re-download model
rm assets/face_landmarker.task
wget https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
  -O assets/face_landmarker.task
```

### GUI issues on Wayland
```bash
# Force X11 backend
QT_QPA_PLATFORM=xcb python main.py
```

### MediaPipe warnings
The MediaPipe initialization logs (INFO/WARN about XNNPACK, EGL, etc.) are normal and can be suppressed by setting:
```bash
export ABSL_MIN_LOG_LEVEL=2  # Suppress INFO/WARN
python main.py
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [MediaPipe](https://mediapipe.dev/) for face landmark detection
- [OpenCV](https://opencv.org/) for image processing
- [PySide6](https://wiki.qt.io/Qt_for_Python) for GUI framework
- [NumPy](https://numpy.org/) for numerical computations

## Citation

If you use this project in research, please cite:

```bibtex
@software{eye_detector,
  title = {Eye Detector: Real-time Eye State Detection},
  author = {Eye Detector Contributors},
  year = {2024},
  url = {https://github.com/yourusername/eye-detector}
}
```