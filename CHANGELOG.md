# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2024-12-31

### Added
- Real-time eye state detection (OPEN/CLOSED/UNKNOWN) for both eyes independently
- Eye Aspect Ratio (EAR) calculation using MediaPipe 468 facial landmarks
- Temporal smoothing with configurable window size
- Hysteresis-based classification to prevent flickering
- Blink counting and eye closure duration tracking
- Two-phase adaptive calibration (open eyes → closed eyes)
- Modern PySide6 GUI with live webcam preview
- Multiple camera support with device selection
- Real-time sensitivity adjustment (thresholds, smoothing, blink threshold)
- Keyboard shortcuts (ESC, C, S, F11)
- Configuration persistence (JSON-based)
- Cross-platform support (Linux, macOS, Windows)
- Comprehensive unit tests (37 tests passing)
- CLI mode for headless operation

### Technical Details
- MediaPipe Face Landmarker v0.10.35 (legacy API compatible)
- OpenCV for webcam access and image processing
- NumPy for numerical computations
- PySide6 for GUI framework
- CPU-only processing (no GPU required)

## [Unreleased]

### Planned
- Export session data (CSV/JSON)
- Head pose estimation
- Gaze direction tracking
- Drowsiness alert system
- Docker support
- GitHub Actions CI/CD
- Homebrew package (macOS)
- Chocolatey package (Windows)