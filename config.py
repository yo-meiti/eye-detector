"""
Configuration management for the Eye Detector application.
"""

import json
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import Optional


@dataclass
class CameraConfig:
    """Camera configuration settings."""
    device_index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30


@dataclass
class DetectionConfig:
    """Face/eye detection configuration."""
    # MediaPipe Face Mesh settings
    max_num_faces: int = 1
    refine_landmarks: bool = True
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    # Eye Aspect Ratio thresholds
    ear_threshold: float = 0.25
    ear_closed_threshold: float = 0.20
    ear_open_threshold: float = 0.30

    # Temporal smoothing
    smoothing_window: int = 5
    blink_threshold_frames: int = 3
    long_closure_frames: int = 30  # Frames before considering prolonged closure

    # Calibration
    calibration_samples: int = 30
    calibration_duration_sec: float = 5.0


@dataclass
class UIConfig:
    """UI configuration settings."""
    window_title: str = "Eye Detector"
    window_width: int = 1200
    window_height: int = 800
    show_landmarks: bool = True
    show_ear_values: bool = True
    show_fps: bool = True
    theme: str = "dark"  # "dark" or "light"


@dataclass
class AppConfig:
    """Main application configuration."""
    camera: CameraConfig = field(default_factory=CameraConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    ui: UIConfig = field(default_factory=UIConfig)

    # Paths
    config_dir: Path = field(default_factory=lambda: Path.home() / ".config" / "eye_detector")
    config_file: Path = field(default_factory=lambda: Path.home() / ".config" / "eye_detector" / "config.json")
    calibration_file: Path = field(default_factory=lambda: Path.home() / ".config" / "eye_detector" / "calibration.json")

    def __post_init__(self):
        self.config_dir.mkdir(parents=True, exist_ok=True)

    def save(self) -> None:
        """Save configuration to JSON file."""
        data = {
            "camera": asdict(self.camera),
            "detection": asdict(self.detection),
            "ui": asdict(self.ui),
        }
        with open(self.config_file, 'w') as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls) -> 'AppConfig':
        """Load configuration from JSON file."""
        config = cls()
        if config.config_file.exists():
            try:
                with open(config.config_file, 'r') as f:
                    data = json.load(f)

                if "camera" in data:
                    config.camera = CameraConfig(**data["camera"])
                if "detection" in data:
                    config.detection = DetectionConfig(**data["detection"])
                if "ui" in data:
                    config.ui = UIConfig(**data["ui"])
            except (json.JSONDecodeError, TypeError, KeyError):
                pass  # Use defaults if loading fails
        return config


# Global config instance
config = AppConfig.load()


def get_config() -> AppConfig:
    """Get the global configuration instance."""
    return config


def save_config() -> None:
    """Save the global configuration."""
    config.save()