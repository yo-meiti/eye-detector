"""
Calibration module for adaptive eye detection thresholds.
Automatically adjusts EAR thresholds based on user's eye characteristics.
"""

import json
import time
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, List, Tuple
from config import get_config
from eye_metrics import EyeMetricsCalculator, EyeState


@dataclass
class CalibrationData:
    """Stores calibration results."""
    left_ear_open_mean: float = 0.0
    left_ear_open_std: float = 0.0
    left_ear_closed_mean: float = 0.0
    left_ear_closed_std: float = 0.0
    right_ear_open_mean: float = 0.0
    right_ear_open_std: float = 0.0
    right_ear_closed_mean: float = 0.0
    right_ear_closed_std: float = 0.0
    recommended_closed_threshold: float = 0.20
    recommended_open_threshold: float = 0.30
    calibrated: bool = False
    timestamp: float = 0.0


class EyeCalibrator:
    """
    Handles calibration of eye detection thresholds.

    Calibration process:
    1. User keeps eyes OPEN for N seconds - collect open EAR samples
    2. User keeps eyes CLOSED for N seconds - collect closed EAR samples
    3. Calculate statistics and recommend optimal thresholds
    """

    def __init__(self, config=None):
        self.config = config or get_config()
        self.detection_config = self.config.detection
        self.calculator = EyeMetricsCalculator(self.config)

        # Calibration state
        self.is_calibrating = False
        self.calibration_phase = 0  # 0=idle, 1=open, 2=closed
        self.phase_start_time = 0.0
        self.open_samples_left: List[float] = []
        self.open_samples_right: List[float] = []
        self.closed_samples_left: List[float] = []
        self.closed_samples_right: List[float] = []

        # Calibration data
        self.calibration_data = CalibrationData()
        self.calibration_file = self.config.calibration_file

    def start_calibration(self):
        """Start the calibration process."""
        self.is_calibrating = True
        self.calibration_phase = 1  # Start with OPEN phase
        self.phase_start_time = time.time()
        self.open_samples_left.clear()
        self.open_samples_right.clear()
        self.closed_samples_left.clear()
        self.closed_samples_right.clear()
        self.calibration_data = CalibrationData()

    def stop_calibration(self):
        """Stop calibration and reset state."""
        self.is_calibrating = False
        self.calibration_phase = 0

    def get_calibration_status(self) -> Tuple[str, float, int, int]:
        """
        Get current calibration status.

        Returns:
            Tuple of (phase_name, elapsed_time, samples_collected, total_samples_needed)
        """
        if not self.is_calibrating:
            return ("IDLE", 0.0, 0, 0)

        elapsed = time.time() - self.phase_start_time
        duration = self.detection_config.calibration_duration_sec

        if self.calibration_phase == 1:
            phase_name = "OPEN_EYES"
            samples = len(self.open_samples_left) + len(self.open_samples_right)
            total_needed = self.detection_config.calibration_samples * 2
        elif self.calibration_phase == 2:
            phase_name = "CLOSE_EYES"
            samples = len(self.closed_samples_left) + len(self.closed_samples_right)
            total_needed = self.detection_config.calibration_samples * 2
        else:
            phase_name = "COMPLETE"
            samples = total_needed = 0

        return (phase_name, elapsed, samples, total_needed)

    def process_frame(self, landmarks: np.ndarray) -> Optional[CalibrationData]:
        """
        Process a frame during calibration.

        Args:
            landmarks: Face landmarks from MediaPipe

        Returns:
            CalibrationData if calibration complete, None otherwise
        """
        if not self.is_calibrating or landmarks is None:
            return None

        # Calculate EAR for both eyes
        left_ear = self.calculator.calculate_ear(landmarks, self.calculator.LEFT_EYE_INDICES)
        right_ear = self.calculator.calculate_ear(landmarks, self.calculator.RIGHT_EYE_INDICES)

        # Smooth the EAR values
        left_ear = self.calculator.smooth_ear(left_ear, 'left')
        right_ear = self.calculator.smooth_ear(right_ear, 'right')

        current_time = time.time()
        elapsed = current_time - self.phase_start_time
        duration = self.detection_config.calibration_duration_sec

        if self.calibration_phase == 1:  # OPEN eyes phase
            self.open_samples_left.append(left_ear)
            self.open_samples_right.append(right_ear)

            if elapsed >= duration:
                # Switch to CLOSED phase
                self.calibration_phase = 2
                self.phase_start_time = current_time

        elif self.calibration_phase == 2:  # CLOSED eyes phase
            self.closed_samples_left.append(left_ear)
            self.closed_samples_right.append(right_ear)

            if elapsed >= duration:
                # Calibration complete, compute results
                self.calibration_phase = 3
                return self._finalize_calibration()

        return None

    def _finalize_calibration(self) -> CalibrationData:
        """Compute final calibration thresholds from collected samples."""
        # Convert to numpy arrays
        open_left = np.array(self.open_samples_left)
        open_right = np.array(self.open_samples_right)
        closed_left = np.array(self.closed_samples_left)
        closed_right = np.array(self.closed_samples_right)

        # Calculate statistics
        self.calibration_data.left_ear_open_mean = float(np.mean(open_left)) if len(open_left) > 0 else 0.0
        self.calibration_data.left_ear_open_std = float(np.std(open_left)) if len(open_left) > 0 else 0.0
        self.calibration_data.left_ear_closed_mean = float(np.mean(closed_left)) if len(closed_left) > 0 else 0.0
        self.calibration_data.left_ear_closed_std = float(np.std(closed_left)) if len(closed_left) > 0 else 0.0

        self.calibration_data.right_ear_open_mean = float(np.mean(open_right)) if len(open_right) > 0 else 0.0
        self.calibration_data.right_ear_open_std = float(np.std(open_right)) if len(open_right) > 0 else 0.0
        self.calibration_data.right_ear_closed_mean = float(np.mean(closed_right)) if len(closed_right) > 0 else 0.0
        self.calibration_data.right_ear_closed_std = float(np.std(closed_right)) if len(closed_right) > 0 else 0.0

        # Compute recommended thresholds
        # Closed threshold: midpoint between closed mean and open mean, biased toward closed
        left_mid = (self.calibration_data.left_ear_closed_mean + self.calibration_data.left_ear_open_mean) / 2
        right_mid = (self.calibration_data.right_ear_closed_mean + self.calibration_data.right_ear_open_mean) / 2

        # Use the more conservative (higher) midpoint for closed threshold
        recommended_closed = max(left_mid, right_mid)
        # Open threshold: slightly above closed threshold
        recommended_open = recommended_closed + 0.05

        # Clamp to reasonable ranges
        self.calibration_data.recommended_closed_threshold = float(np.clip(recommended_closed, 0.15, 0.35))
        self.calibration_data.recommended_open_threshold = float(np.clip(recommended_open, 0.20, 0.40))

        self.calibration_data.calibrated = True
        self.calibration_data.timestamp = time.time()

        # Save calibration
        self.save_calibration()

        # Apply to detection config
        self.detection_config.ear_closed_threshold = self.calibration_data.recommended_closed_threshold
        self.detection_config.ear_open_threshold = self.calibration_data.recommended_open_threshold

        # Reset calibration state
        self.is_calibrating = False
        self.calibration_phase = 0

        return self.calibration_data

    def save_calibration(self):
        """Save calibration data to file."""
        try:
            data = asdict(self.calibration_data)
            with open(self.calibration_file, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Failed to save calibration: {e}")

    def load_calibration(self) -> bool:
        """Load calibration data from file."""
        try:
            if self.calibration_file.exists():
                with open(self.calibration_file, 'r') as f:
                    data = json.load(f)
                self.calibration_data = CalibrationData(**data)

                # Apply loaded thresholds
                if self.calibration_data.calibrated:
                    self.detection_config.ear_closed_threshold = self.calibration_data.recommended_closed_threshold
                    self.detection_config.ear_open_threshold = self.calibration_data.recommended_open_threshold
                    return True
        except Exception as e:
            print(f"Failed to load calibration: {e}")
        return False

    def apply_calibration(self):
        """Apply current calibration thresholds to detection config."""
        if self.calibration_data.calibrated:
            self.detection_config.ear_closed_threshold = self.calibration_data.recommended_closed_threshold
            self.detection_config.ear_open_threshold = self.calibration_data.recommended_open_threshold

    def reset_calibration(self):
        """Reset to default thresholds."""
        self.detection_config.ear_closed_threshold = 0.20
        self.detection_config.ear_open_threshold = 0.30
        self.calibration_data = CalibrationData()
        cal_path = Path(self.calibration_file)
        if cal_path.exists():
            cal_path.unlink()

    def get_instruction(self) -> str:
        """Get user instruction for current calibration phase."""
        if not self.is_calibrating:
            return "Press 'C' to start calibration"

        if self.calibration_phase == 1:
            remaining = max(0, self.detection_config.calibration_duration_sec - (time.time() - self.phase_start_time))
            return f"Keep eyes OPEN - {remaining:.1f}s remaining"
        elif self.calibration_phase == 2:
            remaining = max(0, self.detection_config.calibration_duration_sec - (time.time() - self.phase_start_time))
            return f"Keep eyes CLOSED - {remaining:.1f}s remaining"
        elif self.calibration_phase == 3:
            return "Calibration complete!"

        return ""