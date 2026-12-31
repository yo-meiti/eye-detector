"""
Unit tests for calibration module.
"""

import pytest
import numpy as np
import time
from unittest.mock import Mock, patch, MagicMock
from calibration import EyeCalibrator, CalibrationData
from config import DetectionConfig
from eye_metrics import EyeMetricsCalculator


class TestEyeCalibrator:
    """Tests for EyeCalibrator class."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create a mock config
        self.mock_config = Mock()
        self.mock_config.detection = DetectionConfig()
        self.mock_config.calibration_file = "/tmp/test_calibration.json"

        self.calculator = EyeMetricsCalculator(self.mock_config)
        self.calibrator = EyeCalibrator(self.mock_config)

    def test_initial_state(self):
        """Test initial calibrator state."""
        assert not self.calibrator.is_calibrating
        assert self.calibrator.calibration_phase == 0
        assert len(self.calibrator.open_samples_left) == 0
        assert len(self.calibrator.open_samples_right) == 0
        assert len(self.calibrator.closed_samples_left) == 0
        assert len(self.calibrator.closed_samples_right) == 0

    def test_start_calibration(self):
        """Test starting calibration."""
        self.calibrator.start_calibration()

        assert self.calibrator.is_calibrating
        assert self.calibrator.calibration_phase == 1
        assert self.calibrator.phase_start_time > 0
        assert len(self.calibrator.open_samples_left) == 0
        assert len(self.calibrator.open_samples_right) == 0

    def test_stop_calibration(self):
        """Test stopping calibration."""
        self.calibrator.start_calibration()
        self.calibrator.stop_calibration()

        assert not self.calibrator.is_calibrating
        assert self.calibrator.calibration_phase == 0

    def test_get_calibration_status_idle(self):
        """Test calibration status when idle."""
        phase_name, elapsed, samples, total = self.calibrator.get_calibration_status()
        assert phase_name == "IDLE"
        assert elapsed == 0.0
        assert samples == 0
        assert total == 0

    def test_get_calibration_status_open_phase(self):
        """Test calibration status during open phase."""
        self.calibrator.start_calibration()
        # Add some samples
        self.calibrator.open_samples_left = [0.3] * 10
        self.calibrator.open_samples_right = [0.3] * 10

        phase_name, elapsed, samples, total = self.calibrator.get_calibration_status()
        assert phase_name == "OPEN_EYES"
        assert elapsed >= 0
        assert samples == 20
        assert total == self.mock_config.detection.calibration_samples * 2

    def test_get_calibration_status_closed_phase(self):
        """Test calibration status during closed phase."""
        self.calibrator.start_calibration()
        self.calibrator.calibration_phase = 2
        self.calibrator.phase_start_time = time.time()
        self.calibrator.closed_samples_left = [0.15] * 10
        self.calibrator.closed_samples_right = [0.15] * 10

        phase_name, elapsed, samples, total = self.calibrator.get_calibration_status()
        assert phase_name == "CLOSE_EYES"
        assert samples == 20
        assert total == self.mock_config.detection.calibration_samples * 2

    @patch('calibration.time.time')
    def test_process_frame_open_phase(self, mock_time):
        """Test processing frames during open phase."""
        mock_time.return_value = 1000.0
        self.calibrator.start_calibration()

        # Create mock landmarks
        landmarks = np.zeros((468, 3), dtype=np.float32)
        # Set eye landmarks to produce specific EAR values
        # Left eye indices: [33, 160, 158, 133, 153, 144]
        # Right eye indices: [362, 385, 387, 263, 373, 380]
        # For EAR ~0.3: horizontal=10, vertical=3
        landmarks[33] = [0, 0, 0]      # p1
        landmarks[160] = [3, -3, 0]    # p2
        landmarks[158] = [7, -3, 0]    # p3
        landmarks[133] = [10, 0, 0]    # p4
        landmarks[153] = [7, 3, 0]     # p5
        landmarks[144] = [3, 3, 0]     # p6

        landmarks[362] = [0, 0, 0]
        landmarks[385] = [3, -3, 0]
        landmarks[387] = [7, -3, 0]
        landmarks[263] = [10, 0, 0]
        landmarks[373] = [7, 3, 0]
        landmarks[380] = [3, 3, 0]

        result = self.calibrator.process_frame(landmarks)
        assert result is None  # Not complete yet
        assert len(self.calibrator.open_samples_left) == 1
        assert len(self.calibrator.open_samples_right) == 1

    @patch('calibration.time.time')
    def test_process_frame_phase_transition(self, mock_time):
        """Test phase transition from open to closed."""
        # Start at time 1000
        mock_time.return_value = 1000.0
        self.calibrator.start_calibration()

        landmarks = np.zeros((468, 3), dtype=np.float32)
        # Set landmarks for EAR ~0.3
        for idx in [33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380]:
            landmarks[idx] = [float(idx % 10), float(idx % 5), 0.0]
        landmarks[33] = [0, 0, 0]
        landmarks[133] = [10, 0, 0]
        landmarks[263] = [10, 0, 0]
        landmarks[362] = [0, 0, 0]

        # Process frames during open phase
        for i in range(10):
            mock_time.return_value = 1000.0 + i * 0.1
            self.calibrator.process_frame(landmarks)

        # Advance time past calibration duration (5 seconds)
        mock_time.return_value = 1005.5
        result = self.calibrator.process_frame(landmarks)

        # Should have transitioned to closed phase
        assert self.calibrator.calibration_phase == 2
        assert result is None

    @patch('calibration.time.time')
    def test_finalize_calibration(self, mock_time):
        """Test calibration finalization."""
        mock_time.return_value = 1000.0
        self.calibrator.start_calibration()

        # Create landmarks for open eyes (EAR ~0.6)
        landmarks_open = np.zeros((468, 3), dtype=np.float32)
        landmarks_open[33] = [0, 0, 0]
        landmarks_open[160] = [3, -3, 0]
        landmarks_open[158] = [7, -3, 0]
        landmarks_open[133] = [10, 0, 0]
        landmarks_open[153] = [7, 3, 0]
        landmarks_open[144] = [3, 3, 0]
        landmarks_open[362] = [0, 0, 0]
        landmarks_open[385] = [3, -3, 0]
        landmarks_open[387] = [7, -3, 0]
        landmarks_open[263] = [10, 0, 0]
        landmarks_open[373] = [7, 3, 0]
        landmarks_open[380] = [3, 3, 0]

        # Create landmarks for closed eyes (EAR ~0.1)
        landmarks_closed = np.zeros((468, 3), dtype=np.float32)
        landmarks_closed[33] = [0, 0, 0]
        landmarks_closed[160] = [3, -0.5, 0]
        landmarks_closed[158] = [7, -0.5, 0]
        landmarks_closed[133] = [10, 0, 0]
        landmarks_closed[153] = [7, 0.5, 0]
        landmarks_closed[144] = [3, 0.5, 0]
        landmarks_closed[362] = [0, 0, 0]
        landmarks_closed[385] = [3, -0.5, 0]
        landmarks_closed[387] = [7, -0.5, 0]
        landmarks_closed[263] = [10, 0, 0]
        landmarks_closed[373] = [7, 0.5, 0]
        landmarks_closed[380] = [3, 0.5, 0]

        # Simulate open phase - need enough frames for 5 seconds
        # At 0.1s intervals, need 50 frames to reach 5 seconds
        result = None
        for i in range(55):  # Go slightly past 5 seconds
            mock_time.return_value = 1000.0 + i * 0.1
            result = self.calibrator.process_frame(landmarks_open)

        # Should have transitioned to closed phase
        assert self.calibrator.calibration_phase == 2
        assert result is None  # Transition frame returns None

        # Simulate closed phase - need 5 seconds
        result = None
        calibration_result = None
        for i in range(55):  # Go slightly past 5 seconds
            mock_time.return_value = 1005.5 + i * 0.1  # Start from transition time
            result = self.calibrator.process_frame(landmarks_closed)
            if result is not None:
                calibration_result = result

        # Should have completed calibration
        assert calibration_result is not None
        assert isinstance(calibration_result, CalibrationData)
        assert calibration_result.calibrated
        assert calibration_result.left_ear_open_mean > calibration_result.left_ear_closed_mean
        assert calibration_result.right_ear_open_mean > calibration_result.right_ear_closed_mean
        assert calibration_result.recommended_closed_threshold > 0
        assert calibration_result.recommended_open_threshold > calibration_result.recommended_closed_threshold

    def test_save_load_calibration(self, tmp_path):
        """Test saving and loading calibration data."""
        calib_file = tmp_path / "test_cal.json"
        self.calibrator.calibration_file = calib_file

        # Create calibration data
        self.calibrator.calibration_data = CalibrationData(
            left_ear_open_mean=0.35,
            left_ear_open_std=0.02,
            left_ear_closed_mean=0.15,
            left_ear_closed_std=0.01,
            right_ear_open_mean=0.34,
            right_ear_open_std=0.02,
            right_ear_closed_mean=0.16,
            right_ear_closed_std=0.01,
            recommended_closed_threshold=0.22,
            recommended_open_threshold=0.28,
            calibrated=True,
            timestamp=time.time()
        )

        # Save
        self.calibrator.save_calibration()

        # Create new calibrator and load
        new_calibrator = EyeCalibrator(self.mock_config)
        new_calibrator.calibration_file = calib_file
        loaded = new_calibrator.load_calibration()

        assert loaded
        assert new_calibrator.calibration_data.calibrated
        assert abs(new_calibrator.calibration_data.left_ear_open_mean - 0.35) < 0.001
        assert abs(new_calibrator.calibration_data.recommended_closed_threshold - 0.22) < 0.001

    def test_load_nonexistent_calibration(self):
        """Test loading calibration when file doesn't exist."""
        self.calibrator.calibration_file = "/tmp/nonexistent_cal.json"
        loaded = self.calibrator.load_calibration()
        assert not loaded

    def test_apply_calibration(self):
        """Test applying calibration thresholds to detection config."""
        self.calibrator.calibration_data = CalibrationData(
            recommended_closed_threshold=0.22,
            recommended_open_threshold=0.28,
            calibrated=True
        )

        self.calibrator.apply_calibration()

        assert self.mock_config.detection.ear_closed_threshold == 0.22
        assert self.mock_config.detection.ear_open_threshold == 0.28

    def test_reset_calibration(self):
        """Test resetting calibration to defaults."""
        # Set non-default thresholds
        self.mock_config.detection.ear_closed_threshold = 0.25
        self.mock_config.detection.ear_open_threshold = 0.35

        self.calibrator.calibration_data = CalibrationData(
            recommended_closed_threshold=0.22,
            recommended_open_threshold=0.28,
            calibrated=True
        )

        self.calibrator.reset_calibration()

        assert self.mock_config.detection.ear_closed_threshold == 0.20
        assert self.mock_config.detection.ear_open_threshold == 0.30
        assert not self.calibrator.calibration_data.calibrated

    def test_get_instruction(self):
        """Test getting calibration instructions."""
        # Idle
        assert "Press 'C' to start calibration" in self.calibrator.get_instruction()

        # Open phase
        self.calibrator.start_calibration()
        assert "OPEN" in self.calibrator.get_instruction()

        # Closed phase
        self.calibrator.calibration_phase = 2
        assert "CLOSED" in self.calibrator.get_instruction()

        # Complete
        self.calibrator.calibration_phase = 3
        assert "complete" in self.calibrator.get_instruction().lower()


class TestCalibrationData:
    """Tests for CalibrationData dataclass."""

    def test_default_values(self):
        """Test default values."""
        data = CalibrationData()
        assert data.left_ear_open_mean == 0.0
        assert data.left_ear_closed_mean == 0.0
        assert data.recommended_closed_threshold == 0.20
        assert data.recommended_open_threshold == 0.30
        assert not data.calibrated
        assert data.timestamp == 0.0

    def test_custom_values(self):
        """Test custom values."""
        data = CalibrationData(
            left_ear_open_mean=0.35,
            recommended_closed_threshold=0.22,
            calibrated=True,
            timestamp=1234567890.0
        )
        assert data.left_ear_open_mean == 0.35
        assert data.recommended_closed_threshold == 0.22
        assert data.calibrated
        assert data.timestamp == 1234567890.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])