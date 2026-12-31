"""
Unit tests for eye_metrics module.
"""

import pytest
import numpy as np
from eye_metrics import (
    EyeMetricsCalculator,
    EyeState,
    EyeMetrics,
    calculate_ear_simple,
    BlinkInfo
)


class TestEyeMetricsCalculator:
    """Tests for EyeMetricsCalculator class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.calculator = EyeMetricsCalculator()

    def test_calculate_ear_basic(self):
        """Test basic EAR calculation with known values."""
        # Create synthetic eye landmarks forming a perfect eye
        # Horizontal distance = 10, Vertical distances = 6 each (from -3 to 3)
        # EAR = (6 + 6) / (2 * 10) = 12/20 = 0.6
        landmarks = np.array([
            [0, 0],    # p1 - left corner
            [3, -3],   # p2 - upper left
            [7, -3],   # p3 - upper right
            [10, 0],   # p4 - right corner
            [7, 3],    # p5 - lower right
            [3, 3],    # p6 - lower left
        ], dtype=np.float32)

        ear = self.calculator.calculate_ear(landmarks, [0, 1, 2, 3, 4, 5])
        assert abs(ear - 0.6) < 0.01

    def test_calculate_ear_closed_eye(self):
        """Test EAR calculation for closed eye (very small vertical distance)."""
        # Nearly closed eye: vertical distance ~1 (from -0.5 to 0.5), horizontal = 10
        # EAR = (1 + 1) / (2 * 10) = 2/20 = 0.1
        landmarks = np.array([
            [0, 0],      # p1
            [3, -0.5],   # p2
            [7, -0.5],   # p3
            [10, 0],     # p4
            [7, 0.5],    # p5
            [3, 0.5],    # p6
        ], dtype=np.float32)

        ear = self.calculator.calculate_ear(landmarks, [0, 1, 2, 3, 4, 5])
        assert ear < 0.15  # Slightly higher threshold due to actual calculation

    def test_calculate_ear_open_eye(self):
        """Test EAR calculation for wide open eye."""
        # Wide open eye: vertical distance = 5, horizontal = 10
        # EAR = (5 + 5) / (2 * 10) = 10/20 = 0.5
        landmarks = np.array([
            [0, 0],    # p1
            [3, -5],   # p2
            [7, -5],   # p3
            [10, 0],   # p4
            [7, 5],    # p5
            [3, 5],    # p6
        ], dtype=np.float32)

        ear = self.calculator.calculate_ear(landmarks, [0, 1, 2, 3, 4, 5])
        assert ear > 0.4

    def test_calculate_ear_zero_horizontal(self):
        """Test EAR calculation with zero horizontal distance (should return 0)."""
        landmarks = np.array([
            [5, 0],    # p1 - same as p4
            [5, -3],   # p2
            [5, -3],   # p3
            [5, 0],    # p4 - same as p1
            [5, 3],    # p5
            [5, 3],    # p6
        ], dtype=np.float32)

        ear = self.calculator.calculate_ear(landmarks, [0, 1, 2, 3, 4, 5])
        assert ear == 0.0

    def test_calculate_ear_3d_landmarks(self):
        """Test EAR calculation with 3D landmarks (should use only x,y)."""
        landmarks = np.array([
            [0, 0, 0],      # p1
            [3, -3, 1],     # p2
            [7, -3, 1],     # p3
            [10, 0, 0],     # p4
            [7, 3, 1],      # p5
            [3, 3, 1],      # p6
        ], dtype=np.float32)

        ear = self.calculator.calculate_ear(landmarks, [0, 1, 2, 3, 4, 5])
        assert abs(ear - 0.6) < 0.01

    def test_calculate_ear_invalid_landmarks(self):
        """Test EAR calculation with insufficient landmarks."""
        landmarks = np.array([[0, 0], [1, 1]], dtype=np.float32)
        ear = self.calculator.calculate_ear(landmarks, [0, 1, 2, 3, 4, 5])
        assert ear == 0.0

    def test_calculate_ear_none_landmarks(self):
        """Test EAR calculation with None landmarks."""
        ear = self.calculator.calculate_ear(None, [0, 1, 2, 3, 4, 5])
        assert ear == 0.0

    def test_classify_eye_state_open(self):
        """Test classification of open eye."""
        state = self.calculator.classify_eye_state(0.35, EyeState.UNKNOWN)
        assert state == EyeState.OPEN

        state = self.calculator.classify_eye_state(0.35, EyeState.OPEN)
        assert state == EyeState.OPEN

    def test_classify_eye_state_closed(self):
        """Test classification of closed eye."""
        state = self.calculator.classify_eye_state(0.15, EyeState.UNKNOWN)
        assert state == EyeState.CLOSED

        state = self.calculator.classify_eye_state(0.15, EyeState.CLOSED)
        assert state == EyeState.CLOSED

    def test_classify_eye_state_hysteresis_open_to_closed(self):
        """Test hysteresis when transitioning from open to closed."""
        # Eye was open, needs lower threshold to close
        state = self.calculator.classify_eye_state(0.22, EyeState.OPEN)
        # 0.22 is between closed (0.20) and open (0.30) thresholds
        # With hysteresis from OPEN, should stay OPEN
        assert state == EyeState.OPEN

    def test_classify_eye_state_hysteresis_closed_to_open(self):
        """Test hysteresis when transitioning from closed to open."""
        # Eye was closed, needs higher threshold to open
        state = self.calculator.classify_eye_state(0.22, EyeState.CLOSED)
        # 0.22 is between closed (0.20) and open (0.30) thresholds
        # With hysteresis from CLOSED, should stay CLOSED
        assert state == EyeState.CLOSED

    def test_smooth_ear(self):
        """Test temporal smoothing of EAR values."""
        # Add several values
        for i in range(5):
            smoothed = self.calculator.smooth_ear(0.3 + i * 0.01, 'left')

        # Average should be around 0.32
        assert 0.31 < smoothed < 0.33

    def test_smooth_ear_separate_buffers(self):
        """Test that left and right eyes have separate smoothing buffers."""
        self.calculator.smooth_ear(0.3, 'left')
        self.calculator.smooth_ear(0.4, 'right')

        left_smoothed = self.calculator.smooth_ear(0.3, 'left')
        right_smoothed = self.calculator.smooth_ear(0.4, 'right')

        assert left_smoothed == 0.3
        assert right_smoothed == 0.4

    def test_process_eye(self):
        """Test complete eye processing pipeline."""
        landmarks = np.array([
            [0, 0],    # p1
            [3, -3],   # p2
            [7, -3],   # p3
            [10, 0],   # p4
            [7, 3],    # p5
            [3, 3],    # p6
        ], dtype=np.float32)

        metrics = self.calculator.process_eye(
            landmarks,
            [0, 1, 2, 3, 4, 5],
            'left',
            EyeState.UNKNOWN
        )

        assert isinstance(metrics, EyeMetrics)
        assert metrics.ear > 0
        assert metrics.state in [EyeState.OPEN, EyeState.CLOSED, EyeState.UNKNOWN]
        assert metrics.landmarks is not None
        assert metrics.smoothed_ear > 0

    def test_update_blink_detection_single_blink(self):
        """Test blink detection for a single blink."""
        # Simulate: open -> closed (3 frames) -> open
        # Note: Current implementation counts blinks per eye, so both eyes blinking = 2 blinks
        self.calculator.reset()

        # Open frames
        for _ in range(5):
            blinks, l_closed, r_closed = self.calculator.update_blink_detection(
                EyeState.OPEN, EyeState.OPEN)
        assert blinks == 0

        # Closed frames (blink)
        for _ in range(3):
            blinks, l_closed, r_closed = self.calculator.update_blink_detection(
                EyeState.CLOSED, EyeState.CLOSED)

        # Open again - blink should be counted (once per eye = 2 total)
        blinks, l_closed, r_closed = self.calculator.update_blink_detection(
            EyeState.OPEN, EyeState.OPEN)
        assert blinks == 2  # One blink per eye

    def test_update_blink_detection_prolonged_closure(self):
        """Test prolonged closure detection."""
        self.calculator.reset()

        # Closed for many frames
        for _ in range(35):
            blinks, l_closed, r_closed = self.calculator.update_blink_detection(
                EyeState.CLOSED, EyeState.CLOSED)

        assert self.calculator.is_prolonged_closure('left')
        assert self.calculator.is_prolonged_closure('right')
        assert l_closed >= 30

    def test_reset(self):
        """Test reset functionality."""
        # Add some data
        self.calculator.smooth_ear(0.3, 'left')
        self.calculator.update_blink_detection(EyeState.CLOSED, EyeState.CLOSED)

        # Reset
        self.calculator.reset()

        assert len(self.calculator.left_ear_history) == 0
        assert len(self.calculator.right_ear_history) == 0
        assert self.calculator.total_blinks == 0
        assert self.calculator.left_closed_frames == 0
        assert self.calculator.right_closed_frames == 0


class TestCalculateEarSimple:
    """Tests for the standalone calculate_ear_simple function."""

    def test_basic_calculation(self):
        """Test basic EAR calculation."""
        landmarks = np.array([
            [0, 0],    # p1
            [3, -3],   # p2
            [7, -3],   # p3
            [10, 0],   # p4
            [7, 3],    # p5
            [3, 3],    # p6
        ], dtype=np.float32)

        ear = calculate_ear_simple(landmarks, [0, 1, 2, 3, 4, 5])
        assert abs(ear - 0.6) < 0.01


class TestEyeMetricsDataclass:
    """Tests for EyeMetrics dataclass."""

    def test_default_values(self):
        """Test default values."""
        metrics = EyeMetrics()
        assert metrics.ear == 0.0
        assert metrics.state == EyeState.UNKNOWN
        assert metrics.landmarks is None
        assert metrics.smoothed_ear == 0.0

    def test_custom_values(self):
        """Test custom values."""
        landmarks = np.array([[0, 0], [1, 1]])
        metrics = EyeMetrics(
            ear=0.25,
            state=EyeState.OPEN,
            landmarks=landmarks,
            smoothed_ear=0.24
        )
        assert metrics.ear == 0.25
        assert metrics.state == EyeState.OPEN
        assert np.array_equal(metrics.landmarks, landmarks)
        assert metrics.smoothed_ear == 0.24


class TestBlinkInfoDataclass:
    """Tests for BlinkInfo dataclass."""

    def test_default_values(self):
        """Test default values."""
        blink = BlinkInfo()
        assert blink.timestamp == 0.0
        assert blink.duration_frames == 0
        assert blink.min_ear == 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])