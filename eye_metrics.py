"""
Eye metrics calculation module.
Handles Eye Aspect Ratio (EAR) calculation, eye state classification,
and temporal smoothing for stable detection.
"""

import numpy as np
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Tuple
from config import get_config


class EyeState(Enum):
    """Eye state enumeration."""
    UNKNOWN = "UNKNOWN"
    OPEN = "OPEN"
    CLOSED = "CLOSED"


@dataclass
class EyeMetrics:
    """Metrics for a single eye."""
    ear: float = 0.0
    state: EyeState = EyeState.UNKNOWN
    landmarks: Optional[np.ndarray] = None
    smoothed_ear: float = 0.0


@dataclass
class BlinkInfo:
    """Information about a detected blink."""
    timestamp: float = 0.0
    duration_frames: int = 0
    min_ear: float = 1.0


class EyeMetricsCalculator:
    """
    Calculates Eye Aspect Ratio (EAR) and classifies eye state.

    EAR Formula: (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    where p1-p6 are the 6 landmarks around the eye.
    """

    # MediaPipe Face Mesh landmark indices for eyes
    # Left eye (from user's perspective - right side of face)
    LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
    # Right eye (from user's perspective - left side of face)
    RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

    # Alternative indices for more precise calculation
    LEFT_EYE_INDICES_FULL = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
    RIGHT_EYE_INDICES_FULL = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

    def __init__(self, config=None):
        self.config = config or get_config()
        self.detection_config = self.config.detection

        # Temporal smoothing buffers
        self.left_ear_history: deque = deque(maxlen=self.detection_config.smoothing_window)
        self.right_ear_history: deque = deque(maxlen=self.detection_config.smoothing_window)

        # Blink detection state
        self.left_blink_counter = 0
        self.right_blink_counter = 0
        self.left_closed_frames = 0
        self.right_closed_frames = 0
        self.total_blinks = 0

        # For prolonged closure detection
        self.left_prolonged_closure = False
        self.right_prolonged_closure = False

    def calculate_ear(self, landmarks: np.ndarray, eye_indices: List[int]) -> float:
        """
        Calculate Eye Aspect Ratio (EAR) for given eye landmarks.

        Args:
            landmarks: Array of shape (N, 3) or (N, 2) with face landmarks
            eye_indices: List of 6 landmark indices for the eye

        Returns:
            EAR value (float)
        """
        if landmarks is None or len(landmarks) < max(eye_indices) + 1:
            return 0.0

        # Extract the 6 eye landmarks
        # Order: [p1, p2, p3, p4, p5, p6] where:
        # p1, p4 are horizontal corners
        # p2, p6 are upper vertical points
        # p3, p5 are lower vertical points
        eye_points = landmarks[eye_indices]

        # Handle both 2D and 3D landmarks
        if eye_points.shape[1] >= 2:
            eye_points = eye_points[:, :2]

        # Calculate vertical distances
        # ||p2 - p6|| (upper eyelid)
        vertical_1 = np.linalg.norm(eye_points[1] - eye_points[5])
        # ||p3 - p5|| (lower eyelid)
        vertical_2 = np.linalg.norm(eye_points[2] - eye_points[4])

        # Calculate horizontal distance
        # ||p1 - p4|| (eye width)
        horizontal = np.linalg.norm(eye_points[0] - eye_points[3])

        # Avoid division by zero
        if horizontal == 0:
            return 0.0

        # EAR = (vertical_1 + vertical_2) / (2 * horizontal)
        ear = (vertical_1 + vertical_2) / (2.0 * horizontal)

        return float(ear)

    def classify_eye_state(self, ear: float, prev_state: EyeState = EyeState.UNKNOWN) -> EyeState:
        """
        Classify eye state based on EAR value with hysteresis.

        Args:
            ear: Current Eye Aspect Ratio
            prev_state: Previous eye state for hysteresis

        Returns:
            EyeState enum value
        """
        closed_thresh = self.detection_config.ear_closed_threshold
        open_thresh = self.detection_config.ear_open_threshold

        # Hysteresis: use different thresholds for opening vs closing
        if prev_state == EyeState.CLOSED:
            # Eye was closed, need higher EAR to consider it open
            if ear > open_thresh:
                return EyeState.OPEN
            else:
                return EyeState.CLOSED
        elif prev_state == EyeState.OPEN:
            # Eye was open, need lower EAR to consider it closed
            if ear < closed_thresh:
                return EyeState.CLOSED
            else:
                return EyeState.OPEN
        else:
            # Unknown state, use middle threshold
            mid_thresh = (closed_thresh + open_thresh) / 2
            if ear < mid_thresh:
                return EyeState.CLOSED
            else:
                return EyeState.OPEN

    def smooth_ear(self, ear: float, eye_side: str) -> float:
        """
        Apply temporal smoothing to EAR values.

        Args:
            ear: Current EAR value
            eye_side: 'left' or 'right'

        Returns:
            Smoothed EAR value
        """
        if eye_side == 'left':
            self.left_ear_history.append(ear)
            if len(self.left_ear_history) > 0:
                return float(np.mean(self.left_ear_history))
        else:
            self.right_ear_history.append(ear)
            if len(self.right_ear_history) > 0:
                return float(np.mean(self.right_ear_history))
        return ear

    def process_eye(self, landmarks: np.ndarray, eye_indices: List[int],
                    eye_side: str, prev_state: EyeState) -> EyeMetrics:
        """
        Process a single eye: calculate EAR, smooth, and classify state.

        Args:
            landmarks: Face landmarks array
            eye_indices: Eye landmark indices
            eye_side: 'left' or 'right'
            prev_state: Previous eye state

        Returns:
            EyeMetrics object
        """
        # Calculate raw EAR
        raw_ear = self.calculate_ear(landmarks, eye_indices)

        # Apply temporal smoothing
        smoothed_ear = self.smooth_ear(raw_ear, eye_side)

        # Classify state with hysteresis
        state = self.classify_eye_state(smoothed_ear, prev_state)

        # Extract eye landmarks for visualization
        eye_landmarks = landmarks[eye_indices] if landmarks is not None else None

        return EyeMetrics(
            ear=raw_ear,
            state=state,
            landmarks=eye_landmarks,
            smoothed_ear=smoothed_ear
        )

    def update_blink_detection(self, left_state: EyeState, right_state: EyeState) -> Tuple[int, int, int]:
        """
        Update blink counters and detect blinks.

        Args:
            left_state: Current left eye state
            right_state: Current right eye state

        Returns:
            Tuple of (total_blinks, left_closed_duration, right_closed_duration)
        """
        # Left eye
        if left_state == EyeState.CLOSED:
            self.left_closed_frames += 1
            if self.left_closed_frames == self.detection_config.blink_threshold_frames:
                self.left_blink_counter = 1  # Blink started
        else:
            if self.left_blink_counter > 0 and self.left_closed_frames >= self.detection_config.blink_threshold_frames:
                # Blink completed
                self.total_blinks += 1
            self.left_blink_counter = 0
            self.left_closed_frames = 0

        # Right eye
        if right_state == EyeState.CLOSED:
            self.right_closed_frames += 1
            if self.right_closed_frames == self.detection_config.blink_threshold_frames:
                self.right_blink_counter = 1
        else:
            if self.right_blink_counter > 0 and self.right_closed_frames >= self.detection_config.blink_threshold_frames:
                self.total_blinks += 1
            self.right_blink_counter = 0
            self.right_closed_frames = 0

        # Check for prolonged closure
        self.left_prolonged_closure = self.left_closed_frames >= self.detection_config.long_closure_frames
        self.right_prolonged_closure = self.right_closed_frames >= self.detection_config.long_closure_frames

        return (
            self.total_blinks,
            self.left_closed_frames,
            self.right_closed_frames
        )

    def is_prolonged_closure(self, eye_side: str) -> bool:
        """Check if eye has been closed for a prolonged period."""
        if eye_side == 'left':
            return self.left_prolonged_closure
        return self.right_prolonged_closure

    def reset(self):
        """Reset all counters and history."""
        self.left_ear_history.clear()
        self.right_ear_history.clear()
        self.left_blink_counter = 0
        self.right_blink_counter = 0
        self.left_closed_frames = 0
        self.right_closed_frames = 0
        self.total_blinks = 0
        self.left_prolonged_closure = False
        self.right_prolonged_closure = False


def calculate_ear_simple(landmarks: np.ndarray, indices: List[int]) -> float:
    """
    Simple standalone EAR calculation function for testing.

    Args:
        landmarks: Landmark array (N, 2) or (N, 3)
        indices: 6 eye landmark indices

    Returns:
        EAR value
    """
    calc = EyeMetricsCalculator()
    return calc.calculate_ear(landmarks, indices)