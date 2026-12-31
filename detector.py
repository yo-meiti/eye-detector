"""
Face and eye detection module using MediaPipe Face Landmarker (new API).
"""

import cv2
import numpy as np
import time
from typing import Optional, List, Tuple
from dataclasses import dataclass
from pathlib import Path

# MediaPipe new API
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode
from mediapipe.tasks.python import BaseOptions
from mediapipe import Image, ImageFormat

from config import get_config
from eye_metrics import EyeMetricsCalculator, EyeMetrics, EyeState
from calibration import EyeCalibrator


@dataclass
class DetectionResult:
    """Result of a single frame detection."""
    frame: Optional[np.ndarray] = None
    landmarks: Optional[np.ndarray] = None
    left_eye: Optional[EyeMetrics] = None
    right_eye: Optional[EyeMetrics] = None
    overall_state: EyeState = EyeState.UNKNOWN
    total_blinks: int = 0
    left_closed_duration: int = 0
    right_closed_duration: int = 0
    fps: float = 0.0
    face_detected: bool = False


class FaceDetector:
    """
    MediaPipe Face Landmarker based face and eye detector.
    Uses the new MediaPipe Tasks API (v1.5.0+).
    """

    def __init__(self, config=None):
        self.config = config or get_config()
        self.detection_config = self.config.detection
        self.camera_config = self.config.camera

        # Initialize MediaPipe Face Landmarker
        model_path = self._get_model_path()
        self.face_landmarker = self._create_landmarker(model_path)

        # Eye metrics calculator
        self.eye_calculator = EyeMetricsCalculator(self.config)

        # Calibrator
        self.calibrator = EyeCalibrator(self.config)

        # Camera
        self.cap: Optional[cv2.VideoCapture] = None
        self.current_camera_index = self.camera_config.device_index

        # FPS calculation
        self.prev_frame_time = 0.0
        self.fps = 0.0

        # Previous eye states for hysteresis
        self.prev_left_state = EyeState.UNKNOWN
        self.prev_right_state = EyeState.UNKNOWN

    def _get_model_path(self) -> str:
        """Get the path to the MediaPipe face landmarker model."""
        # Try to find the model in common locations
        possible_paths = [
            # MediaPipe installed model
            "/usr/share/mediapipe/models/face_landmarker.task",
            # Local models directory
            Path(__file__).parent / "assets" / "face_landmarker.task",
            # Current directory
            Path.cwd() / "face_landmarker.task",
            # Home directory
            Path.home() / ".cache" / "mediapipe" / "face_landmarker.task",
        ]

        for path in possible_paths:
            if Path(path).exists():
                return str(path)

        # If not found, we'll use the default (MediaPipe will download it)
        return "face_landmarker.task"

    def _create_landmarker(self, model_path: str) -> FaceLandmarker:
        """Create the FaceLandmarker instance."""
        # Use IMAGE mode which works better for live webcam on some systems
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.IMAGE,
            num_faces=self.detection_config.max_num_faces,
            min_face_detection_confidence=self.detection_config.min_detection_confidence,
            min_face_presence_confidence=self.detection_config.min_tracking_confidence,
            min_tracking_confidence=self.detection_config.min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        return FaceLandmarker.create_from_options(options)

    def start_camera(self, camera_index: Optional[int] = None) -> bool:
        """
        Start the webcam capture.

        Args:
            camera_index: Camera device index (optional)

        Returns:
            True if camera started successfully
        """
        if camera_index is not None:
            self.current_camera_index = camera_index

        # Release existing camera if any
        self.stop_camera()

        # Open camera
        self.cap = cv2.VideoCapture(self.current_camera_index, cv2.CAP_V4L2)

        if not self.cap.isOpened():
            # Try without V4L2
            self.cap = cv2.VideoCapture(self.current_camera_index)
            if not self.cap.isOpened():
                return False

        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera_config.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera_config.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.camera_config.fps)

        # Verify settings
        actual_width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)

        print(f"Camera started: {actual_width}x{actual_height} @ {actual_fps}fps")
        return True

    def stop_camera(self):
        """Stop the webcam capture."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def get_available_cameras(self, exclude_index: Optional[int] = None) -> List[Tuple[int, str]]:
        """
        Get list of available cameras.

        Args:
            exclude_index: Camera index to skip (e.g., currently in use)

        Returns:
            List of (index, name) tuples
        """
        cameras = []
        for i in range(10):  # Check first 10 indices
            if exclude_index is not None and i == exclude_index:
                # Skip the camera currently in use
                continue
            cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
            if cap.isOpened():
                # Try to get camera name
                name = f"Camera {i}"
                try:
                    # On Linux, we can try to get the device name from v4l2
                    import subprocess
                    result = subprocess.run(
                        ['v4l2-ctl', '--device', f'/dev/video{i}', '--info'],
                        capture_output=True, text=True, timeout=1
                    )
                    if result.returncode == 0 and 'Card type' in result.stdout:
                        for line in result.stdout.split('\n'):
                            if 'Card type' in line:
                                name = line.split(':')[-1].strip()
                                break
                except Exception:
                    pass
                cameras.append((i, name))
                cap.release()
        return cameras

    def process_frame(self, frame: np.ndarray) -> DetectionResult:
        """
        Process a single frame for face and eye detection.

        Args:
            frame: Input BGR frame from webcam

        Returns:
            DetectionResult with all detection data
        """
        result = DetectionResult()
        result.frame = frame.copy()

        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create MediaPipe Image
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb_frame)

        # Process with MediaPipe Face Landmarker (IMAGE mode)
        detection_result = self.face_landmarker.detect(mp_image)

        # Calculate FPS
        current_time = time.time()
        if self.prev_frame_time > 0:
            self.fps = 1.0 / (current_time - self.prev_frame_time)
        self.prev_frame_time = current_time
        result.fps = self.fps

        if detection_result.face_landmarks:
            result.face_detected = True

            # Get first face landmarks
            face_landmarks = detection_result.face_landmarks[0]

            # Convert to numpy array (normalized coordinates -> pixel coordinates)
            h, w = frame.shape[:2]
            landmarks = np.array([
                [lm.x * w, lm.y * h, lm.z * w] for lm in face_landmarks
            ])
            result.landmarks = landmarks

            # Check if calibrating
            calibration_result = self.calibrator.process_frame(landmarks)

            # Process left eye
            left_metrics = self.eye_calculator.process_eye(
                landmarks,
                self.eye_calculator.LEFT_EYE_INDICES,
                'left',
                self.prev_left_state
            )
            result.left_eye = left_metrics
            self.prev_left_state = left_metrics.state

            # Process right eye
            right_metrics = self.eye_calculator.process_eye(
                landmarks,
                self.eye_calculator.RIGHT_EYE_INDICES,
                'right',
                self.prev_right_state
            )
            result.right_eye = right_metrics
            self.prev_right_state = right_metrics.state

            # Update blink detection
            total_blinks, left_closed, right_closed = self.eye_calculator.update_blink_detection(
                left_metrics.state,
                right_metrics.state
            )
            result.total_blinks = total_blinks
            result.left_closed_duration = left_closed
            result.right_closed_duration = right_closed

            # Determine overall state
            if left_metrics.state == EyeState.CLOSED and right_metrics.state == EyeState.CLOSED:
                result.overall_state = EyeState.CLOSED
            elif left_metrics.state == EyeState.OPEN and right_metrics.state == EyeState.OPEN:
                result.overall_state = EyeState.OPEN
            else:
                result.overall_state = EyeState.UNKNOWN

        else:
            result.face_detected = False
            # Reset eye states when no face detected
            self.prev_left_state = EyeState.UNKNOWN
            self.prev_right_state = EyeState.UNKNOWN

        return result

    def draw_landmarks(self, frame: np.ndarray, result: DetectionResult,
                       draw_face_mesh: bool = True, draw_eyes: bool = True) -> np.ndarray:
        """
        Draw facial landmarks and eye regions on frame.

        Args:
            frame: Input frame
            result: Detection result
            draw_face_mesh: Whether to draw full face mesh
            draw_eyes: Whether to draw eye landmarks

        Returns:
            Annotated frame
        """
        annotated = frame.copy()

        if result.landmarks is not None and result.face_detected:
            h, w = frame.shape[:2]

            if draw_face_mesh:
                # Draw face mesh connections (simplified - just key points)
                # MediaPipe FACEMESH_TESSELATION connections
                connections = [
                    # Face oval
                    (10, 338), (338, 297), (297, 332), (332, 284), (284, 251),
                    (251, 389), (389, 356), (356, 454), (454, 323), (323, 361),
                    (361, 288), (288, 397), (397, 365), (365, 379), (379, 378),
                    (378, 400), (400, 377), (377, 152), (152, 148), (148, 176),
                    (176, 149), (149, 150), (150, 136), (136, 172), (172, 58),
                    (58, 132), (132, 93), (93, 234), (234, 127), (127, 162),
                    (162, 21), (21, 54), (54, 103), (103, 67), (67, 109), (109, 10)
                ]
                for start_idx, end_idx in connections:
                    if start_idx < len(result.landmarks) and end_idx < len(result.landmarks):
                        pt1 = tuple(map(int, result.landmarks[start_idx][:2]))
                        pt2 = tuple(map(int, result.landmarks[end_idx][:2]))
                        cv2.line(annotated, pt1, pt2, (80, 80, 80), 1)

            if draw_eyes:
                # Draw left eye landmarks
                if result.left_eye and result.left_eye.landmarks is not None:
                    for pt in result.left_eye.landmarks:
                        cv2.circle(annotated,
                                  (int(pt[0]), int(pt[1])),
                                  2, (0, 255, 0), -1)

                    # Draw eye bounding box
                    pts = result.left_eye.landmarks[:, :2].astype(np.int32)
                    cv2.polylines(annotated, [pts], True, (0, 255, 0), 2)

                    # Draw EAR value near left eye
                    if self.config.ui.show_ear_values:
                        cv2.putText(annotated,
                                   f"L: {result.left_eye.smoothed_ear:.3f}",
                                   (int(pts[0][0]), int(pts[0][1]) - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                # Draw right eye landmarks
                if result.right_eye and result.right_eye.landmarks is not None:
                    for pt in result.right_eye.landmarks:
                        cv2.circle(annotated,
                                  (int(pt[0]), int(pt[1])),
                                  2, (255, 0, 0), -1)

                    # Draw eye bounding box
                    pts = result.right_eye.landmarks[:, :2].astype(np.int32)
                    cv2.polylines(annotated, [pts], True, (255, 0, 0), 2)

                    # Draw EAR value near right eye
                    if self.config.ui.show_ear_values:
                        cv2.putText(annotated,
                                   f"R: {result.right_eye.smoothed_ear:.3f}",
                                   (int(pts[0][0]), int(pts[0][1]) - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        # Draw calibration instruction if calibrating
        if self.calibrator.is_calibrating:
            instruction = self.calibrator.get_instruction()
            cv2.putText(annotated, instruction, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # Show progress
            phase_name, elapsed, samples, total = self.calibrator.get_calibration_status()
            if total > 0:
                progress = min(1.0, samples / total)
                bar_width = 300
                cv2.rectangle(annotated, (10, 50), (10 + bar_width, 70), (100, 100, 100), -1)
                cv2.rectangle(annotated, (10, 50), (10 + int(bar_width * progress), 70), (0, 255, 255), -1)

        return annotated

    def draw_status_overlay(self, frame: np.ndarray, result: DetectionResult) -> np.ndarray:
        """
        Draw status information overlay on frame.

        Args:
            frame: Input frame
            result: Detection result

        Returns:
            Annotated frame
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        # Colors
        GREEN = (0, 255, 0)
        RED = (0, 0, 255)
        YELLOW = (0, 255, 255)
        WHITE = (255, 255, 255)
        BLACK = (0, 0, 0)

        # Draw semi-transparent background for status panel
        panel_width = 300
        panel_height = 200
        overlay = annotated.copy()
        cv2.rectangle(overlay, (w - panel_width - 10, 10), (w - 10, panel_height + 10), BLACK, -1)
        cv2.addWeighted(overlay, 0.7, annotated, 0.3, 0, annotated)

        y_offset = 30
        line_height = 25

        # Overall state
        state_color = GREEN if result.overall_state == EyeState.OPEN else \
                     RED if result.overall_state == EyeState.CLOSED else YELLOW
        cv2.putText(annotated, f"Overall: {result.overall_state.value}",
                   (w - panel_width, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, state_color, 2)
        y_offset += line_height

        # Left eye
        if result.left_eye:
            left_color = GREEN if result.left_eye.state == EyeState.OPEN else \
                        RED if result.left_eye.state == EyeState.CLOSED else YELLOW
            cv2.putText(annotated, f"Left:  {result.left_eye.state.value} (EAR: {result.left_eye.smoothed_ear:.3f})",
                       (w - panel_width, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, left_color, 1)
        y_offset += line_height

        # Right eye
        if result.right_eye:
            right_color = GREEN if result.right_eye.state == EyeState.OPEN else \
                         RED if result.right_eye.state == EyeState.CLOSED else YELLOW
            cv2.putText(annotated, f"Right: {result.right_eye.state.value} (EAR: {result.right_eye.smoothed_ear:.3f})",
                       (w - panel_width, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, right_color, 1)
        y_offset += line_height

        # Blink count
        cv2.putText(annotated, f"Blinks: {result.total_blinks}",
                   (w - panel_width, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
        y_offset += line_height

        # Closure duration
        cv2.putText(annotated, f"L Closed: {result.left_closed_duration} frames",
                   (w - panel_width, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
        y_offset += line_height

        cv2.putText(annotated, f"R Closed: {result.right_closed_duration} frames",
                   (w - panel_width, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
        y_offset += line_height

        # FPS
        if self.config.ui.show_fps:
            cv2.putText(annotated, f"FPS: {result.fps:.1f}",
                       (w - panel_width, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)

        # Thresholds
        y_offset += line_height
        cv2.putText(annotated, f"Thresh: {self.detection_config.ear_closed_threshold:.2f}/{self.detection_config.ear_open_threshold:.2f}",
                   (w - panel_width, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, YELLOW, 1)

        return annotated

    def read_frame(self) -> Optional[np.ndarray]:
        """
        Read a frame from the camera.

        Returns:
            Frame as numpy array or None if failed
        """
        if self.cap is None or not self.cap.isOpened():
            return None

        ret, frame = self.cap.read()
        if not ret:
            return None

        return frame

    def release(self):
        """Release all resources."""
        self.stop_camera()
        if self.face_landmarker:
            self.face_landmarker.close()

    def reset(self):
        """Reset detector state."""
        self.eye_calculator.reset()
        self.prev_left_state = EyeState.UNKNOWN
        self.prev_right_state = EyeState.UNKNOWN