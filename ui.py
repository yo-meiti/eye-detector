"""
PySide6 GUI for the Eye Detector application.
"""

import sys
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple

from PySide6.QtCore import Qt, QTimer, QThread, Signal, Slot, QSize
from PySide6.QtGui import QImage, QPixmap, QFont, QColor, QPalette, QIcon, QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QSlider, QSpinBox, QDoubleSpinBox,
    QGroupBox, QFormLayout, QCheckBox, QStatusBar, QMenuBar,
    QMessageBox, QFileDialog, QStyle, QToolBar, QFrame, QProgressBar
)

from config import get_config, save_config, AppConfig, CameraConfig, DetectionConfig, UIConfig
from detector import FaceDetector, DetectionResult
from eye_metrics import EyeState
from calibration import EyeCalibrator


class VideoThread(QThread):
    """Thread for video capture and processing."""
    frame_ready = Signal(object)  # DetectionResult
    camera_error = Signal(str)
    cameras_refreshed = Signal(list)  # List of (index, name)

    def __init__(self, detector: FaceDetector):
        super().__init__()
        self.detector = detector
        self.running = False
        self.paused = False

    def run(self):
        self.running = True
        while self.running:
            if not self.paused:
                frame = self.detector.read_frame()
                if frame is not None:
                    result = self.detector.process_frame(frame)
                    self.frame_ready.emit(result)
                else:
                    self.camera_error.emit("Failed to read frame from camera")
                    break
            self.msleep(10)  # Small sleep to prevent 100% CPU

    def stop(self):
        self.running = False
        self.wait()

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def refresh_cameras(self):
        cameras = self.detector.get_available_cameras(exclude_index=self.detector.current_camera_index)
        self.cameras_refreshed.emit(cameras)


class EyeStatusWidget(QWidget):
    """Widget showing eye status with colored indicator."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.title = title
        self.state = EyeState.UNKNOWN
        self.ear_value = 0.0
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(2)

        # Title
        self.title_label = QLabel(self.title)
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setFont(QFont("Arial", 10, QFont.Bold))
        layout.addWidget(self.title_label)

        # Status indicator (colored circle)
        self.indicator = QLabel()
        self.indicator.setFixedSize(40, 40)
        self.indicator.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.indicator, alignment=Qt.AlignCenter)

        # State text
        self.state_label = QLabel("UNKNOWN")
        self.state_label.setAlignment(Qt.AlignCenter)
        self.state_label.setFont(QFont("Arial", 12, QFont.Bold))
        layout.addWidget(self.state_label)

        # EAR value
        self.ear_label = QLabel("EAR: 0.000")
        self.ear_label.setAlignment(Qt.AlignCenter)
        self.ear_label.setFont(QFont("Arial", 9))
        layout.addWidget(self.ear_label)

        self.update_indicator()

    def update_status(self, state: EyeState, ear: float):
        self.state = state
        self.ear_value = ear
        self.state_label.setText(state.value)
        self.ear_label.setText(f"EAR: {ear:.3f}")
        self.update_indicator()

    def update_indicator(self):
        colors = {
            EyeState.OPEN: "#00FF00",
            EyeState.CLOSED: "#FF0000",
            EyeState.UNKNOWN: "#FFFF00"
        }
        color = colors.get(self.state, "#FFFF00")
        self.indicator.setStyleSheet(f"""
            QLabel {{
                background-color: {color};
                border-radius: 20px;
                border: 2px solid #333;
            }}
        """)


class MetricsPanel(QWidget):
    """Panel showing detailed metrics."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        layout = QFormLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # Blink counter
        self.blink_label = QLabel("0")
        self.blink_label.setFont(QFont("Arial", 14, QFont.Bold))
        layout.addRow("Total Blinks:", self.blink_label)

        # Left eye closure duration
        self.left_closed_label = QLabel("0 frames")
        layout.addRow("Left Closed:", self.left_closed_label)

        # Right eye closure duration
        self.right_closed_label = QLabel("0 frames")
        layout.addRow("Right Closed:", self.right_closed_label)

        # FPS
        self.fps_label = QLabel("0.0")
        self.fps_label.setFont(QFont("Arial", 12, QFont.Bold))
        layout.addRow("FPS:", self.fps_label)

        # Thresholds
        self.threshold_label = QLabel("0.20 / 0.30")
        layout.addRow("Thresholds (C/O):", self.threshold_label)

        # Camera info
        self.camera_label = QLabel("Camera 0")
        layout.addRow("Camera:", self.camera_label)

        # Resolution
        self.resolution_label = QLabel("640x480")
        layout.addRow("Resolution:", self.resolution_label)

    def update_metrics(self, result: DetectionResult, detector: FaceDetector):
        self.blink_label.setText(str(result.total_blinks))
        self.left_closed_label.setText(f"{result.left_closed_duration} frames")
        self.right_closed_label.setText(f"{result.right_closed_duration} frames")
        self.fps_label.setText(f"{result.fps:.1f}")
        self.threshold_label.setText(
            f"{detector.detection_config.ear_closed_threshold:.2f} / "
            f"{detector.detection_config.ear_open_threshold:.2f}"
        )


class SettingsPanel(QWidget):
    """Settings panel for camera and detection configuration."""

    def __init__(self, detector: FaceDetector, config: AppConfig, parent=None):
        super().__init__(parent)
        self.detector = detector
        self.config = config
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        # Camera Selection Group
        cam_group = QGroupBox("Camera")
        cam_layout = QFormLayout(cam_group)

        self.camera_combo = QComboBox()
        self.camera_combo.currentIndexChanged.connect(self.on_camera_changed)
        cam_layout.addRow("Device:", self.camera_combo)

        self.refresh_cam_btn = QPushButton("Refresh Cameras")
        self.refresh_cam_btn.clicked.connect(self.refresh_cameras)
        cam_layout.addRow("", self.refresh_cam_btn)

        layout.addWidget(cam_group)

        # Detection Settings Group
        det_group = QGroupBox("Detection Sensitivity")
        det_layout = QFormLayout(det_group)

        self.closed_thresh_spin = QDoubleSpinBox()
        self.closed_thresh_spin.setRange(0.1, 0.5)
        self.closed_thresh_spin.setSingleStep(0.01)
        self.closed_thresh_spin.setDecimals(2)
        self.closed_thresh_spin.setValue(self.config.detection.ear_closed_threshold)
        self.closed_thresh_spin.valueChanged.connect(self.on_closed_threshold_changed)
        det_layout.addRow("Closed Threshold:", self.closed_thresh_spin)

        self.open_thresh_spin = QDoubleSpinBox()
        self.open_thresh_spin.setRange(0.15, 0.5)
        self.open_thresh_spin.setSingleStep(0.01)
        self.open_thresh_spin.setDecimals(2)
        self.open_thresh_spin.setValue(self.config.detection.ear_open_threshold)
        self.open_thresh_spin.valueChanged.connect(self.on_open_threshold_changed)
        det_layout.addRow("Open Threshold:", self.open_thresh_spin)

        self.smoothing_spin = QSpinBox()
        self.smoothing_spin.setRange(1, 20)
        self.smoothing_spin.setValue(self.config.detection.smoothing_window)
        self.smoothing_spin.valueChanged.connect(self.on_smoothing_changed)
        det_layout.addRow("Smoothing Window:", self.smoothing_spin)

        self.blink_thresh_spin = QSpinBox()
        self.blink_thresh_spin.setRange(1, 10)
        self.blink_thresh_spin.setValue(self.config.detection.blink_threshold_frames)
        self.blink_thresh_spin.valueChanged.connect(self.on_blink_threshold_changed)
        det_layout.addRow("Blink Threshold (frames):", self.blink_thresh_spin)

        layout.addWidget(det_group)

        # Display Options Group
        disp_group = QGroupBox("Display Options")
        disp_layout = QFormLayout(disp_group)

        self.show_landmarks_check = QCheckBox()
        self.show_landmarks_check.setChecked(self.config.ui.show_landmarks)
        self.show_landmarks_check.toggled.connect(self.on_show_landmarks_changed)
        disp_layout.addRow("Show Landmarks:", self.show_landmarks_check)

        self.show_ear_check = QCheckBox()
        self.show_ear_check.setChecked(self.config.ui.show_ear_values)
        self.show_ear_check.toggled.connect(self.on_show_ear_changed)
        disp_layout.addRow("Show EAR Values:", self.show_ear_check)

        self.show_fps_check = QCheckBox()
        self.show_fps_check.setChecked(self.config.ui.show_fps)
        self.show_fps_check.toggled.connect(self.on_show_fps_changed)
        disp_layout.addRow("Show FPS:", self.show_fps_check)

        layout.addWidget(disp_group)

        # Calibration Group
        cal_group = QGroupBox("Calibration")
        cal_layout = QVBoxLayout(cal_group)

        self.calibrate_btn = QPushButton("Start Calibration (C)")
        self.calibrate_btn.clicked.connect(self.on_calibrate_clicked)
        cal_layout.addWidget(self.calibrate_btn)

        self.calibration_progress = QProgressBar()
        self.calibration_progress.setVisible(False)
        cal_layout.addWidget(self.calibration_progress)

        self.calibration_status = QLabel("Not calibrated")
        self.calibration_status.setWordWrap(True)
        cal_layout.addWidget(self.calibration_status)

        self.reset_cal_btn = QPushButton("Reset to Defaults")
        self.reset_cal_btn.clicked.connect(self.on_reset_calibration)
        cal_layout.addWidget(self.reset_cal_btn)

        layout.addWidget(cal_group)

        layout.addStretch()

    def refresh_cameras(self):
        self.detector.get_available_cameras()

    def on_cameras_refreshed(self, cameras: List[Tuple[int, str]]):
        current_idx = self.camera_combo.currentData()
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        for idx, name in cameras:
            self.camera_combo.addItem(f"{name} (/{idx})", idx)
        # Restore selection
        for i in range(self.camera_combo.count()):
            if self.camera_combo.itemData(i) == current_idx:
                self.camera_combo.setCurrentIndex(i)
                break
        self.camera_combo.blockSignals(False)

    def on_camera_changed(self, index: int):
        camera_idx = self.camera_combo.itemData(index)
        if camera_idx is not None:
            self.detector.stop_camera()
            if self.detector.start_camera(camera_idx):
                self.config.camera.device_index = camera_idx
                save_config()
            else:
                QMessageBox.warning(self, "Camera Error", f"Failed to open camera {camera_idx}")

    def on_closed_threshold_changed(self, value: float):
        self.config.detection.ear_closed_threshold = value
        save_config()

    def on_open_threshold_changed(self, value: float):
        self.config.detection.ear_open_threshold = value
        save_config()

    def on_smoothing_changed(self, value: int):
        self.config.detection.smoothing_window = value
        self.detector.eye_calculator.left_ear_history = \
            self.detector.eye_calculator.left_ear_history.__class__(
                self.detector.eye_calculator.left_ear_history, maxlen=value)
        self.detector.eye_calculator.right_ear_history = \
            self.detector.eye_calculator.right_ear_history.__class__(
                self.detector.eye_calculator.right_ear_history, maxlen=value)
        save_config()

    def on_blink_threshold_changed(self, value: int):
        self.config.detection.blink_threshold_frames = value
        save_config()

    def on_show_landmarks_changed(self, checked: bool):
        self.config.ui.show_landmarks = checked
        save_config()

    def on_show_ear_changed(self, checked: bool):
        self.config.ui.show_ear_values = checked
        save_config()

    def on_show_fps_changed(self, checked: bool):
        self.config.ui.show_fps = checked
        save_config()

    def on_calibrate_clicked(self):
        if self.detector.calibrator.is_calibrating:
            self.detector.calibrator.stop_calibration()
            self.calibrate_btn.setText("Start Calibration (C)")
            self.calibration_progress.setVisible(False)
        else:
            self.detector.calibrator.start_calibration()
            self.calibrate_btn.setText("Stop Calibration")
            self.calibration_progress.setVisible(True)
            self.calibration_progress.setValue(0)

    def on_reset_calibration(self):
        self.detector.calibrator.reset_calibration()
        self.closed_thresh_spin.setValue(self.config.detection.ear_closed_threshold)
        self.open_thresh_spin.setValue(self.config.detection.ear_open_threshold)
        self.update_calibration_status()

    def update_calibration_status(self):
        if self.detector.calibrator.calibration_data.calibrated:
            data = self.detector.calibrator.calibration_data
            self.calibration_status.setText(
                f"Calibrated: Closed={data.recommended_closed_threshold:.3f}, "
                f"Open={data.recommended_open_threshold:.3f}"
            )
        else:
            self.calibration_status.setText("Not calibrated")

    def update_calibration_progress(self):
        if self.detector.calibrator.is_calibrating:
            phase_name, elapsed, samples, total = self.detector.calibrator.get_calibration_status()
            if total > 0:
                progress = int(min(100, (samples / total) * 100))
                self.calibration_progress.setValue(progress)
                self.calibration_status.setText(f"{phase_name}: {elapsed:.1f}s ({samples}/{total} samples)")
            else:
                self.calibration_progress.setValue(0)


class VideoWidget(QLabel):
    """Widget for displaying video frames."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(640, 480)
        self.setStyleSheet("background-color: #1a1a1a; border: 1px solid #333;")
        self.setText("Waiting for camera...")
        self.setFont(QFont("Arial", 14))

    def update_frame(self, frame: np.ndarray):
        """Update the displayed frame."""
        if frame is None:
            return

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w

        # Create QImage
        qimg = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)

        # Scale to fit widget while maintaining aspect ratio
        pixmap = QPixmap.fromImage(qimg)
        scaled = pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(scaled)


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()

        self.config = get_config()
        self.detector = FaceDetector(self.config)
        self.video_thread: Optional[VideoThread] = None

        self.init_ui()
        self.setup_shortcuts()
        self.start_camera()

    def init_ui(self):
        self.setWindowTitle(self.config.ui.window_title)
        self.resize(self.config.ui.window_width, self.config.ui.window_height)

        # Central widget
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(5, 5, 5, 5)
        main_layout.setSpacing(5)

        # Left side: Video feed
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)

        self.video_widget = VideoWidget()
        left_layout.addWidget(self.video_widget)

        # Camera status
        self.camera_status = QLabel("Camera: Initializing...")
        self.camera_status.setAlignment(Qt.AlignCenter)
        self.camera_status.setMaximumHeight(30)
        left_layout.addWidget(self.camera_status)

        main_layout.addWidget(left_widget, stretch=3)

        # Right side: Control panels
        right_widget = QWidget()
        right_widget.setMaximumWidth(350)
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(5)

        # Eye status widgets
        status_layout = QHBoxLayout()
        self.left_eye_widget = EyeStatusWidget("Left Eye")
        self.right_eye_widget = EyeStatusWidget("Right Eye")
        self.overall_widget = EyeStatusWidget("Overall")
        status_layout.addWidget(self.left_eye_widget)
        status_layout.addWidget(self.right_eye_widget)
        status_layout.addWidget(self.overall_widget)
        right_layout.addLayout(status_layout)

        # Metrics panel
        self.metrics_panel = MetricsPanel()
        right_layout.addWidget(self.metrics_panel)

        # Settings panel
        self.settings_panel = SettingsPanel(self.detector, self.config)
        right_layout.addWidget(self.settings_panel)

        main_layout.addWidget(right_widget)

        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

        # Menu bar
        self.create_menu_bar()

        # Toolbar
        self.create_toolbar()

        # Connect signals
        # Camera refresh will be connected in start_camera() after video_thread is created

    def create_menu_bar(self):
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu("&File")

        save_frame_action = QAction("Save Frame (S)", self)
        save_frame_action.setShortcut(QKeySequence("S"))
        save_frame_action.triggered.connect(self.save_current_frame)
        file_menu.addAction(save_frame_action)

        file_menu.addSeparator()

        exit_action = QAction("E&xit", self)
        exit_action.setShortcut(QKeySequence("Esc"))
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # View menu
        view_menu = menubar.addMenu("&View")

        self.fullscreen_action = QAction("Fullscreen", self, checkable=True)
        self.fullscreen_action.setShortcut(QKeySequence("F11"))
        self.fullscreen_action.toggled.connect(self.toggle_fullscreen)
        view_menu.addAction(self.fullscreen_action)

        # Help menu
        help_menu = menubar.addMenu("&Help")

        about_action = QAction("About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

        shortcuts_action = QAction("Keyboard Shortcuts", self)
        shortcuts_action.triggered.connect(self.show_shortcuts)
        help_menu.addAction(shortcuts_action)

    def create_toolbar(self):
        toolbar = QToolBar("Main Toolbar")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        # Camera selector in toolbar
        toolbar.addWidget(QLabel("Camera:"))
        self.toolbar_camera_combo = QComboBox()
        self.toolbar_camera_combo.setMaximumWidth(200)
        toolbar.addWidget(self.toolbar_camera_combo)

        toolbar.addSeparator()

        # Calibration button
        self.toolbar_calibrate = QAction("Calibrate (C)", self)
        self.toolbar_calibrate.triggered.connect(self.settings_panel.on_calibrate_clicked)
        toolbar.addAction(self.toolbar_calibrate)

        toolbar.addSeparator()

        # Save frame button
        save_action = QAction("Save Frame (S)", self)
        save_action.triggered.connect(self.save_current_frame)
        toolbar.addAction(save_action)

    def setup_shortcuts(self):
        # ESC to quit
        quit_shortcut = QAction(self)
        quit_shortcut.setShortcut(QKeySequence("Esc"))
        quit_shortcut.triggered.connect(self.close)
        self.addAction(quit_shortcut)

        # C for calibration
        calib_shortcut = QAction(self)
        calib_shortcut.setShortcut(QKeySequence("C"))
        calib_shortcut.triggered.connect(self.settings_panel.on_calibrate_clicked)
        self.addAction(calib_shortcut)

        # S for save frame
        save_shortcut = QAction(self)
        save_shortcut.setShortcut(QKeySequence("S"))
        save_shortcut.triggered.connect(self.save_current_frame)
        self.addAction(save_shortcut)

    def start_camera(self):
        if self.detector.start_camera():
            self.video_thread = VideoThread(self.detector)
            self.video_thread.frame_ready.connect(self.on_frame_ready)
            self.video_thread.camera_error.connect(self.on_camera_error)
            self.video_thread.cameras_refreshed.connect(self.settings_panel.on_cameras_refreshed)
            self.video_thread.start()

            # Refresh cameras after thread is started
            self.video_thread.refresh_cameras()

            self.camera_status.setText(f"Camera: {self.detector.current_camera_index} - Running")
            self.status_bar.showMessage("Camera started")
        else:
            self.camera_status.setText("Camera: Failed to start")
            self.status_bar.showMessage("Failed to start camera")
            QMessageBox.critical(self, "Camera Error", "Could not access webcam. Please check permissions.")

    def on_frame_ready(self, result: DetectionResult):
        """Handle new detection result."""
        # Draw annotations on frame
        if result.frame is not None:
            annotated = result.frame.copy()

            # Draw landmarks if enabled
            if self.config.ui.show_landmarks:
                annotated = self.detector.draw_landmarks(annotated, result)

            # Draw status overlay
            annotated = self.detector.draw_status_overlay(annotated, result)

            # Update video widget
            self.video_widget.update_frame(annotated)

        # Update eye status widgets
        if result.left_eye:
            self.left_eye_widget.update_status(result.left_eye.state, result.left_eye.smoothed_ear)
        if result.right_eye:
            self.right_eye_widget.update_status(result.right_eye.state, result.right_eye.smoothed_ear)

        # Update overall status
        self.overall_widget.update_status(result.overall_state,
                                         (result.left_eye.smoothed_ear + result.right_eye.smoothed_ear) / 2
                                         if result.left_eye and result.right_eye else 0.0)

        # Update metrics panel
        self.metrics_panel.update_metrics(result, self.detector)

        # Update calibration progress if active
        self.settings_panel.update_calibration_progress()

        # Update camera info
        if self.detector.cap:
            w = int(self.detector.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self.detector.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.metrics_panel.resolution_label.setText(f"{w}x{h}")
            self.metrics_panel.camera_label.setText(f"Camera {self.detector.current_camera_index}")

    def on_camera_error(self, error_msg: str):
        self.status_bar.showMessage(f"Camera Error: {error_msg}")
        self.camera_status.setText("Camera: Error")
        QMessageBox.critical(self, "Camera Error", error_msg)

    def save_current_frame(self):
        """Save current frame to file."""
        if self.video_thread and self.detector.cap:
            # Get current frame from detector
            frame = self.detector.read_frame()
            if frame is not None:
                # Process to get annotated frame
                result = self.detector.process_frame(frame)
                annotated = result.frame.copy()
                if self.config.ui.show_landmarks:
                    annotated = self.detector.draw_landmarks(annotated, result)
                annotated = self.detector.draw_status_overlay(annotated, result)

                # Save
                filename, _ = QFileDialog.getSaveFileName(
                    self, "Save Frame", "",
                    "PNG Images (*.png);;JPEG Images (*.jpg);;All Files (*)"
                )
                if filename:
                    cv2.imwrite(filename, annotated)
                    self.status_bar.showMessage(f"Frame saved to {filename}", 3000)

    def toggle_fullscreen(self, checked: bool):
        if checked:
            self.showFullScreen()
        else:
            self.showNormal()

    def show_about(self):
        QMessageBox.about(self, "About Eye Detector",
                         "Eye Detector v1.0\n\n"
                         "Real-time eye state detection using MediaPipe Face Mesh.\n\n"
                         "Features:\n"
                         "- Left/Right eye detection\n"
                         "- Eye Aspect Ratio (EAR) calculation\n"
                         "- Blink counting\n"
                         "- Adaptive calibration\n"
                         "- Real-time GUI\n\n"
                         "Built with Python, OpenCV, MediaPipe, PySide6")

    def show_shortcuts(self):
        QMessageBox.information(self, "Keyboard Shortcuts",
                               "Keyboard Shortcuts:\n\n"
                               "ESC - Exit application\n"
                               "C - Start/Stop calibration\n"
                               "S - Save current frame\n"
                               "F11 - Toggle fullscreen")

    def closeEvent(self, event):
        """Handle window close event."""
        if self.video_thread:
            self.video_thread.stop()
        self.detector.release()
        event.accept()

    def keyPressEvent(self, event):
        """Handle key press events."""
        if event.key() == Qt.Key_Escape:
            self.close()
        elif event.key() == Qt.Key_C:
            self.settings_panel.on_calibrate_clicked()
        elif event.key() == Qt.Key_S:
            self.save_current_frame()
        else:
            super().keyPressEvent(event)


def main():
    """Main entry point for the GUI application."""
    app = QApplication(sys.argv)
    app.setApplicationName("Eye Detector")
    app.setApplicationVersion("1.0")

    # Set dark theme palette
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(30, 30, 30))
    palette.setColor(QPalette.WindowText, QColor(255, 255, 255))
    palette.setColor(QPalette.Base, QColor(20, 20, 20))
    palette.setColor(QPalette.AlternateBase, QColor(40, 40, 40))
    palette.setColor(QPalette.ToolTipBase, QColor(255, 255, 255))
    palette.setColor(QPalette.ToolTipText, QColor(255, 255, 255))
    palette.setColor(QPalette.Text, QColor(255, 255, 255))
    palette.setColor(QPalette.Button, QColor(50, 50, 50))
    palette.setColor(QPalette.ButtonText, QColor(255, 255, 255))
    palette.setColor(QPalette.BrightText, QColor(255, 0, 0))
    palette.setColor(QPalette.Highlight, QColor(42, 130, 218))
    palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
    app.setPalette(palette)

    window = MainWindow()
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())