#!/usr/bin/env python3
"""
Eye Detector - Main Entry Point

Real-time eye state detection using webcam, MediaPipe Face Mesh, and PySide6 GUI.
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from config import get_config, save_config, AppConfig
from detector import FaceDetector
from ui import main as run_gui


def run_cli_mode(args):
    """Run in command-line mode (headless)."""
    import cv2
    import time

    config = get_config()

    # Override config from args
    if args.camera is not None:
        config.camera.device_index = args.camera
    if args.width:
        config.camera.width = args.width
    if args.height:
        config.camera.height = args.height
    if args.fps:
        config.camera.fps = args.fps

    detector = FaceDetector(config)

    print(f"Starting Eye Detector (CLI mode)")
    print(f"Camera: {config.camera.device_index}")
    print(f"Resolution: {config.camera.width}x{config.camera.height}")
    print(f"Press 'q' to quit, 'c' to calibrate, 's' to save frame")
    print("-" * 50)

    if not detector.start_camera():
        print("ERROR: Failed to start camera")
        return 1

    # Load calibration if exists
    detector.calibrator.load_calibration()

    frame_count = 0
    start_time = time.time()

    try:
        while True:
            frame = detector.read_frame()
            if frame is None:
                print("Failed to read frame")
                break

            result = detector.process_frame(frame)

            # Print status every 30 frames
            frame_count += 1
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                fps = frame_count / elapsed if elapsed > 0 else 0

                left_state = result.left_eye.state.value if result.left_eye else "N/A"
                right_state = result.right_eye.state.value if result.right_eye else "N/A"
                overall = result.overall_state.value

                left_ear = f"{result.left_eye.smoothed_ear:.3f}" if result.left_eye else "N/A"
                right_ear = f"{result.right_eye.smoothed_ear:.3f}" if result.right_eye else "N/A"

                print(f"FPS: {fps:.1f} | Overall: {overall} | L: {left_state} ({left_ear}) | R: {right_state} ({right_ear}) | Blinks: {result.total_blinks}")

            # Show frame if requested
            if args.show:
                annotated = frame.copy()
                if config.ui.show_landmarks:
                    annotated = detector.draw_landmarks(annotated, result)
                annotated = detector.draw_status_overlay(annotated, result)

                cv2.imshow('Eye Detector', annotated)
                key = cv2.waitKey(1) & 0xFF

                if key == ord('q') or key == 27:  # ESC or q
                    break
                elif key == ord('c'):
                    if detector.calibrator.is_calibrating:
                        detector.calibrator.stop_calibration()
                        print("Calibration stopped")
                    else:
                        detector.calibrator.start_calibration()
                        print("Calibration started - keep eyes OPEN")
                elif key == ord('s'):
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    filename = f"eye_detector_{timestamp}.png"
                    cv2.imwrite(filename, annotated)
                    print(f"Frame saved to {filename}")

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        detector.release()
        if args.show:
            cv2.destroyAllWindows()

    print("Eye Detector stopped")
    return 0


def run_calibration_only(args):
    """Run calibration only and exit."""
    config = get_config()

    if args.camera is not None:
        config.camera.device_index = args.camera

    detector = FaceDetector(config)

    print("Starting Eye Detector Calibration")
    print("=" * 50)

    if not detector.start_camera():
        print("ERROR: Failed to start camera")
        return 1

    # Start calibration
    detector.calibrator.start_calibration()
    print("Phase 1: Keep eyes OPEN for 5 seconds...")

    import time
    phase = 1
    last_phase = 0

    try:
        while detector.calibrator.is_calibrating:
            frame = detector.read_frame()
            if frame is None:
                continue

            result = detector.process_frame(frame)

            # Print phase changes
            current_phase = detector.calibrator.calibration_phase
            if current_phase != last_phase:
                if current_phase == 2:
                    print("\nPhase 2: Keep eyes CLOSED for 5 seconds...")
                elif current_phase == 3:
                    print("\nCalibration complete!")
                last_phase = current_phase

            # Show progress
            phase_name, elapsed, samples, total = detector.calibrator.get_calibration_status()
            if total > 0:
                progress = min(100, int((samples / total) * 100))
                print(f"\r{phase_name}: {elapsed:.1f}s [{progress}%]", end="", flush=True)

            if args.show and result.frame is not None:
                annotated = result.frame.copy()
                if config.ui.show_landmarks:
                    annotated = detector.draw_landmarks(annotated, result)
                cv2.imshow('Calibration', annotated)
                if cv2.waitKey(1) & 0xFF == 27:  # ESC
                    break

        # Print results
        data = detector.calibrator.calibration_data
        if data.calibrated:
            print("\n\nCalibration Results:")
            print(f"  Left Eye  - Open: {data.left_ear_open_mean:.3f}±{data.left_ear_open_std:.3f}, "
                  f"Closed: {data.left_ear_closed_mean:.3f}±{data.left_ear_closed_std:.3f}")
            print(f"  Right Eye - Open: {data.right_ear_open_mean:.3f}±{data.right_ear_open_std:.3f}, "
                  f"Closed: {data.right_ear_closed_mean:.3f}±{data.right_ear_closed_std:.3f}")
            print(f"  Recommended Closed Threshold: {data.recommended_closed_threshold:.3f}")
            print(f"  Recommended Open Threshold: {data.recommended_open_threshold:.3f}")
            print(f"\nCalibration saved to {config.calibration_file}")
        else:
            print("\nCalibration failed or was cancelled")

    except KeyboardInterrupt:
        print("\nCalibration interrupted")
    finally:
        detector.release()
        if args.show:
            cv2.destroyAllWindows()

    return 0


def list_cameras(args):
    """List available cameras and exit."""
    config = get_config()
    detector = FaceDetector(config)

    print("Scanning for cameras...")
    cameras = detector.get_available_cameras()

    if cameras:
        print("\nAvailable cameras:")
        for idx, name in cameras:
            print(f"  {idx}: {name}")
    else:
        print("No cameras found")

    detector.release()
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Eye Detector - Real-time eye state detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                    # Run GUI application
  %(prog)s --cli              # Run in command-line mode
  %(prog)s --cli --camera 1   # Use camera index 1
  %(prog)s --calibrate        # Run calibration only
  %(prog)s --list-cameras     # List available cameras

Keyboard Shortcuts (GUI mode):
  ESC          - Exit application
  C            - Start/Stop calibration
  S            - Save current frame
  F11          - Toggle fullscreen
        """
    )

    parser.add_argument('--cli', action='store_true',
                       help='Run in command-line mode (no GUI)')
    parser.add_argument('--calibrate', action='store_true',
                       help='Run calibration only and exit')
    parser.add_argument('--list-cameras', action='store_true',
                       help='List available cameras and exit')
    parser.add_argument('--camera', type=int, default=None,
                       help='Camera device index (default: 0)')
    parser.add_argument('--width', type=int, default=None,
                       help='Camera width (default: 640)')
    parser.add_argument('--height', type=int, default=None,
                       help='Camera height (default: 480)')
    parser.add_argument('--fps', type=int, default=None,
                       help='Camera FPS (default: 30)')
    parser.add_argument('--show', action='store_true',
                       help='Show video window in CLI mode')
    parser.add_argument('--version', action='version', version='Eye Detector 1.0')

    args = parser.parse_args()

    # Handle special modes
    if args.list_cameras:
        return list_cameras(args)

    if args.calibrate:
        return run_calibration_only(args)

    if args.cli:
        return run_cli_mode(args)

    # Default: Run GUI
    return run_gui()


if __name__ == "__main__":
    sys.exit(main())