"""
Eye Control System - Main Entry Point
=====================================
Controls your mouse cursor using eye movements and blinks.

Usage:
    python main.py

Controls:
    - Look around      → Move cursor
    - Single blink     → Left click
    - Double blink     → Double click
    - Look left edge   → Scroll left
    - Look right edge  → Scroll right
    - Look top edge    → Scroll up
    - Look bottom edge → Scroll down
    - Press Q          → Quit
    - Press C          → Recalibrate
    - Press P          → Pause/Resume
"""

import cv2
import sys
import time
import argparse

from modules.face_mesh import FaceMeshDetector
from modules.blink_detector import BlinkDetector
from modules.gaze_estimator import GazeEstimator
from modules.cursor_controller import CursorController
from modules.calibrator import Calibrator
from modules.smoother import GazeSmoother
from modules.overlay import OverlayRenderer


def parse_args():
    parser = argparse.ArgumentParser(description="Eye Control System")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--skip-calibration", action="store_true", help="Skip calibration (use defaults)")
    parser.add_argument("--debug", action="store_true", help="Show debug overlay")
    parser.add_argument("--sensitivity", type=float, default=1.0, help="Cursor sensitivity (default: 1.0)")
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "="*50)
    print("  EYE CONTROL SYSTEM")
    print("="*50)
    print("  Starting camera...")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera {args.camera}")
        sys.exit(1)

    # Set camera properties for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)

    print("  Initializing modules...")

    face_detector  = FaceMeshDetector()
    blink_detector = BlinkDetector(
        ear_threshold=0.20,
        consec_frames=2,
        double_blink_window=0.35
    )
    gaze_estimator  = GazeEstimator()
    cursor_ctrl     = CursorController(sensitivity=args.sensitivity)
    smoother        = GazeSmoother(window=6, method="exponential", alpha=0.35)
    overlay         = OverlayRenderer(debug=args.debug)

    # --- Calibration ---
    calibrator = Calibrator(cap, face_detector, gaze_estimator)
    if args.skip_calibration:
        print("  Skipping calibration — using default mapping.")
        calibrator.use_defaults()
    else:
        print("\n  Starting calibration...")
        print("  Follow the dots on screen. Look at each dot until it turns green.\n")
        success = calibrator.run()
        if not success:
            print("[ERROR] Calibration failed. Run with --skip-calibration to use defaults.")
            cap.release()
            sys.exit(1)

    gaze_estimator.set_calibration(calibrator.get_transform())

    print("\n  System ready! Controls:")
    print("  Q = Quit | C = Recalibrate | P = Pause/Resume | D = Toggle debug\n")

    paused   = False
    fps_time = time.time()
    fps      = 0
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Failed to read frame")
            continue

        frame = cv2.flip(frame, 1)  # Mirror horizontally
        frame_count += 1

        # FPS calculation
        if frame_count % 30 == 0:
            fps = 30 / (time.time() - fps_time)
            fps_time = time.time()

        # Key handling
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
            print(f"  {'Paused' if paused else 'Resumed'}")
        elif key == ord('c'):
            print("\n  Recalibrating...")
            calibrator.run()
            gaze_estimator.set_calibration(calibrator.get_transform())
        elif key == ord('d'):
            overlay.toggle_debug()

        if paused:
            overlay.draw_paused(frame)
            cv2.imshow("Eye Control System", frame)
            continue

        # --- Detection pipeline ---
        landmarks = face_detector.detect(frame)

        if landmarks is None:
            overlay.draw_no_face(frame)
            cv2.imshow("Eye Control System", frame)
            continue

        # Blink detection
        blink_state = blink_detector.update(landmarks, frame.shape)

        # Gaze estimation → screen coords
        raw_gaze = gaze_estimator.estimate(landmarks, frame.shape)

        if raw_gaze is not None:
            # Smooth the gaze
            smooth_gaze = smoother.update(raw_gaze)

            # Move cursor
            cursor_ctrl.move(smooth_gaze)

            # Scroll if gaze near screen edges
            cursor_ctrl.handle_edge_scroll(smooth_gaze)

        # Handle clicks from blinks
        if blink_state["double_blink"]:
            cursor_ctrl.double_click()
            overlay.trigger_feedback("double click", color=(0, 200, 100))
        elif blink_state["single_blink"]:
            cursor_ctrl.click()
            overlay.trigger_feedback("click", color=(0, 150, 255))

        # Draw overlay on frame
        overlay.render(frame, landmarks, raw_gaze, blink_state, fps, paused)

        cv2.imshow("Eye Control System", frame)

    cap.release()
    cv2.destroyAllWindows()
    print("\n  Eye Control System stopped. Goodbye!\n")


if __name__ == "__main__":
    main()
