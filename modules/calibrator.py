"""
Calibrator
==========
9-point calibration screen:
- Shows dots on screen one by one
- User looks at each dot until it turns green (dwell time met)
- Collects gaze samples at each reference point
- Computes affine transform: raw_gaze → screen coordinates

Calibration points arranged in 3×3 grid:
    TL  TC  TR
    ML  MC  MR
    BL  BC  BR
"""

import cv2
import numpy as np
import time


CALIB_POINTS_NORM = [
    (0.1, 0.1), (0.5, 0.1), (0.9, 0.1),   # Top row
    (0.1, 0.5), (0.5, 0.5), (0.9, 0.5),   # Middle row
    (0.1, 0.9), (0.5, 0.9), (0.9, 0.9),   # Bottom row
]

DWELL_TIME    = 1.5   # seconds to look at dot before accepting
SAMPLES_NEED  = 20    # gaze samples to collect per point


class Calibrator:
    def __init__(self, cap, face_detector, gaze_estimator):
        self.cap             = cap
        self.face_detector   = face_detector
        self.gaze_estimator  = gaze_estimator
        self._transform      = None

        # Try to get screen size
        try:
            import pyautogui
            self._screen_w, self._screen_h = pyautogui.size()
        except Exception:
            self._screen_w, self._screen_h = 1920, 1080

    def use_defaults(self):
        """Use identity transform (no calibration)."""
        self._transform = None

    def get_transform(self):
        return self._transform

    def run(self):
        """
        Run full 9-point calibration.
        Returns True on success, False on failure/escape.
        """
        # Use the camera frame as the display canvas for calibration overlay
        # Create a fullscreen window
        win_name = "Eye Control - Calibration"
        cv2.namedWindow(win_name, cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        screen_w, screen_h = self._screen_w, self._screen_h
        canvas_w, canvas_h = screen_w, screen_h

        ref_pts  = []   # screen coords of calibration targets
        gaze_pts = []   # collected gaze readings (raw normalized)

        success = True

        # Show instruction screen
        self._show_instruction(win_name, canvas_w, canvas_h)
        time.sleep(2.5)

        for idx, (nx, ny) in enumerate(CALIB_POINTS_NORM):
            px = int(nx * canvas_w)
            py = int(ny * canvas_h)

            samples      = []
            dwell_start  = None
            accepted     = False

            while not accepted:
                ret, frame = self.cap.read()
                if not ret:
                    continue
                frame = cv2.flip(frame, 1)

                key = cv2.waitKey(1) & 0xFF
                if key == 27:   # ESC
                    success = False
                    break

                # Draw calibration dot
                canvas = self._make_canvas(canvas_w, canvas_h, idx + 1, len(CALIB_POINTS_NORM))
                progress = len(samples) / SAMPLES_NEED

                # Outer ring (progress)
                self._draw_dot(canvas, px, py, progress)

                # Detect gaze
                landmarks = self.face_detector.detect(frame)
                if landmarks:
                    raw = self.gaze_estimator.estimate(landmarks, frame.shape)
                    if raw is not None:
                        if dwell_start is None:
                            dwell_start = time.time()

                        elapsed = time.time() - dwell_start
                        if elapsed >= DWELL_TIME or len(samples) >= SAMPLES_NEED:
                            if len(samples) >= SAMPLES_NEED:
                                accepted = True
                        else:
                            samples.append(raw.copy())
                    else:
                        dwell_start = None
                else:
                    dwell_start = None

                # Show mini camera feed in corner
                small = cv2.resize(frame, (160, 120))
                canvas[canvas_h-130:canvas_h-10, 10:170] = small

                cv2.imshow(win_name, canvas)

            if not success:
                break

            if samples:
                mean_gaze = np.mean(samples, axis=0)
                ref_pts.append([px / canvas_w, py / canvas_h])
                gaze_pts.append(mean_gaze)

            # Flash green to confirm
            canvas = self._make_canvas(canvas_w, canvas_h, idx + 1, len(CALIB_POINTS_NORM))
            cv2.circle(canvas, (px, py), 30, (0, 220, 80), -1)
            cv2.imshow(win_name, canvas)
            cv2.waitKey(300)

        cv2.destroyWindow(win_name)

        if success and len(ref_pts) >= 4:
            self._compute_transform(np.array(gaze_pts), np.array(ref_pts))
            return True
        return False

    def _compute_transform(self, gaze_pts, ref_pts):
        """Fit affine transform: gaze_pts → ref_pts using least squares."""
        # Build Ax = b system
        N = len(gaze_pts)
        A = []
        b_x = []
        b_y = []
        for i in range(N):
            gx, gy = gaze_pts[i]
            rx, ry = ref_pts[i]
            A.append([gx, gy, 1, 0,  0,  0])
            A.append([0,  0,  0, gx, gy, 1])
            b_x.append(rx)
            b_y.append(ry)

        A  = np.array(A, dtype=np.float64)
        bv = np.array(b_x + b_y, dtype=np.float64)

        # Solve
        params, _, _, _ = np.linalg.lstsq(A, bv, rcond=None)
        # params = [a, b, c, d, e, f]  →  [[a,b,c],[d,e,f]]
        self._transform = np.array([
            [params[0], params[1], params[2]],
            [params[3], params[4], params[5]],
        ], dtype=np.float64)

    def _make_canvas(self, w, h, current, total):
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:] = (15, 15, 20)
        text = f"Calibration  {current}/{total}  —  Look at the dot"
        cv2.putText(canvas, text, (w//2 - 200, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 1, cv2.LINE_AA)
        return canvas

    def _draw_dot(self, canvas, px, py, progress):
        # Background circle
        cv2.circle(canvas, (px, py), 30, (60, 60, 80), -1)
        # Progress arc — approximate with filled circle based on progress
        color = (
            int(50 + 150 * progress),
            int(100 + 120 * progress),
            int(255 - 150 * progress)
        )
        radius = int(10 + 20 * progress)
        cv2.circle(canvas, (px, py), radius, color, -1)
        # Center dot
        cv2.circle(canvas, (px, py), 5, (255, 255, 255), -1)

    def _show_instruction(self, win_name, w, h):
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:] = (15, 15, 20)
        lines = [
            "Eye Control System — Calibration",
            "",
            "9 dots will appear one at a time.",
            "Look at each dot and hold your gaze until it turns green.",
            "",
            "Keep your head still. Sit at a comfortable distance.",
            "",
            "Starting in 3 seconds..."
        ]
        y = h // 2 - len(lines) * 22
        for line in lines:
            size = 0.7 if line else 0.4
            color = (220, 220, 220) if "Calibration" in line else (160, 160, 160)
            cv2.putText(canvas, line, (w//2 - 300, y),
                        cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
            y += 44
        cv2.imshow(win_name, canvas)
        cv2.waitKey(1)
