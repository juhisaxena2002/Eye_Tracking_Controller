"""
Overlay Renderer
================
Draws debug/status information on the camera preview frame.
Shows: eye landmarks, gaze point, EAR value, FPS, blink state, feedback.
"""

import cv2
import numpy as np
import time


class OverlayRenderer:
    def __init__(self, debug=False):
        self._debug     = debug
        self._feedback  = None   # {text, color, expires}
        self._gaze_hist = []     # recent gaze positions for trail

    def toggle_debug(self):
        self._debug = not self._debug

    def trigger_feedback(self, text, color=(0, 200, 255), duration=0.6):
        """Flash a text label on screen for short duration."""
        self._feedback = {
            "text"   : text,
            "color"  : color,
            "expires": time.time() + duration
        }

    def render(self, frame, landmarks, gaze_norm, blink_state, fps, paused=False):
        """Draw all overlays onto frame in-place."""
        h, w = frame.shape[:2]

        if landmarks is not None:
            if self._debug:
                self._draw_eye_landmarks(frame, landmarks)
                self._draw_iris(frame, landmarks)
            self._draw_ear_bar(frame, blink_state.get("ear", 0), w, h)
            self._draw_gaze_dot(frame, gaze_norm, w, h)

        self._draw_status_bar(frame, fps, blink_state, w, h)
        self._draw_feedback(frame, w, h)

        if blink_state.get("eye_closed"):
            self._draw_blink_indicator(frame, w, h)

    def draw_no_face(self, frame):
        h, w = frame.shape[:2]
        cv2.putText(frame, "No face detected — please face the camera",
                    (w//2 - 200, h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 80, 220), 1, cv2.LINE_AA)

    def draw_paused(self, frame):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
        cv2.putText(frame, "PAUSED  —  press P to resume",
                    (w//2 - 160, h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Private drawing helpers
    # ------------------------------------------------------------------

    def _draw_eye_landmarks(self, frame, landmarks):
        for pt in landmarks["left_ear"]:
            cv2.circle(frame, tuple(pt), 2, (100, 220, 100), -1)
        for pt in landmarks["right_ear"]:
            cv2.circle(frame, tuple(pt), 2, (100, 220, 100), -1)

    def _draw_iris(self, frame, landmarks):
        # Left iris center
        lc = landmarks["left_iris"][0]
        cv2.circle(frame, tuple(lc), 4, (0, 200, 255), -1)
        cv2.circle(frame, tuple(lc), 8, (0, 200, 255), 1)
        # Right iris center
        rc = landmarks["right_iris"][0]
        cv2.circle(frame, tuple(rc), 4, (0, 200, 255), -1)
        cv2.circle(frame, tuple(rc), 8, (0, 200, 255), 1)

    def _draw_gaze_dot(self, frame, gaze_norm, w, h):
        """Draw a small dot showing where gaze maps to on the preview."""
        if gaze_norm is None:
            return
        gx = int(gaze_norm[0] * w)
        gy = int(gaze_norm[1] * h)
        gx = max(5, min(gx, w - 5))
        gy = max(5, min(gy, h - 5))

        # Trail
        self._gaze_hist.append((gx, gy))
        if len(self._gaze_hist) > 8:
            self._gaze_hist.pop(0)

        for i, pt in enumerate(self._gaze_hist[:-1]):
            alpha = i / len(self._gaze_hist)
            color = (int(255 * alpha), int(100 + 100 * alpha), 50)
            cv2.circle(frame, pt, 2, color, -1)

        cv2.circle(frame, (gx, gy), 8, (0, 255, 150), 2)
        cv2.circle(frame, (gx, gy), 2, (0, 255, 150), -1)

    def _draw_ear_bar(self, frame, ear, w, h):
        """Draw EAR value as vertical bar on left side."""
        bar_h  = 80
        bar_w  = 10
        x, y   = 15, h // 2 - bar_h // 2

        # Background
        cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (40, 40, 40), -1)

        # Fill based on EAR
        fill_h = int(bar_h * min(ear / 0.35, 1.0))
        color  = (0, 220, 100) if ear > 0.20 else (0, 80, 220)
        cv2.rectangle(frame, (x, y + bar_h - fill_h), (x + bar_w, y + bar_h), color, -1)

        cv2.putText(frame, f"{ear:.2f}", (x - 2, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)
        cv2.putText(frame, "EAR", (x - 2, y + bar_h + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (130, 130, 130), 1)

    def _draw_status_bar(self, frame, fps, blink_state, w, h):
        """Bottom status bar."""
        bar_y = h - 28
        cv2.rectangle(frame, (0, bar_y), (w, h), (15, 15, 20), -1)

        info = (
            f"FPS: {fps:.0f}  |  "
            f"Blinks: {blink_state.get('total_blinks', 0)}  |  "
            f"EAR: {blink_state.get('ear', 0):.2f}  |  "
            "Q=quit  P=pause  C=calibrate  D=debug"
        )
        cv2.putText(frame, info, (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 140, 140), 1, cv2.LINE_AA)

    def _draw_blink_indicator(self, frame, w, h):
        """Show blink indicator when eye is closed."""
        cv2.circle(frame, (w - 25, 25), 12, (0, 120, 255), -1)
        cv2.putText(frame, "BLINK", (w - 75, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 180, 255), 1)

    def _draw_feedback(self, frame, w, h):
        """Flash action feedback text."""
        if self._feedback is None:
            return
        if time.time() > self._feedback["expires"]:
            self._feedback = None
            return

        text  = self._feedback["text"].upper()
        color = self._feedback["color"]
        size  = 1.0

        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, 2)
        tx = (w - tw) // 2
        ty = h // 3

        # Shadow
        cv2.putText(frame, text, (tx + 2, ty + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, cv2.LINE_AA)
