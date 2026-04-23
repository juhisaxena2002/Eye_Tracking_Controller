"""
Blink Detector
==============
Detects single and double blinks using the Eye Aspect Ratio (EAR).

EAR formula:
    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)

where p1..p6 are the 6 eye landmark points arranged clockwise.
EAR is ~0.3 when eye is open, drops below threshold (~0.2) on blink.
"""

import time
import numpy as np
from scipy.spatial import distance as dist


class BlinkDetector:
    def __init__(self, ear_threshold=0.20, consec_frames=2, double_blink_window=0.35):
        """
        Args:
            ear_threshold    : EAR value below which eye is considered closed
            consec_frames    : frames eye must be closed to count as blink
            double_blink_window : max seconds between two blinks to be "double"
        """
        self.EAR_THRESH         = ear_threshold
        self.CONSEC_FRAMES      = consec_frames
        self.DOUBLE_BLINK_WIN   = double_blink_window

        # State
        self._frame_counter     = 0       # consecutive closed frames
        self._blink_times       = []      # timestamps of recent blinks
        self._total_blinks      = 0
        self._last_single_time  = 0
        self._pending_single    = False   # waiting to confirm it's not a double
        self._single_delay      = double_blink_window + 0.05  # fire single after this

        # EAR history for smoothing
        self._ear_history       = []
        self._history_len       = 4

    @staticmethod
    def eye_aspect_ratio(eye_points):
        """
        Compute EAR given 6 (x,y) eye landmark points.
        Points order: [p1, p2, p3, p4, p5, p6] (see landmark indices in face_mesh.py)
        """
        # Vertical distances
        A = dist.euclidean(eye_points[1], eye_points[5])
        B = dist.euclidean(eye_points[2], eye_points[4])
        # Horizontal distance
        C = dist.euclidean(eye_points[0], eye_points[3])
        ear = (A + B) / (2.0 * C) if C > 0 else 0.0
        return ear

    def _smooth_ear(self, ear):
        self._ear_history.append(ear)
        if len(self._ear_history) > self._history_len:
            self._ear_history.pop(0)
        return np.mean(self._ear_history)

    def update(self, landmarks, frame_shape=None):
        """
        Call each frame with new landmarks.
        Returns dict:
            {
              "single_blink" : bool,
              "double_blink" : bool,
              "ear"          : float,
              "eye_closed"   : bool,
              "total_blinks" : int,
            }
        """
        result = {
            "single_blink" : False,
            "double_blink" : False,
            "ear"          : 0.0,
            "eye_closed"   : False,
            "total_blinks" : self._total_blinks,
        }

        left_ear  = self.eye_aspect_ratio(landmarks["left_ear"])
        right_ear = self.eye_aspect_ratio(landmarks["right_ear"])
        avg_ear   = (left_ear + right_ear) / 2.0
        avg_ear   = self._smooth_ear(avg_ear)

        result["ear"] = round(avg_ear, 3)
        now = time.time()

        if avg_ear < self.EAR_THRESH:
            self._frame_counter += 1
            result["eye_closed"] = True
        else:
            # Eye just opened — was it a blink?
            if self._frame_counter >= self.CONSEC_FRAMES:
                self._total_blinks += 1
                result["total_blinks"] = self._total_blinks

                # Check timing for double blink
                # Clean old blink times
                self._blink_times = [t for t in self._blink_times if now - t < self.DOUBLE_BLINK_WIN * 2]
                self._blink_times.append(now)

                recent = [t for t in self._blink_times if now - t <= self.DOUBLE_BLINK_WIN]

                if len(recent) >= 2:
                    # Double blink!
                    result["double_blink"] = True
                    self._blink_times = []   # reset after consuming
                    self._pending_single = False
                else:
                    # Might be single — wait briefly to confirm not double
                    self._pending_single = True
                    self._last_single_time = now

            self._frame_counter = 0

        # Fire pending single blink if enough time passed (not followed by another blink)
        if self._pending_single and not result["double_blink"]:
            if now - self._last_single_time > self._single_delay:
                result["single_blink"] = True
                self._pending_single = False

        return result

    def reset(self):
        self._frame_counter    = 0
        self._blink_times      = []
        self._total_blinks     = 0
        self._pending_single   = False
        self._ear_history      = []

    @property
    def total_blinks(self):
        return self._total_blinks
