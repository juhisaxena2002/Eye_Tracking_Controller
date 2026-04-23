"""
Gaze Smoother
=============
Reduces jitter in raw gaze estimates using:
  1. Exponential moving average (EMA)  — fast, low latency
  2. Sliding window mean               — more stable, slightly more lag
  3. Kalman filter                     — best for noisy signals (optional)

Default: exponential (best balance for cursor control).
"""

import numpy as np


class GazeSmoother:
    def __init__(self, window=6, method="exponential", alpha=0.35):
        """
        Args:
            window : buffer size for sliding average
            method : "exponential" | "mean" | "kalman"
            alpha  : EMA factor (0=fully smooth, 1=no smoothing)
        """
        self.method  = method
        self.alpha   = alpha
        self.window  = window

        self._buffer = []
        self._ema    = None

        # Kalman state
        if method == "kalman":
            self._init_kalman()

    # ------------------------------------------------------------------
    def update(self, gaze):
        """
        Accept new raw gaze np.array([x, y]) and return smoothed value.
        """
        if gaze is None:
            return self._ema if self._ema is not None else gaze

        if self.method == "exponential":
            return self._ema_update(gaze)
        elif self.method == "mean":
            return self._mean_update(gaze)
        elif self.method == "kalman":
            return self._kalman_update(gaze)
        return gaze

    # ------------------------------------------------------------------
    def _ema_update(self, gaze):
        if self._ema is None:
            self._ema = gaze.copy()
        else:
            self._ema = self.alpha * gaze + (1 - self.alpha) * self._ema
        return self._ema.copy()

    def _mean_update(self, gaze):
        self._buffer.append(gaze.copy())
        if len(self._buffer) > self.window:
            self._buffer.pop(0)
        mean = np.mean(self._buffer, axis=0)
        self._ema = mean
        return mean

    # ------------------------------------------------------------------
    # Simple 2D Kalman filter
    # ------------------------------------------------------------------
    def _init_kalman(self):
        """4-state Kalman: [x, y, vx, vy]"""
        self.kf_x = np.zeros(4)               # state
        self.kf_P = np.eye(4) * 1.0           # covariance
        dt = 1.0
        self.kf_F = np.array([                 # transition
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1,  0],
            [0, 0, 0,  1],
        ])
        self.kf_H = np.array([                 # observation
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ])
        self.kf_Q = np.eye(4) * 0.001          # process noise
        self.kf_R = np.eye(2) * 0.01           # measurement noise
        self._kf_initialized = False

    def _kalman_update(self, gaze):
        z = gaze

        if not self._kf_initialized:
            self.kf_x[:2] = z
            self._kf_initialized = True
            return z.copy()

        # Predict
        x_pred = self.kf_F @ self.kf_x
        P_pred = self.kf_F @ self.kf_P @ self.kf_F.T + self.kf_Q

        # Update
        y  = z - self.kf_H @ x_pred
        S  = self.kf_H @ P_pred @ self.kf_H.T + self.kf_R
        K  = P_pred @ self.kf_H.T @ np.linalg.inv(S)
        self.kf_x = x_pred + K @ y
        self.kf_P = (np.eye(4) - K @ self.kf_H) @ P_pred

        return self.kf_x[:2].copy()

    def reset(self):
        self._buffer   = []
        self._ema      = None
        if self.method == "kalman":
            self._init_kalman()
