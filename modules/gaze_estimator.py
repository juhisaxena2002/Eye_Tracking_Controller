"""
Gaze Estimator
==============
Converts iris landmark positions → normalized gaze vector → screen (x, y).

Two methods available:
  1. Iris ratio  : simple ratio of iris pos within eye bounding box → fast, no 3D
  2. Head pose   : uses solvePnP for 3D head orientation → more accurate

Default is iris ratio + calibration transform.
"""

import cv2
import numpy as np


# 3D model points for head pose estimation (in mm, arbitrary scale)
MODEL_3D_POINTS = np.array([
    (0.0,    0.0,    0.0),     # Nose tip          - landmark 1
    (0.0,   -330.0, -65.0),    # Chin              - landmark 152
    (-225.0, 170.0, -135.0),   # Left eye corner   - landmark 33
    (225.0,  170.0, -135.0),   # Right eye corner  - landmark 263
    (-150.0,-150.0, -125.0),   # Left mouth corner - landmark 61
    (150.0, -150.0, -125.0),   # Right mouth corner- landmark 291
], dtype=np.float64)

POSE_LANDMARK_IDS = [1, 152, 33, 263, 61, 291]


class GazeEstimator:
    def __init__(self):
        self._transform = None    # calibration affine transform (2x3)
        self._use_head_pose = False

    def set_calibration(self, transform):
        """Set the affine calibration transform (from Calibrator)."""
        self._transform = transform

    def estimate(self, landmarks, frame_shape):
        """
        Returns normalized screen gaze (x, y) in [0, 1], or None.
        """
        raw = self._iris_ratio_gaze(landmarks, frame_shape)
        if raw is None:
            return None

        if self._transform is not None:
            gaze = self._apply_calibration(raw)
        else:
            gaze = raw

        # Clamp to [0, 1]
        gaze = np.clip(gaze, 0.0, 1.0)
        return gaze

    # ------------------------------------------------------------------
    # Iris ratio method
    # ------------------------------------------------------------------
    def _iris_ratio_gaze(self, landmarks, frame_shape):
        """
        Computes gaze as the ratio of iris center within the eye bounding box.
        Returns np.array([gaze_x, gaze_y]) normalized to [0, 1] screen coords.
        """
        h, w = frame_shape[:2]

        left_iris  = landmarks["left_iris"][0]    # (x, y) pixel
        right_iris = landmarks["right_iris"][0]

        left_eye_pts  = landmarks["left_ear"]
        right_eye_pts = landmarks["right_ear"]

        def iris_in_eye(iris_pt, eye_pts):
            ex_min = eye_pts[:, 0].min()
            ex_max = eye_pts[:, 0].max()
            ey_min = eye_pts[:, 1].min()
            ey_max = eye_pts[:, 1].max()
            eye_w  = max(ex_max - ex_min, 1)
            eye_h  = max(ey_max - ey_min, 1)
            rx = (iris_pt[0] - ex_min) / eye_w
            ry = (iris_pt[1] - ey_min) / eye_h
            return rx, ry

        lr_x, lr_y = iris_in_eye(left_iris,  left_eye_pts)
        rr_x, rr_y = iris_in_eye(right_iris, right_eye_pts)

        # Average both eyes
        gaze_x = (lr_x + rr_x) / 2.0
        gaze_y = (lr_y + rr_y) / 2.0

        return np.array([gaze_x, gaze_y], dtype=np.float64)

    # ------------------------------------------------------------------
    # Head pose method (optional, more accurate)
    # ------------------------------------------------------------------
    def _head_pose_gaze(self, landmarks, frame_shape):
        """
        Uses solvePnP to estimate head rotation, then projects gaze forward.
        """
        h, w = frame_shape[:2]
        pts  = landmarks["points"]

        image_pts = np.array([
            [pts[i][0] * w, pts[i][1] * h] for i in POSE_LANDMARK_IDS
        ], dtype=np.float64)

        focal_len  = w
        cam_matrix = np.array([
            [focal_len, 0,         w / 2],
            [0,         focal_len, h / 2],
            [0,         0,         1    ]
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1))

        ok, rot_vec, trans_vec = cv2.solvePnP(
            MODEL_3D_POINTS, image_pts, cam_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            return None

        rot_mat, _ = cv2.Rodrigues(rot_vec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rot_mat)

        pitch = angles[0]  # up/down
        yaw   = angles[1]  # left/right

        # Map to [0,1]: yaw ∈ [-30, 30], pitch ∈ [-20, 20]
        gaze_x = np.clip((yaw   + 30) / 60.0, 0, 1)
        gaze_y = np.clip((pitch + 20) / 40.0, 0, 1)

        return np.array([gaze_x, gaze_y], dtype=np.float64)

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------
    def _apply_calibration(self, raw):
        """Apply affine calibration transform to raw gaze."""
        if self._transform is None:
            return raw
        pt = np.array([[raw[0], raw[1]]], dtype=np.float64)
        transformed = cv2.transform(pt.reshape(1, 1, 2), self._transform)
        return transformed.flatten()
