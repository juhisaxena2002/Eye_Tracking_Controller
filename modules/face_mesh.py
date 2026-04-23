"""
Face Mesh Detector
==================
Uses MediaPipe Face Mesh to detect 478 3D facial landmarks.
Returns normalized (0-1) landmark coordinates.
"""

import mediapipe as mp
import numpy as np
import cv2


# Key landmark indices for eye regions
# Left eye (from viewer's perspective = right eye on mirrored frame)
LEFT_EYE_INDICES  = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE_INDICES = [33,  7,   163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

# 6-point EAR landmarks (tight eye boundary)
LEFT_EAR_PTS  = [362, 385, 387, 263, 373, 380]  # p1..p6
RIGHT_EAR_PTS = [33,  160, 158, 133, 153, 144]

# Iris center landmarks (MediaPipe provides these with iris model)
LEFT_IRIS  = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]

# Face outline for head pose
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
             397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
             172, 58,  132, 93,  234, 127, 162, 21,  54,  103, 67,  109]


class FaceMeshDetector:
    def __init__(self, max_faces=1, min_detection_confidence=0.7, min_tracking_confidence=0.7):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=max_faces,
            refine_landmarks=True,          # Enables iris landmarks (468-477)
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self._last_landmarks = None

    def detect(self, frame_bgr):
        """
        Process a BGR frame and return landmark data dict, or None if no face.

        Returns dict with:
          - 'raw'       : mediapipe NormalizedLandmarkList
          - 'points'    : np.ndarray shape (N, 3) normalized [0,1] xyz
          - 'left_ear'  : 6 EAR points for left eye  (pixel coords)
          - 'right_ear' : 6 EAR points for right eye (pixel coords)
          - 'left_iris' : 5 iris points left eye      (pixel coords)
          - 'right_iris': 5 iris points right eye     (pixel coords)
          - 'h', 'w'    : frame dimensions
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.face_mesh.process(rgb)
        rgb.flags.writeable = True

        if not results.multi_face_landmarks:
            return None

        raw_lm = results.multi_face_landmarks[0]
        h, w = frame_bgr.shape[:2]

        # All 478 landmarks as numpy array (normalized)
        pts = np.array([[lm.x, lm.y, lm.z] for lm in raw_lm.landmark])

        def to_px(indices):
            return np.array([[int(pts[i][0] * w), int(pts[i][1] * h)] for i in indices])

        landmarks = {
            "raw"        : raw_lm,
            "points"     : pts,
            "left_ear"   : to_px(LEFT_EAR_PTS),
            "right_ear"  : to_px(RIGHT_EAR_PTS),
            "left_iris"  : to_px(LEFT_IRIS),
            "right_iris" : to_px(RIGHT_IRIS),
            "left_eye"   : to_px(LEFT_EYE_INDICES),
            "right_eye"  : to_px(RIGHT_EYE_INDICES),
            "h"          : h,
            "w"          : w,
        }

        self._last_landmarks = landmarks
        return landmarks

    def get_iris_center(self, landmarks, eye="left"):
        """Return pixel (x, y) center of the specified iris."""
        key = "left_iris" if eye == "left" else "right_iris"
        iris_pts = landmarks[key]
        center = iris_pts[0]  # MediaPipe puts iris center at index 0 of iris group
        return center

    def get_eye_center(self, landmarks, eye="left"):
        """Return pixel center of eye from EAR points."""
        pts = landmarks["left_ear"] if eye == "left" else landmarks["right_ear"]
        return pts.mean(axis=0).astype(int)
