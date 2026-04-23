"""
test_blink.py
=============
Standalone test for blink detection.
Run this first to verify your camera and blink detection work
BEFORE running the full system.

Usage:
    python test_blink.py
"""

import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance as dist
import time

EAR_THRESHOLD  = 0.20
CONSEC_FRAMES  = 2
DOUBLE_WIN     = 0.35

mp_face_mesh = mp.solutions.face_mesh

LEFT_EAR_PTS  = [362, 385, 387, 263, 373, 380]
RIGHT_EAR_PTS = [33,  160, 158, 133, 153, 144]


def ear(eye_pts):
    A = dist.euclidean(eye_pts[1], eye_pts[5])
    B = dist.euclidean(eye_pts[2], eye_pts[4])
    C = dist.euclidean(eye_pts[0], eye_pts[3])
    return (A + B) / (2.0 * C + 1e-6)


def to_px(pts, indices, w, h):
    return np.array([[int(pts[i].x * w), int(pts[i].y * h)] for i in indices])


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    total_blinks   = 0
    frame_counter  = 0
    blink_times    = []

    print("Blink Test Running — look at the window")
    print("Single blink = CLICK | Double blink = DOUBLE CLICK | Q = quit\n")

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as fm:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res   = fm.process(rgb)

            action_text = ""

            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark

                left_pts  = to_px(lm, LEFT_EAR_PTS,  w, h)
                right_pts = to_px(lm, RIGHT_EAR_PTS, w, h)

                avg_ear = (ear(left_pts) + ear(right_pts)) / 2.0

                for pt in left_pts:
                    cv2.circle(frame, tuple(pt), 2, (100, 220, 100), -1)
                for pt in right_pts:
                    cv2.circle(frame, tuple(pt), 2, (100, 220, 100), -1)

                # Bar
                bar_h  = int(avg_ear / 0.40 * 80)
                color  = (0, 220, 80) if avg_ear > EAR_THRESHOLD else (0, 80, 220)
                cv2.rectangle(frame, (15, h//2 - 40), (25, h//2 + 40), (40,40,40), -1)
                cv2.rectangle(frame, (15, h//2+40-bar_h), (25, h//2+40), color, -1)
                cv2.putText(frame, f"EAR {avg_ear:.2f}", (10, h//2-50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180,180,180), 1)

                if avg_ear < EAR_THRESHOLD:
                    frame_counter += 1
                else:
                    if frame_counter >= CONSEC_FRAMES:
                        total_blinks += 1
                        now = time.time()
                        blink_times = [t for t in blink_times if now-t < DOUBLE_WIN*2]
                        blink_times.append(now)
                        recent = [t for t in blink_times if now-t <= DOUBLE_WIN]
                        if len(recent) >= 2:
                            action_text = "DOUBLE CLICK!"
                            blink_times = []
                            print(f"  [DOUBLE BLINK] total={total_blinks}")
                        else:
                            action_text = "click"
                            print(f"  [SINGLE BLINK] total={total_blinks}")
                    frame_counter = 0

                # Action text
                if action_text:
                    color_map = {"DOUBLE CLICK!": (0,200,100), "click": (0,150,255)}
                    cv2.putText(frame, action_text, (w//2-80, h//3),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color_map.get(action_text, (255,255,255)), 2)

            cv2.putText(frame, f"Blinks: {total_blinks}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
            cv2.putText(frame, "Q = quit", (10, h-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120,120,120), 1)

            cv2.imshow("Blink Test", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nDone. Total blinks detected: {total_blinks}")


if __name__ == "__main__":
    main()
