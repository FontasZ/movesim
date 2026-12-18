"""2D body landmarks in a video, with MediaPipe Pose (the bundled "full" model, CPU).

MediaPipe needs numpy < 2, which movesim does not use, so this runs in its own throwaway
environment and writes an .npz that `movesim twin` reads:

    uv run --no-project --python 3.12 --with mediapipe==0.10.18 --with "opencv-python-headless<4.11" \
        python tools/detect_video.py VIDEO -o VIDEO.landmarks.npz

The .npz holds uv [frames, 33, 2] in pixels, visibility [frames, 33], fps and the image size.
"""

import argparse

import cv2
import mediapipe as mp
import numpy as np

# MediaPipe's 33 landmarks, by index (the ones the twin uses are named in movesim.twin.video)
NAMES = ["nose", "eye_inner_L", "eye_L", "eye_outer_L", "eye_inner_R", "eye_R", "eye_outer_R",
         "ear_L", "ear_R", "mouth_L", "mouth_R", "shoulder_L", "shoulder_R", "elbow_L", "elbow_R",
         "wrist_L", "wrist_R", "pinky_L", "pinky_R", "index_L", "index_R", "thumb_L", "thumb_R",
         "hip_L", "hip_R", "knee_L", "knee_R", "ankle_L", "ankle_R", "heel_L", "heel_R",
         "toe_L", "toe_R"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    uv, vis = [], []
    size = None
    with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1, smooth_landmarks=False,
                                min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            size = (w, h)
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_landmarks:
                lm = res.pose_landmarks.landmark
                uv.append([[p.x * w, p.y * h] for p in lm])
                vis.append([p.visibility for p in lm])
            else:
                uv.append(np.full((33, 2), np.nan))
                vis.append(np.zeros(33))
    np.savez(args.out, uv=np.array(uv, float), visibility=np.array(vis, float), fps=fps,
             size=np.array(size), names=np.array(NAMES))
    print(f"{args.video}: {len(uv)} frames, person found in {np.isfinite(np.array(uv)[:, 0, 0]).sum()}")


if __name__ == "__main__":
    main()
