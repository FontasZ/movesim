"""Real recordings: MediaPipe landmarks (from tools/detect_video.py) and camera calibrations.

MediaPipe's 33 landmarks map onto the twin's video landmarks (movesim.twin.landmarks.VIDEO);
"left" is the person's left in both.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from movesim.twin.multiview import Camera

MEDIAPIPE = {
    "ear_L": 7, "ear_R": 8, "shoulder_L": 11, "shoulder_R": 12, "elbow_L": 13, "elbow_R": 14,
    "wrist_L": 15, "wrist_R": 16, "hip_L": 23, "hip_R": 24, "knee_L": 25, "knee_R": 26,
    "ankle_L": 27, "ankle_R": 28, "heel_L": 29, "heel_R": 30, "toe_L": 31, "toe_R": 32,
}
NAMES = list(MEDIAPIPE)


def load_landmarks(paths, min_visibility=0.5):
    """uv [cams, frames, n, 2], seen [cams, frames, n], fps from tools/detect_video.py outputs.
    Cameras with different frame counts are cut to the shortest (they must start together)."""
    data = [np.load(p) for p in paths]
    F = min(len(d["uv"]) for d in data)
    cols = list(MEDIAPIPE.values())
    uv = np.stack([d["uv"][:F, cols] for d in data])
    seen = np.stack([d["visibility"][:F, cols] >= min_visibility for d in data]) & np.isfinite(uv).all(-1)
    return uv, seen, float(data[0]["fps"])


def qualisys_cameras(qca_path, names=None):
    """Cameras from a Qualisys .qca.txt calibration, converted as Pose2Sim does
    (Utilities/calib_qca_to_toml.py): units mm -> m, sub-pixel intrinsics / 64, the camera's pose
    in the world inverted to world -> camera and turned half a turn about its x axis.
    Lens distortion is left out (Pose2Sim scales it down to nearly nothing as well)."""
    root = ET.parse(qca_path).getroot()
    cams = {}
    for cam in root.findall("cameras/camera"):
        serial = cam.get("serial")
        fov = cam.find("fov_video")
        left, top = float(fov.get("left")), float(fov.get("top"))
        size = (int(float(fov.get("right")) - left) + 1, int(float(fov.get("bottom")) - top) + 1)
        it = cam.find("intrinsic")
        fu, fv = float(it.get("focalLengthU")) / 64, float(it.get("focalLengthV")) / 64
        cu, cv = float(it.get("centerPointU")) / 64 - left, float(it.get("centerPointV")) / 64 - top
        K = np.array([[fu, 0, cu], [0, fv, cv], [0, 0, 1]])
        tr = cam.find("transform")
        r = np.array([[float(tr.get(f"r{i}{j}")) for j in (1, 2, 3)] for i in (1, 2, 3)])
        pos = np.array([float(tr.get(k)) for k in "xyz"]) / 1000
        # Pose2Sim reads r transposed, inverts (r.T), then turns about x by pi
        R = r.T  # as read: columns -> rows
        R = R.T
        t = -R @ pos
        flip = np.diag([1.0, -1.0, -1.0])
        cams[serial] = Camera(K, flip @ R, flip @ t, size)
    order = names or sorted(cams)
    return [cams[n] for n in order]


def toml_cameras(path, names=None):
    """Cameras from a Pose2Sim / OpenCV calibration .toml (matrix, Rodrigues rotation,
    translation in m, world -> camera); distortion is left out."""
    import tomllib

    from scipy.spatial.transform import Rotation

    cal = tomllib.loads(Path(path).read_text())
    cams = {}
    for key, c in cal.items():
        if key == "metadata":
            continue
        R = Rotation.from_rotvec(c["rotation"]).as_matrix()
        cams[c.get("name", key)] = Camera(np.array(c["matrix"], float), R, np.array(c["translation"], float),
                                          tuple(int(x) for x in c["size"]))
    return [cams[n] for n in (names or list(cams))]


def cameras(path, names=None):
    """Cameras from a calibration file, in file order or picked by name (in that order)."""
    path = str(path)
    return qualisys_cameras(path, names) if path.endswith(".qca.txt") else toml_cameras(path, names)


def default_paths(folder, cams=("cam01", "cam02", "cam03", "cam04")):
    folder = Path(folder)
    return [folder / f"{c}.npz" for c in cams]
