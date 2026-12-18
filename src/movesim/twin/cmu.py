"""Read CMU motion-capture clips (the 31-joint source skeleton, as glTF) into joint centres.

The clips come from the CMU Graphics Lab Motion Capture Database (mocap.cs.cmu.edu; the
database was created with funding from NSF EIA-0196217), as repackaged with their original
joint rotations by codepawl/cmu-mocap-glb on Hugging Face (`skeleton/` files). Each subject's
skeleton has that subject's bone lengths, so the clips are motion with a known body: the
ground truth the twin is checked against.

`limit` scales chosen joints' rotations toward rest (0.8 = 20 % less movement), to make a
"before" version of a recording whose "after" is the real one.
"""

import json
import struct
from pathlib import Path

import numpy as np

# CMU joint -> twin landmark (joint centres). The CMU node of a bone sits at its proximal joint.
JOINTS = {
    "lfemur": "hip_L", "rfemur": "hip_R", "ltibia": "knee_L", "rtibia": "knee_R",
    "lfoot": "ankle_L", "rfoot": "ankle_R", "ltoes": "toe_L", "rtoes": "toe_R",
    "lhumerus": "shoulder_L", "rhumerus": "shoulder_R", "lradius": "elbow_L", "rradius": "elbow_R",
    "lwrist": "wrist_L", "rwrist": "wrist_R", "head": "head",
}

# CMU (y up, x the subject's left, z forward) -> twin world (x forward, y left, z up)
TO_ZUP = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)

COMPONENTS = {5126: ("<f", 4)}
NCOMP = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}


def _read(path):
    b = Path(path).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    gltf = json.loads(b[20:20 + n])
    off = 20 + n
    bin_len = struct.unpack("<I", b[off:off + 4])[0]
    blob = b[off + 8:off + 8 + bin_len]

    def accessor(i):
        a = gltf["accessors"][i]
        view = gltf["bufferViews"][a["bufferView"]]
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        k = NCOMP[a["type"]]
        arr = np.frombuffer(blob, "<f4", count=a["count"] * k, offset=start)
        return arr.reshape(a["count"], k) if k > 1 else arr
    return gltf, accessor


def quat_mat(q):
    """(x, y, z, w) quaternions [..., 4] -> rotation matrices [..., 3, 3]."""
    x, y, z, w = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def quat_pow(q, alpha):
    """Scale the rotation angle of (x, y, z, w) quaternions by alpha."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q[..., 3:4] < 0, -q, q)
    angle = 2 * np.arccos(np.clip(q[..., 3], -1, 1))
    axis = q[..., :3] / np.maximum(np.sin(angle / 2), 1e-9)[..., None]
    half = alpha * angle / 2
    return np.concatenate([axis * np.sin(half)[..., None], np.cos(half)[..., None]], -1)


def load(path, fps=30, limit=None):
    """Joint centres of a clip: (points [frames, n, 3] in m, z up; landmark names; fps;
    the subject's true segment geometry as rest-pose points [n, 3])."""
    gltf, acc = _read(path)
    nodes = gltf["nodes"]
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    anim = gltf["animations"][0]
    times = None
    rot = {i: np.array(n.get("rotation", [0, 0, 0, 1]), float) for i, n in enumerate(nodes)}
    trans = {i: np.array(n.get("translation", [0, 0, 0]), float) for i, n in enumerate(nodes)}
    rot_t, trans_t = {}, {}
    for ch in anim["channels"]:
        s = anim["samplers"][ch["sampler"]]
        t = acc(s["input"])
        times = t if times is None or len(t) > len(times) else times
        v = acc(s["output"]).astype(float)
        (rot_t if ch["target"]["path"] == "rotation" else trans_t)[ch["target"]["node"]] = (t, v)
    frame_t = np.arange(0, times[-1], 1 / fps)

    def sample(t, v):
        out = np.empty((len(frame_t), v.shape[1]))
        for k in range(v.shape[1]):
            out[:, k] = np.interp(frame_t, t, v[:, k])
        return out

    names_by_node = {i: n.get("name") for i, n in enumerate(nodes)}
    limit = limit or {}
    world_r, world_p = {}, {}
    rest_r, rest_p = {}, {}
    order = sorted(range(len(nodes)), key=lambda i: _depth(i, parent))
    for i in order:
        r = rot_t[i] if i in rot_t else None
        q = sample(*r) if r is not None else np.tile(rot[i], (len(frame_t), 1))
        if names_by_node[i] in limit:
            q = quat_pow(q, limit[names_by_node[i]])
        R = quat_mat(q)
        p = sample(*trans_t[i]) if i in trans_t else np.tile(trans[i], (len(frame_t), 1))
        if i in parent:
            pr, pp = world_r[parent[i]], world_p[parent[i]]
            world_r[i] = pr @ R
            world_p[i] = pp + np.einsum("fij,fj->fi", pr, p)
            rest_r[i] = rest_r[parent[i]]
            rest_p[i] = rest_p[parent[i]] + trans[i]
        else:
            world_r[i], world_p[i] = R, p
            rest_r[i], rest_p[i] = np.eye(3), np.zeros(3)
    idx = {n: i for i, n in names_by_node.items()}
    names = list(JOINTS.values())
    pts = np.stack([world_p[idx[j]] for j in JOINTS], 1) @ TO_ZUP.T
    rest = np.stack([rest_p[idx[j]] for j in JOINTS]) @ TO_ZUP.T
    return pts, names, fps, rest


def _depth(i, parent):
    d = 0
    while i in parent:
        i = parent[i]
        d += 1
    return d
