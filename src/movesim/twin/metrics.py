"""Joint angles from landmark points, ranges of motion, and comparisons.

The angles are geometric, between lines through landmark points, so they mean the same for
the motion-capture truth, the raw video points and the twin:

    knee      180° minus the angle hip-knee-ankle (0 = straight)
    hip       angle between the thigh and the trunk line, mid-shoulder to mid-hip (0 = standing)
    shoulder  angle between the upper arm and the trunk line (0 = arm by the side)
    elbow     180° minus the angle shoulder-elbow-wrist
    trunk_lean     trunk line from vertical
    trunk_turn     shoulder line against hip line, seen from above (signed, + = to the left)
    trunk_side     trunk line tilted toward the left (+) or right, in the plane of the hips
"""

import numpy as np

ANGLES = ("knee_L", "knee_R", "hip_L", "hip_R", "shoulder_L", "shoulder_R", "elbow_L", "elbow_R",
          "trunk_lean", "trunk_turn", "trunk_side")

# The ranges a session reports.
ROM_ANGLES = ANGLES


def _angle(u, v):
    c = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def angles(points, names):
    """{angle: degrees [frames]} from points [frames, n, 3] (z up)."""
    i = {n: k for k, n in enumerate(names)}
    P = lambda n: points[:, i[n]]  # noqa: E731
    mid_hip = 0.5 * (P("hip_L") + P("hip_R"))
    mid_sh = 0.5 * (P("shoulder_L") + P("shoulder_R"))
    down = mid_hip - mid_sh
    out = {}
    for s in "LR":
        out[f"knee_{s}"] = 180 - _angle(P(f"hip_{s}") - P(f"knee_{s}"), P(f"ankle_{s}") - P(f"knee_{s}"))
        out[f"hip_{s}"] = _angle(down, P(f"knee_{s}") - P(f"hip_{s}"))
        out[f"shoulder_{s}"] = _angle(down, P(f"elbow_{s}") - P(f"shoulder_{s}"))
        out[f"elbow_{s}"] = 180 - _angle(P(f"shoulder_{s}") - P(f"elbow_{s}"), P(f"wrist_{s}") - P(f"elbow_{s}"))
    up = -down
    out["trunk_lean"] = _angle(up, np.array([0, 0, 1.0]))
    hips = P("hip_L") - P("hip_R")
    shs = P("shoulder_L") - P("shoulder_R")
    a_h = np.arctan2(hips[:, 1], hips[:, 0])
    a_s = np.arctan2(shs[:, 1], shs[:, 0])
    out["trunk_turn"] = np.degrees((a_s - a_h + np.pi) % (2 * np.pi) - np.pi)
    hy = hips / np.linalg.norm(hips, axis=-1, keepdims=True)
    out["trunk_side"] = np.degrees(np.arcsin(np.clip(np.sum(up * hy, -1) / np.linalg.norm(up, axis=-1), -1, 1)))
    return out


def rom(a, lo=2.5, hi=97.5):
    """Range of motion of one angle: the spread between its 2.5th and 97.5th percentiles, so a
    single glitch does not set it."""
    a = a[np.isfinite(a)]
    if len(a) < 5:
        return np.nan
    return float(np.percentile(a, hi) - np.percentile(a, lo))


def roms(ang):
    return {k: rom(v) for k, v in ang.items()}


def rmse(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2))) if ok.any() else np.nan


def upright(points, names, max_lean=15):
    """Frames where the trunk is within max_lean degrees of vertical."""
    return angles(points, names)["trunk_lean"] < max_lean
