"""The points a camera sees on a person, and where each one sits on the model.

Every pose detector marks a slightly different place for the "same" point. Joint centres from
marker motion capture (as in the CMU database) sit inside the joint; a video detector's hip
point is higher and wider than the hip joint, and its "head" is the ears. So each source gets
its own placement on the model (`SOURCES`), and the twin is fitted to the points that source
actually marks.

Body frame of every segment (as if standing): x forward, y the person's left, z up.
"""

from dataclasses import dataclass

import numpy as np

SIDES = ("L", "R")


@dataclass(frozen=True)
class Landmark:
    body: str                      # model body the point is fixed to ({s} = side)
    pos: tuple = (0.0, 0.0, 0.0)   # position in that body's frame, left side; y is mirrored for R
    weight: float = 1.0            # how much the fit trusts this point


# Joint centres, as motion capture reconstructs them (and as the CMU skeleton's joints are).
JOINT_CENTRES = {
    "hip_{s}": Landmark("thigh_{s}"),
    "knee_{s}": Landmark("shin_{s}"),
    "ankle_{s}": Landmark("foot_{s}"),
    "toe_{s}": Landmark("toes_{s}"),            # ball of the foot (first joint of the toes)
    "shoulder_{s}": Landmark("humerus_{s}"),
    "elbow_{s}": Landmark("forearm_{s}"),
    "wrist_{s}": Landmark("hand_{s}"),
    "head": Landmark("skull", weight=0.5),      # top of the neck (skull on the atlas)
}

# A video detector (MediaPipe Pose, COCO-style keypoints). Its hip point lies on the outside of
# the hip, a few centimetres outward and a little above the joint centre; it marks the ears, not
# the joint between head and neck; its foot points are the heel and the tip of the big toe.
# The offsets are rounded anatomy (greater trochanter vs hip joint centre: ~3 cm lateral, the
# ear canal ~3 cm above and 1 cm in front of the atlanto-occipital joint), so the fit gives these
# points less weight.
VIDEO = {
    "hip_{s}": Landmark("thigh_{s}", (0.0, 0.03, 0.01), weight=0.5),
    "knee_{s}": Landmark("shin_{s}"),
    "ankle_{s}": Landmark("foot_{s}"),
    "heel_{s}": Landmark("foot_{s}", (-0.06, 0.0, -0.06), weight=0.5),
    "toe_{s}": Landmark("toes_{s}", (0.05, -0.01, -0.01), weight=0.5),  # tip of the big toe
    "shoulder_{s}": Landmark("humerus_{s}"),
    "elbow_{s}": Landmark("forearm_{s}"),
    "wrist_{s}": Landmark("hand_{s}"),
    "ear_{s}": Landmark("skull", (0.0, 0.07, 0.03), weight=0.5),
}

SOURCES = {"joint_centres": JOINT_CENTRES, "video": VIDEO}


def expand(table):
    """{name: Landmark} with {s} filled in for both sides, right-side y mirrored."""
    out = {}
    for key, lm in table.items():
        if "{s}" in key:
            for s in SIDES:
                x, y, z = lm.pos
                pos = (x, y if s == "L" else -y, z)
                out[key.format(s=s)] = Landmark(lm.body.format(s=s), pos, lm.weight)
        else:
            out[key] = lm
    return out


def landmarks(source):
    return expand(SOURCES[source])


# Segment lengths that personalise the body: name -> (point a, point b). Paired segments are
# averaged over both sides unless asked otherwise: the left-right difference in healthy adults
# (about 1 cm) is smaller than what video measures reliably.
SEGMENTS = {
    "thigh": ("hip_{s}", "knee_{s}"),
    "shank": ("knee_{s}", "ankle_{s}"),
    "upper_arm": ("shoulder_{s}", "elbow_{s}"),
    "forearm": ("elbow_{s}", "wrist_{s}"),
    "pelvis_width": ("hip_L", "hip_R"),
    "shoulder_width": ("shoulder_L", "shoulder_R"),
    "trunk": ("mid_hip", "mid_shoulder"),
}


def derived(points, names):
    """Add the mid points (mid_hip, mid_shoulder) to an array of points [..., n, 3]."""
    idx = {n: i for i, n in enumerate(names)}
    extra = {
        "mid_hip": 0.5 * (points[..., idx["hip_L"], :] + points[..., idx["hip_R"], :]),
        "mid_shoulder": 0.5 * (points[..., idx["shoulder_L"], :] + points[..., idx["shoulder_R"], :]),
    }
    return extra


def segment_lengths(points, names, valid=None):
    """Per-frame segment lengths from 3D points [frames, n, 3]: {segment(_side): [frames]}."""
    idx = {n: i for i, n in enumerate(names)}
    extra = derived(points, names)

    def get(n):
        return extra[n] if n in extra else points[:, idx[n], :]

    out = {}
    for seg, (a, b) in SEGMENTS.items():
        sides = SIDES if "{s}" in a else ("",)
        for s in sides:
            pa, pb = a.format(s=s), b.format(s=s)
            if (pa not in idx and pa not in extra) or (pb not in idx and pb not in extra):
                continue
            key = f"{seg}_{s}" if s else seg
            d = np.linalg.norm(get(pa) - get(pb), axis=-1)
            if valid is not None:
                ok = np.ones(len(d), bool)
                for p in (pa, pb):
                    for q in (["hip_L", "hip_R"] if p == "mid_hip" else
                              ["shoulder_L", "shoulder_R"] if p == "mid_shoulder" else [p]):
                        ok &= valid[:, idx[q]]
                d = np.where(ok, d, np.nan)
            out[key] = d
    return out
