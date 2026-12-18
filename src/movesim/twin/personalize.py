"""Fit the reference body to one person: segment lengths, height and weight.

The reference body (model/skeleton.xml, about 1.76 m and 70 kg) is rescaled segment by
segment. Each segment's bone, flesh, mass carriers, sites and the joint of the next segment
are stretched along the segment; the trunk and the neck scale as a whole, and the pelvis and
the shoulders also in width. The scale factors are found by measuring the scaled model with the
same landmarks the person was measured with and correcting, a few rounds, so that couplings
(a longer trunk also moves the shoulders) come out right.

Masses keep de Leva's proportions and add up to the person's weight.

The twin stands: the joint springs that hold the reference body in hook lying (hip and knee
bent) rest here at standing instead, and the guide hands and props are removed.
"""

import json
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from movesim.sim import MODEL_PATH
from movesim.twin.landmarks import SEGMENTS, SIDES, landmarks

REFERENCE_MASS = 70.0

# Springs that rest at a lying pose in the reference body; the twin's rest is standing.
STANDING_REST_DEG = {"hip_flex": 0.0, "knee": 5.0, "ankle": 0.0}

SPINE = [f"L{i}" for i in range(5, 0, -1)] + [f"T{i}" for i in range(12, 0, -1)]
NECK = [f"C{i}" for i in range(7, 0, -1)] + ["skull"]

# Extra segments for the foot and the neck, measured between landmarks that every source has.
EXTRA_SEGMENTS = {"foot": ("ankle_{s}", "toe_{s}"), "neck": ("mid_shoulder", "head")}

# The lengths that drive each scale factor.
FACTORS = ("thigh", "shank", "foot", "upper_arm", "forearm", "pelvis_width", "shoulder_width",
           "trunk", "neck")


@dataclass
class Body:
    """What the twin is fitted to. Lengths in m, by segment (paired ones averaged)."""
    lengths: dict
    height: float | None = None
    mass: float = REFERENCE_MASS
    source: str = "joint_centres"
    factors: dict = field(default_factory=dict)  # filled in by fit()

    def to_json(self):
        return json.dumps({"lengths": self.lengths, "height": self.height, "mass": self.mass,
                           "source": self.source, "factors": self.factors}, indent=2)


# ------------------------------------------------------------------ the spec

def base_spec():
    """The reference body without the guide hands, props and lying keyframes, standing rest."""
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    for key in list(spec.keys):
        spec.delete(key)
    for tendon in list(spec.tendons):
        spec.delete(tendon)
    for body in list(spec.worldbody.bodies):
        if body.name != "pelvis":
            spec.delete(body)
    for joint in spec.joints:
        for prefix, deg in STANDING_REST_DEG.items():
            if joint.name.startswith(prefix + "_"):
                joint.springref = deg  # spec in degrees (compiler angle="degree")
    return spec


def add_landmark_sites(spec, source):
    for name, lm in landmarks(source).items():
        spec.body(lm.body).add_site(name=f"lm_{name}", pos=list(lm.pos), size=[0.012],
                                    rgba=[0.9, 0.3, 0.2, 1], group=2)


def _scale_body(spec, body, s):
    """Stretch everything fixed in this body's frame by s = (sx, sy, sz)."""
    s = np.asarray(s, float)
    iso = float(np.cbrt(np.prod(s)))
    for g in body.geoms:
        g.pos = g.pos * s
        if not np.isnan(g.fromto[0]):
            g.fromto = g.fromto * np.tile(s, 2)
        rotated = not (np.allclose(g.quat, [1, 0, 0, 0]) and np.allclose(np.nan_to_num(g.alt.euler), 0))
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            # set, not multiply: a mesh can serve two geoms of a body (bone and rib cage)
            spec.mesh(g.meshname).scale = s
        elif g.type in (mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_BOX):
            g.size = g.size * (iso if rotated else s)
        elif g.type == mujoco.mjtGeom.mjGEOM_SPHERE:
            g.size = g.size * iso
        elif g.type in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
            radial = np.sqrt(s[0] * s[1]) if np.isnan(g.fromto[0]) else iso
            g.size = np.array([g.size[0] * radial, g.size[1] * (s[2] if not rotated else iso), g.size[2]])
    for site in body.sites:
        site.pos = site.pos * s
    for j in body.joints:
        j.pos = j.pos * s
    for child in body.bodies:
        child.pos = child.pos * s


def build(factors, source, mass=REFERENCE_MASS):
    """The scaled spec for these factors (1 = reference)."""
    f = {k: factors.get(k, 1.0) for k in FACTORS}
    spec = base_spec()
    add_landmark_sites(spec, source)
    t = f["trunk"]
    _scale_body(spec, spec.body("pelvis"), (t, t * f["pelvis_width"], t))
    for name in SPINE:
        _scale_body(spec, spec.body(name), (t, t, t))
    for name in NECK:
        _scale_body(spec, spec.body(name), (f["neck"],) * 3)
    for s in SIDES:
        _scale_body(spec, spec.body(f"thigh_{s}"), (1, 1, f["thigh"]))
        _scale_body(spec, spec.body(f"shin_{s}"), (1, 1, f["shank"]))
        _scale_body(spec, spec.body(f"foot_{s}"), (f["foot"],) * 3)
        _scale_body(spec, spec.body(f"toes_{s}"), (f["foot"],) * 3)
        _scale_body(spec, spec.body(f"clavicle_{s}"), (t, t * f["shoulder_width"], t))
        _scale_body(spec, spec.body(f"scapula_{s}"), (t, t, t))
        _scale_body(spec, spec.body(f"humerus_{s}"), (1, 1, f["upper_arm"]))
        _scale_body(spec, spec.body(f"forearm_{s}"), (1, 1, f["forearm"]))
        _scale_body(spec, spec.body(f"hand_{s}"), (f["forearm"],) * 3)
    ratio = mass / REFERENCE_MASS  # de Leva's proportions kept
    for g in spec.geoms:
        if not np.isnan(g.mass) and g.mass > 0:
            g.mass = g.mass * ratio
    return spec


def compile_spec(spec):
    """Compile with no passive-force hook set: a hook left from another model must not run on
    this one (MuJoCo calls it while compiling)."""
    mujoco.set_mjcb_passive(None)
    return spec.compile()


# ------------------------------------------------------------------ measuring the model

def standing_pose(model, data):
    """All joints at zero (standing, arms by the sides), pelvis upright at the origin."""
    mujoco.mj_resetData(model, data)
    data.qpos[:3] = [0, 0, 1.0]
    data.qpos[3:7] = [1, 0, 0, 0]
    mujoco.mj_kinematics(model, data)


def landmark_names(model):
    return [model.site(i).name[3:] for i in range(model.nsite) if model.site(i).name.startswith("lm_")]


def landmark_positions(model, data, names):
    return np.array([data.site(f"lm_{n}").xpos for n in names])


def all_segments():
    return {**SEGMENTS, **EXTRA_SEGMENTS}


def lengths_from_points(points, names, valid=None, average_sides=True):
    """Segment lengths [frames] from points [frames, n, 3], with the mid points derived."""
    idx = {n: i for i, n in enumerate(names)}
    pts = {n: points[:, i] for n, i in idx.items()}
    ok = {n: (valid[:, i] if valid is not None else np.ones(len(points), bool)) for n, i in idx.items()}

    def mid(a, b, out):
        if a in pts and b in pts:
            pts[out] = 0.5 * (pts[a] + pts[b])
            ok[out] = ok[a] & ok[b]
    mid("hip_L", "hip_R", "mid_hip")
    mid("shoulder_L", "shoulder_R", "mid_shoulder")
    if "head" not in pts:
        mid("ear_L", "ear_R", "head")
    out = {}
    for seg, (a, b) in all_segments().items():
        per_side = []
        for s in (SIDES if "{s}" in a else ("",)):
            pa, pb = a.format(s=s), b.format(s=s)
            if pa in pts and pb in pts:
                d = np.linalg.norm(pts[pa] - pts[pb], axis=-1)
                per_side.append(np.where(ok[pa] & ok[pb], d, np.nan))
                if s and not average_sides:
                    out[f"{seg}_{s}"] = per_side[-1]
        if per_side and (average_sides or len(per_side) == 1):
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[seg] = np.nanmean(np.stack(per_side), axis=0) if len(per_side) > 1 else per_side[0]
    return out


def model_lengths(model, data=None):
    data = data or mujoco.MjData(model)
    standing_pose(model, data)
    names = landmark_names(model)
    pts = landmark_positions(model, data, names)[None]
    return {k: float(v[0]) for k, v in lengths_from_points(pts, names).items()}


def model_height(model, data=None):
    """Standing height: from the soles to the top of the skull."""
    data = data or mujoco.MjData(model)
    standing_pose(model, data)
    soles = [g for g in range(model.ngeom) if model.geom(g).name.startswith(("heel_", "met1_", "met5_"))]
    lo = min(data.geom_xpos[g][2] - model.geom_size[g][0] for g in soles)
    skull = model.body("skull").id
    hi = max(data.geom_xpos[g][2] + model.geom_size[g][2] for g in range(model.ngeom)
             if model.geom_bodyid[g] == skull and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_ELLIPSOID)
    return hi - lo


# ------------------------------------------------------------------ fitting

def fit(body, rounds=5, verbose=False):
    """Scale factors that make the model's landmark lengths match the person's. Returns the
    compiled model; body.factors is filled in."""
    factors = {k: 1.0 for k in FACTORS}
    for r in range(rounds):
        spec = build(factors, body.source, body.mass)
        model = compile_spec(spec)
        current = model_lengths(model)
        worst = 0.0
        for k in FACTORS:
            if k in body.lengths and k in current and np.isfinite(body.lengths[k]):
                ratio = body.lengths[k] / current[k]
                factors[k] *= ratio
                worst = max(worst, abs(ratio - 1))
        if verbose:
            print(f"round {r}: largest correction {worst * 100:.2f} %")
        if worst < 1e-4:
            break
    spec = build(factors, body.source, body.mass)
    body.factors = {k: round(v, 4) for k, v in factors.items()}
    return spec, compile_spec(spec)


def save(spec, body, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # the bone meshes stay in the reference model's folder (their file names are model/-relative);
    # a relative path keeps the twin working wherever the repository is
    absolute = str(MODEL_PATH.parent)
    spec.meshdir = absolute
    xml = spec.to_xml().replace(f'meshdir="{absolute}"',
                                f'meshdir="{os.path.relpath(MODEL_PATH.parent, out_dir.resolve())}"', 1)
    (out_dir / "twin.xml").write_text(xml)
    (out_dir / "body.json").write_text(body.to_json())
    return out_dir / "twin.xml"


def load_twin(xml_path):
    """A saved twin with its passive tissue (ligaments) switched on."""
    from movesim import ligaments

    mujoco.set_mjcb_passive(None)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    ligaments.install(model)
    return model


def estimate_lengths(points, names, valid=None, upright=None):
    """A person's segment lengths from a recording: the median over the frames where both ends
    are seen. The trunk and neck lengths change as the spine bends, so for them only upright
    frames count (when given)."""
    per_frame = lengths_from_points(points, names, valid)
    out = {}
    for k, d in per_frame.items():
        if k in ("trunk", "neck") and upright is not None and upright.sum() > 10:
            d = np.where(upright, d, np.nan)
        out[k] = float(np.nanmedian(d)) if np.isfinite(d).any() else float("nan")
    return out, per_frame
