"""A recorded session: build the twin, follow the movement, estimate the effort, save it all.

    uv run movesim twin fit --landmarks cam1.npz cam2.npz --calibration calib.toml \
        --height 1.72 --mass 64 -o out/twin/maria-before
    uv run movesim twin cmu path/to/clip.glb -o out/twin/cmu-93     # the same from motion capture
    uv run movesim twin compare out/twin/maria-before out/twin/maria-after

A session folder holds twin.xml (the fitted body), body.json, session.npz (points and poses),
summary.json (ranges of motion, effort, fit quality), and a recording for the web player in
web/lessons/test-twin-<name>/ (hidden from the menu; open player.html?lesson=test-twin-<name>).
"""

import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.signal import find_peaks

from movesim.sim import ROOT
from movesim.twin import metrics as M, personalize as P, pipeline as PL
from movesim.twin.dynamics import InverseDynamics

WEB_LESSONS = ROOT / "web" / "lessons"
PLAYER_FPS = 30


def build_session(X, ok, names, fps, source, mass, height=None, title=""):
    """Everything from smoothed 3D points: twin, motion, effort, summary."""
    body, spec, model = PL.calibrate(X, ok, names, source, mass=mass, height=height)
    s = PL.follow(model, body, X, ok, names, fps)
    dyn = InverseDynamics(model).run(s.qpos, fps)
    summary = summarize(s, dyn, model, title)
    if height:
        summary["stated_height_m"] = height
        twin_h = summary["twin_height_m"]
        if abs(twin_h - height) / height > 0.04:
            summary["warnings"].append(
                f"The twin comes out {twin_h:.2f} m tall but the person is {height:.2f} m: check the "
                "calibration (scale) and that the whole body was in view.")
    return body, spec, model, s, dyn, summary


def squats(model, s, dyn):
    """Each way up from a squat: rise of the centre of mass, the work it took, and their ratio
    (1 = only lifting the body; more = effort spent elsewhere)."""
    d = mujoco.MjData(model)
    com = []
    for q in s.qpos:
        d.qpos[:] = q
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        com.append(d.subtree_com[1][2])
    com = np.array(com)
    lows, _ = find_peaks(-com, prominence=0.2)
    highs, _ = find_peaks(com, prominence=0.05)
    reps = []
    for lo in lows:
        hi = highs[highs > lo]
        if not len(hi):
            continue
        fr = slice(lo, hi[0] + 1)
        rise = com[hi[0]] - com[lo]
        if rise < 0.2 or (hi[0] - lo) / s.fps < 0.6 or dyn.flight()[fr].mean() > 0.2:
            continue  # a jump, not a squat
        work = dyn.positive_work(fr)
        lift = dyn.mass * 9.81 * rise
        reps.append({"t": round(lo / s.fps, 2), "rise_m": round(float(rise), 3), "lift_J": round(lift, 1),
                     "work_J": round(sum(work.values()), 1), "cost_index": round(sum(work.values()) / lift, 3),
                     "work_share": {k: round(v / sum(work.values()), 3) for k, v in work.items()}})
    return reps


def summarize(s, dyn, model, title=""):
    ang = s.angles()
    work = dyn.positive_work()
    seconds = len(s.qpos) / s.fps
    return {
        "title": title,
        "seconds": round(seconds, 2),
        "lengths_cm": {k: round(100 * v, 1) for k, v in s.body.lengths.items()},
        "twin_height_m": round(P.model_height(model), 3),
        "mass_kg": round(float(model.body_subtreemass[1]), 1),
        "fit_residual_mm": round(float(np.nanmedian(s.fit_error) * 1000), 1),
        "rom_deg": {k: round(v, 1) for k, v in M.roms(ang).items()},
        "work_J": {k: round(v, 1) for k, v in work.items()},
        "work_per_minute_J": round(sum(work.values()) / seconds * 60, 1),
        "squats": squats(model, s, dyn),
        "warnings": [],
    }


def save(out_dir, name, spec, body, s, X, ok, summary):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    P.save(spec, body, out)
    np.savez_compressed(out / "session.npz", points=X, valid=ok, names=np.array(s.names), qpos=s.qpos,
                        twin_points=s.points, fps=s.fps)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    web = write_recording(s, spec, name, summary["title"] or name)
    return out, web


def write_recording(s, spec, name, title):
    """The twin's motion for the web player (as movesim lessons are recorded)."""
    from movesim.bones import MESH_BODIES

    model, d = s.model, mujoco.MjData(s.model)
    ids = [model.body(b).id for b in MESH_BODIES]
    step = max(1, int(round(s.fps / PLAYER_FPS)))
    frames = []
    for q in s.qpos[::step]:
        d.qpos[:] = q
        mujoco.mj_kinematics(model, d)
        frames.append(np.concatenate([d.xpos[ids], d.xquat[ids]], axis=1))
    frames = np.asarray(frames, np.float32)
    # the player's floor is z = 0: stand the twin on it (the ankle sits this high over the sole)
    P.standing_pose(model, d)
    soles = [g for g in range(model.ngeom) if model.geom(g).name.startswith(("heel_", "met1_", "met5_"))]
    ankle_up = d.body("foot_L").xpos[2] - min(d.geom_xpos[g][2] - model.geom_size[g][0] for g in soles)
    feet = [MESH_BODIES.index("foot_L"), MESH_BODIES.index("foot_R")]
    frames[..., 2] -= np.nanmedian(frames[:, feet, 2].min(1)) - ankle_up
    # and in the middle of the player's floor
    frames[..., :2] -= np.nanmedian(frames[:, MESH_BODIES.index("pelvis"), :2], axis=0)
    scales = {m.name: [round(float(x), 4) for x in m.scale] for m in spec.meshes if not np.allclose(m.scale, 1)}
    fps = s.fps / step
    meta = {"title": title, "start": "standing", "fps": fps, "frames": len(frames), "bodies": list(MESH_BODIES),
            "handles": [], "captions": [], "props": [], "seconds": round(len(frames) / fps, 2),
            "scales": scales}
    out = WEB_LESSONS / f"test-twin-{name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "motion.bin").write_bytes(frames.tobytes())
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return out


# ------------------------------------------------------------------ comparing two sessions

def default_sdc():
    """Smallest detectable change per angle (deg), from the evaluation if it has run."""
    path = ROOT / "out" / "twin" / "eval" / "results.json"
    if path.exists():
        res = json.loads(path.read_text())["cmu"]
        ba = [r["before_after"] for r in res if "before_after" in r]
        if len(ba) >= 5:
            return {k: float(1.96 * np.nanstd([b["measured"]["after_b"][k] - b["measured"]["after_a"][k] for b in ba]))
                    for k in M.ANGLES}
    return {k: 10.0 for k in M.ANGLES}


# The largest difference in the squat effort index between two filmings of the same squats
# (docs/twin-evaluation.md, section 4).
EFFORT_RETEST = 0.20

NICE = {"knee_L": "left knee bend", "knee_R": "right knee bend", "hip_L": "left hip bend",
        "hip_R": "right hip bend", "shoulder_L": "left arm raise", "shoulder_R": "right arm raise",
        "elbow_L": "left elbow bend", "elbow_R": "right elbow bend", "trunk_lean": "bending forward",
        "trunk_turn": "turning the trunk", "trunk_side": "bending sideways"}


def compare(before_dir, after_dir):
    a = json.loads((Path(before_dir) / "summary.json").read_text())
    b = json.loads((Path(after_dir) / "summary.json").read_text())
    sdc = default_sdc()
    L = [f"# Before and after\n", f"*{a.get('title') or before_dir}* → *{b.get('title') or after_dir}*\n",
         "Range of motion in each recording (degrees). A change counts only if it is larger than what "
         "filming the same movement twice gives (the last column, from docs/twin-evaluation.md).\n",
         "| movement | before | after | change | counts if more than | |", "|---|---|---|---|---|---|"]
    for k in M.ANGLES:
        x, y = a["rom_deg"].get(k), b["rom_deg"].get(k)
        if x is None or y is None:
            continue
        d = y - x
        verdict = ("more range" if d > 0 else "less range") if abs(d) > sdc[k] else "no clear change"
        L.append(f"| {NICE[k]} | {x:.0f} | {y:.0f} | {d:+.0f} | {sdc[k]:.0f} | {verdict} |")
    for label, s in (("before", a), ("after", b)):
        if s["squats"]:
            ci = np.median([r["cost_index"] for r in s["squats"]])
            share = {}
            for r in s["squats"]:
                per = {}
                for g, v in r["work_share"].items():  # both sides together
                    per[g.split("_")[0]] = per.get(g.split("_")[0], 0) + v
                for g, v in per.items():
                    share.setdefault(g, []).append(v)
            top = sorted(((np.median(v), g) for g, v in share.items()), reverse=True)[:3]
            L.append(f"\nSquats {label}: {len(s['squats'])}, effort index {ci:.2f} (joint work over the work of "
                     f"lifting the body; lower is more economical), most work at "
                     + ", ".join(f"{g} {100 * v:.0f} %" for v, g in top) + ".")
    if a["squats"] and b["squats"]:
        ca = np.median([r["cost_index"] for r in a["squats"]])
        cb = np.median([r["cost_index"] for r in b["squats"]])
        d = (cb - ca) / ca
        L.append(f"\nEffort index {d * 100:+.0f} %: " + ("a real change" if abs(d) > EFFORT_RETEST else
                 "within what filming the same squats twice gives") + f" (up to {EFFORT_RETEST * 100:.0f} % in the evaluation).")
    L.append("\nThe effort is an estimate from the twin's physics (no force plates, no muscle "
             "co-contraction), and video noise inflates it: compare a person with themselves, in the same "
             "setup, not with others.")
    return "\n".join(L) + "\n"
