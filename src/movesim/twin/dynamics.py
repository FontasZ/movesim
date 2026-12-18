"""What a movement asks of the muscles: joint moments and mechanical work, estimated.

Inverse dynamics on the twin: from its motion (poses, smoothed velocities and accelerations)
MuJoCo gives the generalized forces that motion needs, after gravity, inertia and the twin's
passive tissue have had their say. What the root (the pelvis floating in space) would need is
in reality carried by the floor; it is shared out over the parts of the soles that touch the
floor (the smallest forces that do it), and what is left on each joint is what its muscles
must supply.

Mechanical work: the sum over joints and frames of the positive power (moment × angular
velocity). This is an estimate with known gaps: no force plates (the share between the feet is
a guess when both stand), no co-contraction (muscles pulling against each other cost energy
but no net moment), no muscle efficiency. It compares well within one person (the same
movement before and after), not across people or against calories.
"""

import copy

import mujoco
import numpy as np
from scipy.signal import butter, filtfilt

GROUPS = {"hips": ("hip_",), "knees": ("knee_", "tibia_rot_"), "ankles": ("ankle_", "subtalar_", "toes_"),
          "spine": ("L", "T"), "neck": ("C",), "shoulders": ("sc_", "ac_", "shoulder_"),
          "arms": ("elbow_", "pronation_", "wrist_")}

SOLE_POINTS = ("heel", "met1", "met5", "bigtoe", "smalltoes")


def _lowpass(x, fps, cutoff):
    b, a = butter(2, cutoff / (fps / 2))
    return filtfilt(b, a, x, axis=0)


def derivatives(model, qs, fps, cutoff=6.0):
    """Velocities and accelerations [frames, nv] of a pose sequence, low-passed."""
    F = len(qs)
    dt = 1 / fps
    v = np.zeros((F, model.nv))
    for f in range(F):
        a, b = max(f - 1, 0), min(f + 1, F - 1)
        mujoco.mj_differentiatePos(model, v[f], (b - a) * dt, qs[a], qs[b])
    v = _lowpass(v, fps, cutoff)
    acc = np.gradient(v, dt, axis=0)
    acc = _lowpass(acc, fps, cutoff)
    return v, acc


def joint_group(name):
    for g, prefixes in GROUPS.items():
        if name.startswith(prefixes) and not (g == "spine" and not name[1:2].isdigit()) \
                and not (g == "neck" and not name[1:2].isdigit()):
            return g
    return None


class InverseDynamics:
    def __init__(self, model):
        # The limbs' linear joint springs hold the reference body in its lying positions; as
        # passive tissue they are far too stiff (60 N·m/rad at the hip would give back more than
        # the whole lift on the way up from a squat). Here the limbs keep only the end-of-range
        # tissue (movesim.ligaments); the spine keeps its in-vivo stiffness.
        model = copy.deepcopy(model)
        for j in range(model.njnt):
            name = model.joint(j).name
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and not (name[0] in "LTC" and name[1:2].isdigit()):
                model.jnt_stiffness[j] = 0.0
        self.model = model
        self.data = mujoco.MjData(model)
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
        self.soles = [g for g in range(model.ngeom)
                      if model.geom(g).name.startswith(SOLE_POINTS)]
        self.names = [""] * model.nv
        for j in range(model.njnt):
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                self.names[model.jnt_dofadr[j]] = model.joint(j).name
        self.jac = np.zeros((3, model.nv))

    def sole_points(self, q):
        d = self.data
        d.qpos[:] = q
        mujoco.mj_kinematics(self.model, d)
        return np.array([d.geom_xpos[g] - [0, 0, self.model.geom_size[g][0]] for g in self.soles])

    def run(self, qs, fps, **kw):
        """Joint moments over a pose sequence, with the twin's passive tissue switched on."""
        from movesim import ligaments

        ligaments.install(self.model)
        try:
            return self._run(qs, fps, **kw)
        finally:
            mujoco.set_mjcb_passive(None)

    def _run(self, qs, fps, floor=None, contact_height=0.03, flight_height=0.15, cutoff=3.0):
        m, d = self.model, self.data
        v, a = derivatives(m, qs, fps, cutoff)
        soles = np.array([self.sole_points(q) for q in qs])  # [F, k, 3]
        # The floor: where the lowest point of the feet usually is (someone mostly stands);
        # robust to the noise that pushes single points below it. In each frame the parts of the
        # soles within contact_height of the lowest one carry the body, unless even the lowest is
        # well off the floor (a jump). Relative heights hold up where video noise shifts a foot
        # up or down by a few centimetres.
        floor = np.nanmedian(soles[..., 2].min(1)) if floor is None else floor
        low = soles[..., 2].min(1, keepdims=True)
        touching = (soles[..., 2] < low + contact_height) & (low < floor + flight_height)
        tau = np.zeros((len(qs), m.nv))
        residual = np.zeros((len(qs), 6))
        grf = np.zeros((len(qs), 3))
        for f, q in enumerate(qs):
            d.qpos[:], d.qvel[:], d.qacc[:] = q, v[f], a[f]
            mujoco.mj_inverse(m, d)
            gen = d.qfrc_inverse.copy()
            pts = np.flatnonzero(touching[f])
            if len(pts):
                mujoco.mj_comPos(m, d)
                Js = []
                for k in pts:
                    mujoco.mj_jac(m, d, self.jac, None, soles[f, k], m.geom_bodyid[self.soles[k]])
                    Js.append(self.jac.copy())
                J = np.vstack(Js)                       # [3k, nv]
                A = J[:, :6].T                          # root rows: sum J^T F = gen[:6]
                F_ = np.linalg.lstsq(A, gen[:6], rcond=None)[0]
                gen = gen - J.T @ F_
                grf[f] = F_.reshape(-1, 3).sum(0)
            residual[f] = gen[:6]
            tau[f] = gen
        return Result(tau, v, residual, grf, touching, self.names, fps, float(m.body_subtreemass[1]))


class Result:
    def __init__(self, tau, v, residual, grf, touching, names, fps, mass):
        self.tau, self.v, self.residual, self.grf = tau, v, residual, grf
        self.touching, self.names, self.fps, self.mass = touching, names, fps, mass

    def power(self):
        p = self.tau * self.v
        p[:, :6] = 0
        return p

    def group_power(self):
        """Power by joint group (W) [frames]: the joints of a group (a hip's three axes, the
        spine's levels) add up before positive and negative are told apart, so noise that
        one level gives and the next takes back does not count as work twice."""
        p = self.power()
        out = {}
        for i, n in enumerate(self.names):
            g = joint_group(n) if n else None
            if g:
                side = n[-1] if n[-2:] in ("_L", "_R") else ""
                key = f"{g}_{side}" if side and g not in ("spine", "neck") else g
                out[key] = out.get(key, 0.0) + p[:, i]
        return out

    def positive_work(self, frames=slice(None)):
        """Positive mechanical work by joint group (J) over these frames."""
        return {k: float(np.clip(v[frames], 0, None).sum() / self.fps) for k, v in self.group_power().items()}

    def total_positive_work(self, frames=slice(None)):
        return float(sum(self.positive_work(frames).values()))

    def flight(self):
        """Frames with no foot on the floor (the floor share can't be estimated there)."""
        return ~self.touching.any(1)
