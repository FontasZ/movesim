"""Follow a person's 3D points with the twin: inverse kinematics with passive tissue.

A camera sees about fifteen points; the twin has over a hundred joints (every vertebra, the
shoulder girdle, the foot). The points fix the limbs; how a bend shares itself among the
vertebrae, how far the shoulder blade comes along, is left to the body: each frame the twin
takes the pose that reaches the points while bending its joints as little as their tissue
stiffness asks, a quasi-static version of movesim's "physics decides where the rest goes".

Per frame, damped Gauss-Newton on

    sum_k w_k |site_k(q) - p_k|^2  +  sum_i lam_i (q_i - rest_i)^2,

with lam_i proportional to joint i's passive stiffness near rest, starting from the previous
frame, joint limits respected.
"""

import mujoco
import numpy as np

from movesim.ligaments import Ligaments
from movesim.twin.landmarks import landmarks
from movesim.twin.personalize import landmark_names

# Regularisation of a joint of median stiffness, in m^2 per rad^2: bending such a joint 0.1 rad
# away from rest costs as much as missing a point by 0.3 mm. The points lead; the tissue shares
# out what the points leave open.
REG = 1e-5


def joint_stiffness(model):
    """Passive stiffness near rest for each dof (N·m/rad): joint springs plus the tissue slope."""
    k = np.zeros(model.nv)
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            k[model.jnt_dofadr[j]] = model.jnt_stiffness[j]
    lig = Ligaments(model)
    eps = np.radians(2)
    for i, (qa, da) in enumerate(zip(lig.qadr, lig.dadr)):
        q = lig.rest.copy()
        q[i] += eps
        k[da] += abs(lig.torque(q)[i]) / eps
    return k


class Tracker:
    def __init__(self, model, source, point_names):
        self.model = model
        self.data = mujoco.MjData(model)
        self.lm = landmarks(source)
        names = landmark_names(model)
        self.names = [n for n in point_names if n in names]
        self.col = [point_names.index(n) for n in self.names]  # columns of the input array
        self.sites = [model.site(f"lm_{n}").id for n in self.names]
        self.w = np.array([self.lm[n].weight for n in self.names])
        k = joint_stiffness(model)
        hinge = k > 0
        lam = np.zeros(model.nv)
        lam[hinge] = REG * k[hinge] / np.median(k[hinge])
        # joints without any spring (rare) still get a little
        lam[6:][lam[6:] == 0] = REG * 0.1
        self.lam = lam
        self.rest = model.qpos_spring.copy()
        hinges = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
        self.h_q = model.jnt_qposadr[hinges]
        self.h_d = model.jnt_dofadr[hinges]
        self.lo, self.hi = model.jnt_range[hinges].T
        self.jac = np.zeros((3, model.nv))

    def _residual(self, p, ok):
        d = self.data
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        rows, res = [], []
        for k, (sid, w) in enumerate(zip(self.sites, self.w)):
            if not ok[k]:
                continue
            mujoco.mj_jacSite(self.model, d, self.jac, None, sid)
            sw = np.sqrt(w)
            rows.append(sw * self.jac.copy())
            res.append(sw * (p[k] - d.site_xpos[sid]))
        return np.vstack(rows), np.concatenate(res)

    def _cost(self, p, ok):
        d = self.data
        mujoco.mj_kinematics(self.model, d)
        e = (p[ok] - d.site_xpos[np.array(self.sites)[ok]]) * np.sqrt(self.w[ok])[:, None]
        dq = np.zeros(self.model.nv)
        mujoco.mj_differentiatePos(self.model, dq, 1.0, self.rest, d.qpos)
        dq[:6] = 0
        return float(np.sum(e**2) + np.sum(self.lam * dq**2))

    def init_pose(self, p, ok):
        """Pelvis placed and turned from the hips and shoulders; all joints at rest."""
        d = self.data
        d.qpos[:] = self.rest
        i = {n: k for k, n in enumerate(self.names)}
        hl, hr = p[i["hip_L"]], p[i["hip_R"]]
        sh = 0.5 * (p[i["shoulder_L"]] + p[i["shoulder_R"]])
        y = hl - hr
        y /= np.linalg.norm(y)
        z = sh - 0.5 * (hl + hr)
        z -= y * (z @ y)
        z /= np.linalg.norm(z)
        x = np.cross(y, z)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).flatten())
        d.qpos[3:7] = q
        d.qpos[:3] = 0
        mujoco.mj_kinematics(self.model, d)
        mid_model = 0.5 * (d.site(f"lm_hip_L").xpos + d.site(f"lm_hip_R").xpos)
        d.qpos[:3] = 0.5 * (hl + hr) - mid_model

    def solve(self, p, ok, iters=10):
        d, m = self.data, self.model
        mu = 1e-6
        cost = self._cost(p, ok)
        for _ in range(iters):
            J, r = self._residual(p, ok)
            dq_rest = np.zeros(m.nv)
            mujoco.mj_differentiatePos(m, dq_rest, 1.0, self.rest, d.qpos)
            dq_rest[:6] = 0
            H = J.T @ J + np.diag(self.lam)
            g = J.T @ r - self.lam * dq_rest
            q0 = d.qpos.copy()
            while True:
                step = np.linalg.solve(H + mu * np.eye(m.nv), g)
                d.qpos[:] = q0
                mujoco.mj_integratePos(m, d.qpos, step, 1.0)
                d.qpos[self.h_q] = np.clip(d.qpos[self.h_q], self.lo, self.hi)
                new = self._cost(p, ok)
                if new <= cost or mu > 1e2:
                    break
                mu *= 10
            mu = max(mu / 10, 1e-9)
            if cost - new < 1e-10:
                cost = new
                break
            cost = new
        return cost

    def run(self, points, valid=None, iters=10, first_iters=60):
        """Joint angles [frames, nq] following points [frames, n, 3] (columns as point_names)."""
        P = points[:, self.col]
        V = np.ones(P.shape[:2], bool) if valid is None else valid[:, self.col]
        V &= np.isfinite(P).all(-1)
        qs, errs = [], []
        # a frame needs most points (both hips and shoulders to place the pelvis at the start);
        # where the person is out of view the twin keeps its last pose
        enough = V.sum(1) >= max(6, len(self.names) // 2)
        need = [self.names.index(n) for n in ("hip_L", "hip_R", "shoulder_L", "shoulder_R")]
        start = np.flatnonzero(enough & V[:, need].all(1))
        if not len(start):
            raise ValueError("the person is never fully in view")
        started = False
        for f in range(len(P)):
            if not started and f >= start[0]:
                self.init_pose(P[f], V[f])
                self.solve(P[f], V[f], first_iters)
                started = True
            elif started and enough[f]:
                self.solve(P[f], V[f], iters)
            elif not started:
                self.data.qpos[:] = self.rest  # filled in below
            if not started:
                qs.append(None)
                errs.append(np.full(len(self.names), np.nan))
                continue
            mujoco.mj_kinematics(self.model, self.data)
            e = np.linalg.norm(P[f] - self.data.site_xpos[self.sites], axis=1)
            errs.append(np.where(V[f] & enough[f], e, np.nan))
            qs.append(self.data.qpos.copy())
        first = next(q for q in qs if q is not None)
        qs = [first if q is None else q for q in qs]
        return np.array(qs), np.array(errs)

    def sites_at(self, qs):
        """Landmark positions [frames, n, 3] of the twin at these poses."""
        out = np.empty((len(qs), len(self.sites), 3))
        for f, q in enumerate(qs):
            self.data.qpos[:] = q
            mujoco.mj_kinematics(self.model, self.data)
            out[f] = self.data.site_xpos[self.sites]
        return out
