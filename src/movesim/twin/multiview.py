"""Cameras, 2D detections and triangulation into 3D points.

The protocol uses two phones on tripods, about 3 m from the person and 60° apart. Here are
the pieces to turn their 2D detections into 3D points (`triangulate`, `smooth`), and to
simulate them from a recording with a known answer (`phone_rig`, `detect`): a pinhole camera,
detector noise that drifts from frame to frame, rare gross errors, and a slightly wrong
calibration, all with sizes taken from published comparisons of video pose estimation with
marker motion capture (see docs/twin-evaluation.md).
"""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, filtfilt


@dataclass
class Camera:
    K: np.ndarray        # 3x3 intrinsics (pixels)
    R: np.ndarray        # world -> camera rotation
    t: np.ndarray        # world -> camera translation (m)
    size: tuple = (1920, 1080)

    @property
    def P(self):
        return self.K @ np.hstack([self.R, self.t[:, None]])

    def project(self, X):
        """World points [..., 3] -> pixels [..., 2] and whether each is in view."""
        Xc = X @ self.R.T + self.t
        uv = Xc @ self.K.T
        uv = uv[..., :2] / uv[..., 2:3]
        inside = (Xc[..., 2] > 0.1) & (uv[..., 0] >= 0) & (uv[..., 0] < self.size[0]) \
            & (uv[..., 1] >= 0) & (uv[..., 1] < self.size[1])
        return uv, inside


def look_at(eye, target, up=(0, 0, 1)):
    """World -> camera rotation for a camera at eye looking at target (OpenCV axes: x right,
    y down, z forward)."""
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def phone_rig(center, facing=0.0, distance=3.0, spread=60.0, height=1.0, focal=1400.0,
              size=(1920, 1080)):
    """Two phones in landscape, `distance` m from `center`, `spread` degrees apart, either side of
    the direction the person faces (radians, 0 = +x). focal ~1400 px is a phone's main camera at
    1080p (about 70° across)."""
    K = np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1]])
    cams = []
    for a in (-spread / 2, spread / 2):
        ang = facing + np.radians(a)
        eye = np.array([center[0] + distance * np.cos(ang), center[1] + distance * np.sin(ang), height])
        R = look_at(eye, [center[0], center[1], height])
        cams.append(Camera(K, R, -R @ eye, size))
    return cams


def detect(cams, points, rel_noise=0.01, drift=0.8, outliers=0.01, rng=None):
    """Simulated 2D detections of points [frames, n, 3] in each camera: (uv [cams, frames, n, 2],
    seen [cams, frames, n]). Noise is rel_noise of the person's height in the image, as a random
    walk that drifts (each frame keeps `drift` of the last error), plus a constant offset per
    point and camera (half the size), and a few gross errors."""
    rng = rng or np.random.default_rng(0)
    out, seen = [], []
    F, n = points.shape[:2]
    for cam in cams:
        uv, ok = cam.project(points)
        tall = np.nanmedian(np.ptp(uv[..., 1], axis=1))  # person's height in pixels
        sigma = rel_noise * tall
        e = np.zeros((F, n, 2))
        e[0] = rng.normal(0, sigma, (n, 2))
        shock = sigma * np.sqrt(1 - drift**2)
        for f in range(1, F):
            e[f] = drift * e[f - 1] + rng.normal(0, shock, (n, 2))
        e += rng.normal(0, 0.5 * sigma, (1, n, 2))
        gross = rng.random((F, n)) < outliers
        e[gross] += rng.normal(0, 8 * sigma, (gross.sum(), 2))
        out.append(uv + e)
        seen.append(ok)
    return np.array(out), np.array(seen)


def miscalibrate(cams, rot_deg=0.5, trans_m=0.01, focal_rel=0.01, rng=None):
    """The cameras as a quick checkerboard calibration would know them: a little off."""
    rng = rng or np.random.default_rng(1)
    out = []
    for c in cams:
        w = np.radians(rot_deg) * rng.normal(size=3) / np.sqrt(3)
        th = np.linalg.norm(w)
        k = w / th
        Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        dR = np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
        K = c.K.copy()
        K[0, 0] *= 1 + focal_rel * rng.normal()
        K[1, 1] = K[0, 0]
        out.append(Camera(K, dR @ c.R, c.t + trans_m * rng.normal(size=3) / np.sqrt(3), c.size))
    return out


def triangulate(cams, uv, seen, weights=None):
    """Least-squares (DLT) triangulation: points [frames, n, 3] and which have >= 2 views."""
    C, F, n = seen.shape
    X = np.full((F, n, 3), np.nan)
    P = [c.P for c in cams]
    w = np.ones((C, F, n)) if weights is None else weights
    for f in range(F):
        for j in range(n):
            rows = []
            for c in range(C):
                if seen[c, f, j] and np.isfinite(uv[c, f, j]).all():
                    u, v = uv[c, f, j]
                    rows.append(w[c, f, j] * (u * P[c][2] - P[c][0]))
                    rows.append(w[c, f, j] * (v * P[c][2] - P[c][1]))
            if len(rows) >= 4:
                _, _, vt = np.linalg.svd(np.array(rows))
                X[f, j] = vt[-1, :3] / vt[-1, 3]
    return X, np.isfinite(X).all(-1)


def reprojection_error(cams, X, uv, seen):
    errs = []
    for c, cam in enumerate(cams):
        p, _ = cam.project(X)
        e = np.linalg.norm(p - uv[c], axis=-1)
        errs.append(np.where(seen[c], e, np.nan))
    return np.array(errs)


def reject_outliers(cams, X, uv, seen, px=None):
    """Drop points whose reprojection error is far above the usual (a gross detection error)."""
    err = reprojection_error(cams, X, uv, seen)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # points no camera saw
        worst = np.nanmax(err, axis=0)
    px = px or 4 * np.nanmedian(worst)
    bad = worst > px
    X = X.copy()
    X[bad] = np.nan
    return X, np.isfinite(X).all(-1)


def smooth(X, fps, cutoff=6.0, max_gap=0.5):
    """Zero-lag 4th-order Butterworth low-pass per coordinate; gaps up to max_gap s are filled
    by linear interpolation first, longer ones stay missing."""
    X = X.copy()
    F = len(X)
    b, a = butter(4, cutoff / (fps / 2))
    t = np.arange(F)
    for j in range(X.shape[1]):
        ok = np.isfinite(X[:, j]).all(-1)
        if ok.sum() < 15:
            continue
        filled = np.stack([np.interp(t, t[ok], X[ok, j, k]) for k in range(3)], -1)
        Y = filtfilt(b, a, filled, axis=0)
        gap = ~ok
        # keep only short gaps
        if gap.any():
            run = np.zeros(F, int)
            for f in range(F):
                run[f] = run[f - 1] + 1 if gap[f] and f > 0 else int(gap[f])
            long = np.zeros(F, bool)
            for f in range(F - 1, -1, -1):
                if run[f] > max_gap * fps or (f + 1 < F and long[f + 1] and gap[f]):
                    long[f] = gap[f]
            Y[long] = np.nan
        X[:, j] = Y
    return X, np.isfinite(X).all(-1)
