"""Check the twin against recordings with a known answer, and write docs/twin-evaluation.md.

    uv run python -m movesim.twin.evaluate --cmu DIR [--pose2sim DIR] [--workers 2]

1. CMU motion capture (DIR holds the clips' skeleton .glb files, see movesim.twin.cmu): each
   subject's joint centres are filmed by two simulated phones, detected with realistic noise,
   triangulated with a slightly wrong calibration, and the twin is built and run from that.
   Compared with the truth: segment lengths, point positions, joint angles, ranges of motion;
   a "before" recording with hips and back restricted by 20 % against the real one; and the
   work estimate on squats against the energy of lifting the body.
2. Real video (the Pose2Sim demo: four calibrated lab cameras, MediaPipe detections from
   tools/detect_video.py): how far two cameras land from four, and how steady the result is.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from movesim.sim import ROOT
from movesim.twin import cmu, metrics as M, multiview as MV, personalize as P, pipeline as PL

OUT = ROOT / "out" / "twin" / "eval"
DOC = ROOT / "docs" / "twin-evaluation.md"

NOISE = {"none": 0.0, "good": 0.005, "typical": 0.01, "poor": 0.02}
MAX_SECONDS = 40
RESTRICT = {"lfemur": 0.8, "rfemur": 0.8, "lowerback": 0.8, "upperback": 0.8, "thorax": 0.8}
SQUAT_CLIPS = ("14_06", "86_02")


def facing(points, names):
    i = {n: k for k, n in enumerate(names)}
    left = points[:, i["hip_L"]] - points[:, i["hip_R"]]
    fwd = np.cross(left, [0, 0, 1.0])  # left x up = forward
    f = np.nanmean(fwd[:, :2], axis=0)
    return float(np.arctan2(f[1], f[0]))


def video_points(points, names, fps, noise, seed):
    """Two simulated phones film the points; back to smoothed 3D points."""
    if noise == 0:
        return points.copy(), np.ones(points.shape[:2], bool)
    centre = np.nanmean(points.reshape(-1, 3), axis=0)
    cams = MV.phone_rig(centre, facing(points, names))
    rng = np.random.default_rng(seed)
    uv, seen = MV.detect(cams, points, noise, rng=rng)
    return PL.from_detections(MV.miscalibrate(cams, rng=rng), uv, seen, fps)


def session(points, names, fps, noise, seed, generic=False):
    X, ok = video_points(points, names, fps, noise, seed)
    if generic:
        body = P.Body({}, source="joint_centres")
        spec, model = P.fit(body, rounds=1)
    else:
        body, spec, model = PL.calibrate(X, ok, names, "joint_centres")
    return X, ok, PL.follow(model, body, X, ok, names, fps)


def score(truth, names, X, s):
    A, B, C = M.angles(truth, names), M.angles(X, names), s.angles()
    tw = s.points
    ti = [names.index(n) for n in s.names]
    return {
        "point_err_raw_mm": float(np.nanmedian(np.linalg.norm(X - truth, axis=-1)) * 1000),
        "point_err_twin_mm": float(np.nanmedian(np.linalg.norm(tw - truth[:, ti], axis=-1)) * 1000),
        "fit_residual_mm": float(np.nanmedian(s.fit_error) * 1000),
        "angle_rmse_raw": {k: M.rmse(A[k], B[k]) for k in M.ANGLES},
        "angle_rmse_twin": {k: M.rmse(A[k], C[k]) for k in M.ANGLES},
        "rom_true": M.roms(A), "rom_raw": M.roms(B), "rom_twin": M.roms(C),
    }


def run_clip(path):
    """All checks on one clip; cached in out/twin/eval/clips/ (delete to redo)."""
    path = Path(path)
    cache = OUT / "clips" / f"{path.stem}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    res = _run_clip(path)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(res, default=float))
    return res


def _run_clip(path):
    clip = path.stem
    points, names, fps, rest = cmu.load(path)
    points = points[: int(MAX_SECONDS * fps)]
    truth_len = {k: float(v[0]) for k, v in P.lengths_from_points(rest[None], names).items()}
    ref = P.model_lengths(P.build({}, "joint_centres").compile())
    res = {"clip": clip, "seconds": len(points) / fps, "truth_lengths": truth_len,
           "reference_lengths": ref, "conditions": {}}
    for label, noise in NOISE.items():
        X, ok, s = session(points, names, fps, noise, seed=11)
        r = score(points, names, X, s)
        r["lengths"] = s.body.lengths
        if label in ("none", "typical"):
            Xg, okg, sg = session(points, names, fps, noise, seed=11, generic=True)
            g = score(points, names, Xg, sg)
            r["generic"] = {k: g[k] for k in ("point_err_twin_mm", "fit_residual_mm", "angle_rmse_twin", "rom_twin")}
        res["conditions"][label] = r
    if "range-of-motion" in clip or "rangeofmotion" in clip:
        before, *_ = cmu.load(path, limit=RESTRICT)
        before = before[: len(points)]
        noise = NOISE["typical"]
        rom = {}
        for tag, pts, seed in (("after_a", points, 21), ("after_b", points, 22), ("before", before, 23)):
            X, ok, s = session(pts, names, fps, noise, seed)
            rom[tag] = M.roms(s.angles())
        res["before_after"] = {
            "true_before": M.roms(M.angles(before, names)), "true_after": M.roms(M.angles(points, names)),
            "measured": rom}
    if clip.startswith(SQUAT_CLIPS):
        res["squats"] = squat_work(points, names, fps)
    return res


def squat_work(points, names, fps):
    """Positive joint work on each squat's way up against m·g·(rise of the centre of mass),
    from the true points and from typical phone video."""
    import mujoco
    from scipy.signal import find_peaks

    from movesim.twin.dynamics import InverseDynamics

    out = {}
    for label, noise, seed in (("truth", 0.0, 0), ("video", NOISE["typical"], 31), ("retest", NOISE["typical"], 32)):
        X, ok = video_points(points, names, fps, noise, seed)
        body, spec, model = PL.calibrate(X, ok, names, "joint_centres", mass=70)
        s = PL.follow(model, body, X, ok, names, fps)
        r = InverseDynamics(model).run(s.qpos, fps)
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
            if rise < 0.2 or (hi[0] - lo) / fps < 0.6 or r.flight()[fr].mean() > 0.2:
                continue  # a jump, not a squat
            reps.append({"t": round(lo / fps, 2), "rise_m": float(rise),
                         "lift_J": float(r.mass * 9.81 * rise), "work_J": r.total_positive_work(fr)})
        out[label] = {"reps": reps, "grf_over_weight": float(np.mean(r.grf[~r.flight(), 2]) / (r.mass * 9.81))}
    return out


# ------------------------------------------------------------------ real video

def run_pose2sim(folder):
    from movesim.twin import video as V

    folder = Path(folder)
    cams = V.qualisys_cameras(folder / "Pose2Sim/Demo_SinglePerson/calibration/Calib.qca.txt")
    uv, seen, fps = V.load_landmarks(V.default_paths(folder))
    names = V.NAMES
    out = {"frames": int(uv.shape[1]), "fps": fps, "setups": {}}
    sessions = {}
    for label, sel in (("4 cameras", [0, 1, 2, 3]), ("cams 1+2", [0, 1]), ("cams 1+3", [0, 2]),
                       ("cams 2+3", [1, 2]), ("cams 3+4", [2, 3]), ("cams 1+4", [0, 3]), ("cams 2+4", [1, 3])):
        c = [cams[i] for i in sel]
        Xr, okr = MV.triangulate(c, uv[sel], seen[sel])
        reproj = MV.reprojection_error(c, Xr, uv[sel], seen[sel])
        X, ok = PL.from_detections(c, uv[sel], seen[sel], fps)
        body, spec, model = PL.calibrate(X, ok, names, "video", mass=70)
        s = PL.follow(model, body, X, ok, names, fps)
        per_frame = P.lengths_from_points(Xr, names, okr, average_sides=False)
        cv = {k: float(np.nanstd(v) / np.nanmean(v)) for k, v in per_frame.items()}
        sessions[label] = s
        out["setups"][label] = {
            "reprojection_px": float(np.nanmedian(reproj)),
            "lengths": body.lengths, "height_m": P.model_height(model),
            "length_cv_raw": cv,
            "lr_difference_cm": {k: 100 * abs(float(np.nanmedian(per_frame[f"{k}_L"]) - np.nanmedian(per_frame[f"{k}_R"])))
                                 for k in ("thigh", "shank", "upper_arm", "forearm")},
            "fit_residual_mm": float(np.nanmedian(s.fit_error) * 1000),
            "rom": M.roms(s.angles()),
        }
    ref = sessions["4 cameras"].angles()
    for label, s in sessions.items():
        a = s.angles()
        out["setups"][label]["angle_rmse_vs_4cams"] = {k: M.rmse(ref[k], a[k]) for k in M.ANGLES}
    return out


# ------------------------------------------------------------------ the write-up

def fmt(x, d=1):
    return "–" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def findings(clips, real):
    """The headline numbers, in words."""
    typ = [r["conditions"]["typical"] for r in clips]
    segs = list(P.FACTORS)
    fit_err = np.median([[100 * abs(r["conditions"]["typical"]["lengths"][k] - r["truth_lengths"][k]) for k in segs] for r in clips])
    ref_err = [np.median([100 * abs(r["reference_lengths"][k] - r["truth_lengths"][k]) for r in clips]) for k in segs]
    none = [r["conditions"]["none"] for r in clips]
    out = [
        f"**Body.** Two phones measure each segment to about {fit_err:.1f} cm (median over segments and "
        f"subjects); the unfitted body is off by {min(ref_err):.0f}–{max(ref_err):.0f} cm per segment. "
        f"With perfect points the fitted twin passes within {np.median([x['point_err_twin_mm'] for x in none]):.0f} mm of "
        f"every joint centre, the unfitted one {np.median([x['generic']['point_err_twin_mm'] for x in none]):.0f} mm.",
        "**Angles.** The twin is as accurate as the triangulated points, not more (typical phones: knees "
        f"{np.median([np.median([x['angle_rmse_twin'][k] for x in typ]) for k in ('knee_L', 'knee_R')]):.0f}°, hips "
        f"{np.median([np.median([x['angle_rmse_twin'][k] for x in typ]) for k in ('hip_L', 'hip_R')]):.0f}°, elbows "
        f"{np.median([np.median([x['angle_rmse_twin'][k] for x in typ]) for k in ('elbow_L', 'elbow_R')]):.0f}°, bending forward "
        f"{np.median([x['angle_rmse_twin']['trunk_lean'] for x in typ]):.0f}°, turning the trunk "
        f"{np.median([x['angle_rmse_twin']['trunk_turn'] for x in typ]):.0f}° RMSE). It does not clean up the "
        "detector; what it adds is one consistent body, the joints the camera can't see (how a bend spreads "
        "over the spine) and the physics.",
    ]
    ba = [r for r in clips if "before_after" in r]
    if ba:
        def stats(k):
            true = np.array([r["before_after"]["true_after"][k] - r["before_after"]["true_before"][k] for r in ba])
            meas = np.array([r["before_after"]["measured"]["after_a"][k] - r["before_after"]["measured"]["before"][k] for r in ba])
            retest = np.array([r["before_after"]["measured"]["after_b"][k] - r["before_after"]["measured"]["after_a"][k] for r in ba])
            sdc = 1.96 * np.nanstd(retest)
            big = np.abs(true) > sdc
            hit = np.sum(big & (np.sign(meas) == np.sign(true)) & (np.abs(meas) > sdc))
            return np.median(true), sdc, hit, big.sum()
        h = [stats(k) for k in ("hip_L", "hip_R")]
        lean = stats("trunk_lean")
        sdcs = {k: stats(k)[1] for k in M.ANGLES}
        out.append(
            f"**Before and after.** Hips moving about {np.mean([x[0] for x in h]):.0f}° more were caught in "
            f"{sum(x[2] for x in h)} of {sum(x[3] for x in h)} cases, bending forward {lean[0]:.0f}° more in "
            f"{lean[2]} of {lean[3]}. Smallest change worth believing: bending forward {sdcs['trunk_lean']:.0f}°, "
            f"hips {min(sdcs['hip_L'], sdcs['hip_R']):.0f}–{max(sdcs['hip_L'], sdcs['hip_R']):.0f}°, knees "
            f"{min(sdcs['knee_L'], sdcs['knee_R']):.0f}–{max(sdcs['knee_L'], sdcs['knee_R']):.0f}°, turning the trunk "
            f"{sdcs['trunk_turn']:.0f}°, bending sideways {sdcs['trunk_side']:.0f}°, arms "
            f"{min(sdcs[k] for k in ('shoulder_L', 'shoulder_R', 'elbow_L', 'elbow_R')):.0f}–"
            f"{max(sdcs[k] for k in ('shoulder_L', 'shoulder_R', 'elbow_L', 'elbow_R')):.0f}°. Small changes in "
            "turning and side bending, the usual aim of a gentle class, are below what two phones can tell.")
    sq = [r for r in clips if "squats" in r]
    if sq:
        tr, vi, re_ = [], [], []
        for r in sq:
            for rep in r["squats"]["truth"]["reps"]:
                def m(reps):
                    c = min(reps, key=lambda x: abs(x["t"] - rep["t"]), default=None)
                    return c["work_J"] / c["lift_J"] if c and abs(c["t"] - rep["t"]) < 1 else np.nan
                tr.append(rep["work_J"] / rep["lift_J"])
                vi.append(m(r["squats"]["video"]["reps"]))
                re_.append(m(r["squats"]["retest"]["reps"]))
        tr, vi, re_ = map(np.array, (tr, vi, re_))
        out.append(
            f"**Effort.** From the true motion the work on the way up from a squat is {tr.min():.2f}–{tr.max():.2f}× "
            "the work of lifting the body, as physics requires (at least 1). From phone video it comes out "
            f"{np.nanmedian(vi / tr - 1) * 100:.0f} % higher (median): noise looks like extra work. Filmed again, the "
            f"same squat's estimate differs by {np.nanmedian(np.abs(vi - re_) / ((vi + re_) / 2)) * 100:.0f} % (median, "
            f"worst {np.nanmax(np.abs(vi - re_) / ((vi + re_) / 2)) * 100:.0f} %). Usable to compare a person with "
            "themselves in the same setup, for large differences only; the weakest step so far.")
    if real:
        pairs = [s for lab, s in real["setups"].items() if lab != "4 cameras"]
        four = real["setups"]["4 cameras"]
        dl = [abs(p["lengths"][k] - four["lengths"][k]) * 100 for p in pairs for k in ("thigh", "shank", "upper_arm", "forearm", "trunk")]
        out.append(
            f"**Real video.** On a real recording (four lab cameras, MediaPipe), any two cameras give the same body "
            f"as all four to {np.median(dl):.1f} cm per segment (median; height {min(p['height_m'] for p in pairs):.2f}–"
            f"{max(p['height_m'] for p in pairs):.2f} m against {four['height_m']:.2f} m), and the same angles to "
            f"{np.median([np.nanmedian(list(p['angle_rmse_vs_4cams'].values())) for p in pairs]):.0f}° (median), worse "
            "for an arm one of the two cameras doesn't see well.")
    return out


def summarize(results, real=None):
    L = []
    w = L.append
    clips = [r for r in results]
    w("# The movement twin: how well it works on data with a known answer\n")
    w("Generated by `uv run python -m movesim.twin.evaluate`; numbers in `out/twin/eval/results.json`.\n")
    w("## In short\n")
    for line in findings(clips, real):
        w(f"- {line}")
    w("")
    w("## Data\n")
    w(f"- **CMU motion capture**: {len(clips)} subjects, one clip each (range-of-motion trials, plus "
      "exercise clips with squats, lunges, stretches and sitting down), up to "
      f"{MAX_SECONDS} s each, {sum(r['seconds'] for r in clips) / 60:.0f} minutes in all. Each subject's "
      "skeleton has their own bone lengths, so the body and the motion are known. The data was obtained "
      "from mocap.cs.cmu.edu (created with funding from NSF EIA-0196217), via the glTF repackaging "
      "codepawl/cmu-mocap-glb on Hugging Face, which keeps the original joint rotations.")
    w("- **Simulated phones**: two cameras at 1080p, 3 m from the person and 60° apart, as the protocol "
      "asks. Detector error is a drifting random walk of a given size (a share of the person's height in "
      "the image), a constant offset per point and camera, and 1 % gross errors; the calibration is off by "
      "~0.5°, 1 cm and 1 % in focal length. Sizes: *good* 0.5 %, *typical* 1 %, *poor* 2 % of body height "
      "(about 4, 8 and 16 px). Published comparisons of video pose estimation against markers report 3D "
      "joint-centre errors of roughly 2–4 cm with several cameras; *typical* here gives "
      f"{np.median([r['conditions']['typical']['point_err_raw_mm'] for r in clips]):.0f} mm.")
    if real:
        w(f"- **Real video**: the Pose2Sim demo (BSD-3), one person on a treadmill in a lab, four calibrated "
          f"cameras, {real['frames']} frames at {real['fps']:.0f} fps; MediaPipe Pose on each. No marker truth: "
          "this checks two cameras against four, and how steady the body comes out.\n")
    w("## 1. Body: segment lengths\n")
    w("Error of each length (cm, median over subjects; in brackets the 90th percentile). *Reference* is "
      "the unfitted movesim body (1.76 m) against each subject.\n")
    segs = [k for k in P.FACTORS]
    w("| segment | reference | " + " | ".join(NOISE) + " |")
    w("|---|---|" + "---|" * len(NOISE))
    for k in segs:
        ref = [100 * abs(r["reference_lengths"][k] - r["truth_lengths"][k]) for r in clips]
        row = [f"{np.median(ref):.1f} ({np.percentile(ref, 90):.1f})"]
        for lab in NOISE:
            e = [100 * abs(r["conditions"][lab]["lengths"][k] - r["truth_lengths"][k]) for r in clips]
            row.append(f"{np.median(e):.1f} ({np.percentile(e, 90):.1f})")
        w(f"| {k} | " + " | ".join(row) + " |")
    bias = {k: np.median([100 * (r['conditions']['typical']['lengths'][k] - r['truth_lengths'][k]) for r in clips]) for k in segs}
    w(f"\nWith typical noise the lengths come out slightly long on average "
      f"(median signed error {', '.join(f'{k} {v:+.1f}' for k, v in bias.items())} cm): noise in both end "
      "points adds length more often than it removes it.\n")
    w("## 2. Following the movement\n")
    w("Median distance of the points from the truth (mm). *Raw*: the triangulated, smoothed points; "
      "*twin*: the twin's points after fitting; *fit*: how far the twin stays from the points it follows.\n")
    w("| noise | raw | twin (fitted body) | twin (reference body) | fit residual (fitted) | fit residual (reference) |")
    w("|---|---|---|---|---|---|")
    for lab in NOISE:
        c = [r["conditions"][lab] for r in clips]
        g = [x.get("generic") for x in c]
        w(f"| {lab} | {np.median([x['point_err_raw_mm'] for x in c]):.0f} | "
          f"{np.median([x['point_err_twin_mm'] for x in c]):.0f} | "
          + (f"{np.median([x['point_err_twin_mm'] for x in g]):.0f}" if g[0] else "–") + " | "
          f"{np.median([x['fit_residual_mm'] for x in c]):.0f} | "
          + (f"{np.median([x['fit_residual_mm'] for x in g]):.0f}" if g[0] else "–") + " |")
    w("\nJoint angles: root-mean-square error against the truth (degrees, median over subjects).\n")
    w("| angle | " + " | ".join(f"{lab} raw | {lab} twin" for lab in ("good", "typical", "poor")) + " | typical, reference body |")
    w("|---|" + "---|" * 7)
    for k in M.ANGLES:
        row = []
        for lab in ("good", "typical", "poor"):
            c = [r["conditions"][lab] for r in clips]
            row += [fmt(np.nanmedian([x["angle_rmse_raw"][k] for x in c])), fmt(np.nanmedian([x["angle_rmse_twin"][k] for x in c]))]
        g = [r["conditions"]["typical"]["generic"]["angle_rmse_twin"][k] for r in clips]
        row.append(fmt(np.nanmedian(g)))
        w(f"| {k} | " + " | ".join(row) + " |")
    w("\nRange of motion of each angle in a recording (degrees): median absolute error, typical noise.\n")
    w("| angle | true range (median) | raw | twin |")
    w("|---|---|---|---|")
    for k in M.ANGLES:
        c = [r["conditions"]["typical"] for r in clips]
        tr = [x["rom_true"][k] for x in c]
        w(f"| {k} | {np.nanmedian(tr):.0f} | {fmt(np.nanmedian([abs(x['rom_raw'][k] - x['rom_true'][k]) for x in c]))} | "
          f"{fmt(np.nanmedian([abs(x['rom_twin'][k] - x['rom_true'][k]) for x in c]))} |")
    ba = [r for r in clips if "before_after" in r]
    if ba:
        w("\n## 3. Before and after\n")
        w(f"{len(ba)} range-of-motion recordings. *After* is the real recording; *before* is the same one with "
          "the hip and back rotations scaled to 80 % (as if stiffer), knees, arms and neck untouched. Each "
          "is filmed separately (new noise), with typical noise. A second filming of *after* gives the "
          "test-retest noise: the smallest change worth believing (95 %) is 1.96 × the standard deviation "
          "of the retest differences.\n")
        w("| angle | true change (median) | measured change (median) | error of the change (median abs) | smallest detectable change | true changes above it, detected with the right sign |")
        w("|---|---|---|---|---|---|")
        for k in M.ANGLES:
            true = np.array([r["before_after"]["true_after"][k] - r["before_after"]["true_before"][k] for r in ba])
            meas = np.array([r["before_after"]["measured"]["after_a"][k] - r["before_after"]["measured"]["before"][k] for r in ba])
            retest = np.array([r["before_after"]["measured"]["after_b"][k] - r["before_after"]["measured"]["after_a"][k] for r in ba])
            sdc = 1.96 * np.nanstd(retest)
            big = np.abs(true) > sdc
            hit = np.sum(big & (np.sign(meas) == np.sign(true)) & (np.abs(meas) > sdc))
            w(f"| {k} | {np.nanmedian(true):+.1f} | {np.nanmedian(meas):+.1f} | {np.nanmedian(np.abs(meas - true)):.1f} | "
              f"{sdc:.1f} | {hit} of {big.sum()} |")
    sq = [r for r in clips if "squats" in r]
    if sq:
        w("\n## 4. Effort on squats\n")
        w("On the way up from a squat the joints must do at least the work of lifting the body "
          "(m·g·rise of the centre of mass), more if the arms and the trunk move as well. Ratio of the "
          "estimated positive joint work to that lift, per squat (the way up taking at least 0.6 s), "
          "from the true motion, from typical phone video, and from a second filming of the same:\n")
        w("| clip | squat at (s) | rise (m) | lift (J) | work, truth (J) | ratio, truth | ratio, typical video | ratio, filmed again |")
        w("|---|---|---|---|---|---|---|---|")

        def match(reps, t):
            m = min(reps, key=lambda x: abs(x["t"] - t), default=None)
            return f"{m['work_J'] / m['lift_J']:.2f}" if m and abs(m["t"] - t) < 1 else "–"
        for r in sq:
            t = r["squats"]["truth"]
            for rep in t["reps"]:
                w(f"| {r['clip'][:5]} | {rep['t']:.1f} | {rep['rise_m']:.2f} | {rep['lift_J']:.0f} | {rep['work_J']:.0f} | "
                  f"{rep['work_J'] / rep['lift_J']:.2f} | {match(r['squats']['video']['reps'], rep['t'])} | "
                  f"{match(r['squats']['retest']['reps'], rep['t'])} |")

    if real:
        w("\n## 5. Real video: two cameras against four\n")
        w("The Pose2Sim demo: MediaPipe on four lab cameras. Each pair of cameras builds its own twin and "
          "follows the movement; the four-camera twin is the reference. Reprojection error is the median "
          "distance (px, images 1088×1920) between where MediaPipe put a point and where the triangulated "
          "point falls back in the image.\n")
        w("| setup | reprojection (px) | twin height (m) | thigh | shank | upper arm | forearm | trunk | length wobble, frame to frame (median CV) | left–right difference, limbs (cm, median) | angles vs 4 cameras (RMSE °, median) |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        for lab, s in real["setups"].items():
            Lr = s["lengths"]
            ang = np.nanmedian(list(s["angle_rmse_vs_4cams"].values())) if lab != "4 cameras" else np.nan
            w(f"| {lab} | {s['reprojection_px']:.1f} | {s['height_m']:.2f} | " + " | ".join(f"{100 * Lr[k]:.1f}" for k in ("thigh", "shank", "upper_arm", "forearm", "trunk"))
              + f" | {100 * np.nanmedian(list(s['length_cv_raw'].values())):.1f} % | {np.median(list(s['lr_difference_cm'].values())):.1f} | {fmt(ang)} |")
        pairs = [s for lab, s in real["setups"].items() if lab != "4 cameras"]
        w("\nPer angle, two cameras against four (RMSE °, median over the six pairs): " + ", ".join(
            f"{k} {np.nanmedian([p['angle_rmse_vs_4cams'][k] for p in pairs]):.1f}" for k in M.ANGLES) + ".\n")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmu", required=True)
    ap.add_argument("--pose2sim")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", nargs="*", help="clip name prefixes")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    paths = sorted(Path(args.cmu).glob("*.glb"))
    paths = [p for p in paths if p.stem.split("-", 1)[1] not in ("walk", "walk-veer-left")]
    if args.only:
        paths = [p for p in paths if p.stem.startswith(tuple(args.only))]
    with ProcessPoolExecutor(args.workers) as ex:
        results = []
        for r in ex.map(run_clip, paths):
            print(f"{r['clip']}: typical twin {r['conditions']['typical']['point_err_twin_mm']:.0f} mm", flush=True)
            results.append(r)
    real = run_pose2sim(args.pose2sim) if args.pose2sim else None
    (OUT / "results.json").write_text(json.dumps({"cmu": results, "pose2sim": real}, indent=1, default=float))
    DOC.write_text(summarize(results, real))
    print(f"Wrote {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
