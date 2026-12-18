"""From 3D points to a fitted, moving twin: the steps in order, for one recording."""

from dataclasses import dataclass

import numpy as np

from movesim.twin import metrics, multiview, personalize, track


@dataclass
class Session:
    body: personalize.Body
    model: object
    tracker: track.Tracker
    qpos: np.ndarray        # twin poses [frames, nq]
    fit_error: np.ndarray   # distance from each point to the twin's [frames, n] (m)
    points: np.ndarray      # the twin's landmark points [frames, n, 3]
    names: list
    fps: float

    def angles(self):
        return metrics.angles(self.points, self.names)


def calibrate(points, valid, names, source, mass=personalize.REFERENCE_MASS, height=None,
              average_sides=True):
    """The person's body from a calibration recording (3D points, already smoothed)."""
    up = metrics.upright(points, names)
    lengths, _ = personalize.estimate_lengths(points, names, valid, upright=up)
    body = personalize.Body(lengths, height=height, mass=mass, source=source)
    spec, model = personalize.fit(body)
    if height:
        # the points do not see the top of the head or the soles; the stated height corrects
        # the neck and the feet's distance to the floor only through those segments
        body.measured_height = personalize.model_height(model)
    return body, spec, model


def follow(model, body, points, valid, names, fps):
    tr = track.Tracker(model, body.source, names)
    qs, err = tr.run(points, valid)
    return Session(body, model, tr, qs, err, tr.sites_at(qs), tr.names, fps)


def from_detections(cams, uv, seen, fps, cutoff=6.0):
    """2D detections in calibrated cameras -> smoothed 3D points."""
    X, ok = multiview.triangulate(cams, uv, seen)
    X, ok = multiview.reject_outliers(cams, X, uv, seen)
    return multiview.smooth(X, fps, cutoff)
