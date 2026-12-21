# SPDX-License-Identifier: MIT
"""Register a complete frontal sequence with a predeclared training prefix."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

# Nose, temple and upper forehead landmarks. No lid, expression or iris measurements
# are used to estimate head motion.
_STABLE = np.array(
    [
        4,
        5,
        6,
        168,
        197,
        195,
        1,
        19,
        94,
        2,
        98,
        327,
        49,
        279,
        3,
        248,
        45,
        275,
        51,
        281,
        122,
        351,
        196,
        419,
        127,
        356,
        162,
        389,
        116,
        345,
        123,
        352,
        147,
        376,
        234,
        454,
        21,
        251,
        103,
        332,
        109,
        338,
        67,
        297,
        10,
    ]
)


@dataclass
class Recording:
    rgb: list[np.ndarray]
    contour: np.ndarray
    W: np.ndarray
    K: np.ndarray
    gaze: np.ndarray
    valid: np.ndarray
    landmarks: np.ndarray | None = None


def prefix(reader, train_end):
    """The decoder is never advanced into a held sequence."""
    if type(train_end) is not int or train_end < 12:
        raise ValueError("Expected an exclusive train end with at least 12 exposures")
    for _ in range(train_end):
        ok, bgr = reader.read()
        if not ok:
            raise ValueError("Recording is shorter than the declared training prefix")
        yield np.ascontiguousarray(bgr[:, :, ::-1])


def complete(rgb):
    # Same light neutral studio as the source calibration, dark hair and a bare
    # neck or dark collar. Reject frames where hair touches top or side edges.
    import cv2

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = (gray < 147) | (cv2.subtract(rgb[:, :, 0], rgb[:, :, 2]) > 25)
    x = np.flatnonzero(mask.sum(0) >= 4)
    y = np.flatnonzero(mask.sum(1) >= 4)
    if not len(x) or not len(y):
        return False
    h, w = mask.shape
    return min(x[0], w - 1 - x[-1], y[0], h - 1 - y[-1]) > 4


def _reference(capture, rig, detector):
    seq = capture.sequence
    references = []
    for a, b in seq.ranges:
        if a >= seq.dyn_size:
            continue
        valid = ~seq.check[a:b]
        frontal = np.linalg.norm(capture.W[a:b, :3, :3] - np.eye(3), axis=(1, 2)) < 0.25
        ids = np.flatnonzero(valid & frontal & (seq.observed["eye_closed"][a:b].max(1) < 0.5)) + a
        if not len(ids):
            continue
        # The leading admitted frame of each frontal sequence is the closest
        # to the requested neutral registration. Pool to suppress tracker noise.
        i = int(ids[0])
        points = detector.detect(seq.image(i))[0][_STABLE].astype(float)
        W, K = capture.W[i].astype(float), capture.K[i].astype(float)
        v = rig.V_rest_np @ W[:3, :3].T + W[:3, 3]
        v = v[v[:, 2] < W[2, 3] + 30.0]
        uv = v @ K.T
        idx = cKDTree(uv[:, :2] / uv[:, 2:]).query(points, k=8)[1]
        depth = np.median(v[idx, 2], axis=1)[:, None]
        xyz = ((np.c_[points, np.ones(len(points))] @ np.linalg.inv(K).T) * depth - W[:3, 3]) @ W[:3, :3]
        references.append((i, xyz, W, K))
    if not references:
        raise ValueError("Need a registered frontal training view for head motion")
    _, _, W, K = min(references, key=lambda r: np.linalg.norm(r[2][:3, :3] - np.eye(3)))
    return np.median([r[1] for r in references], axis=0), W, K, [r[0] for r in references]


def cameras(capture, rig, detector, landmarks, shape):
    import cv2

    points, W, K, rows = _reference(capture, rig, detector)
    h, w = shape[:2]
    K[:2] *= w / 720.0
    K[1, 2] += 0.5 * (h - w)
    poses = []
    errors = []
    for y in np.ascontiguousarray(landmarks[:, _STABLE], dtype=float):
        ok, r, t = cv2.solvePnP(
            np.ascontiguousarray(points),
            y,
            K,
            None,
            cv2.Rodrigues(W[:3, :3])[0],
            W[:3, 3].copy(),
            True,
            cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            raise ValueError("Unable to register the independent study")
        R = cv2.Rodrigues(r)[0]
        H = points @ R.T + t.reshape(3)
        u = H @ K.T
        errors.append(np.median(np.linalg.norm(y - u[:, :2] / u[:, 2:], axis=1)))
        poses.append(np.r_[np.c_[R, t.reshape(3)], [W[3]]])
    return np.array(poses), np.broadcast_to(K, (len(poses), 3, 3)).copy(), np.array(errors), rows


def observe(capture, rig, path: Path, mesh_tflite: Path, train_end: int):
    import cv2

    from ....raw.iris_pose import gaze_seed
    from ....raw.measure_contours import organ
    from ....raw.tracking import Landmarks

    detector = Landmarks(mesh_tflite)
    reader = cv2.VideoCapture(str(path))
    try:
        if not reader.isOpened():
            raise ValueError("Cannot open the additional gaze recording")
        count = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < train_end:
            raise ValueError("Declared prefix exceeds the available recording")
        frames = list(prefix(reader, train_end))
    finally:
        reader.release()
    h, w = frames[0].shape[:2]
    landmarks = []
    measured = []
    usable = []
    for rgb in frames:
        if rgb.shape != frames[0].shape:
            raise ValueError("Variable image dimensions in recording")
        box = None if (h, w) == (720, 720) else (w * 0.5, h * 0.5, w)
        p, _ = detector.detect(rgb, box=box)
        landmarks.append(p)
        measured.append([organ(rgb, p, k) for k in (0, 1)])
        usable.append(complete(rgb))

    def channel(j):
        return np.array([[eye[j] for eye in frame] for frame in measured])

    contour, quality, iris, confidence = (channel(j) for j in (0, 1, 2, 4))
    closed = quality[:, :, 2] > 0.0
    W, K, error, rows = cameras(capture, rig, detector, np.stack(landmarks), frames[0].shape)
    gaze, err, _ = gaze_seed(rig, W, K, iris, confidence, closed)
    valid = np.asarray(usable) & (confidence.min(1) > 0.6) & ~closed.any(1)
    valid &= np.isfinite(contour).all(axis=(1, 2, 3, 4)) & (err < 3.0 * w / 720.0) & (error < 4.0 * w / 720.0)
    study = Recording(frames, contour, W.astype("f"), K.astype("f"), gaze, valid, np.stack(landmarks))
    return study, {
        "camera_references": rows,
        "recording_frames": count,
        "train_end_exclusive": train_end,
        "accepted": np.flatnonzero(valid).tolist(),
        "camera_error_px": float(np.median(error)),
    }
