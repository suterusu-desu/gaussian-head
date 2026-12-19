"""Orbital face tracks from a user-supplied face landmark LiteRT model."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .geometry import project

# Anatomical correspondences in the order of the sparse 68-point GNM landmark table.
MESH_TO_68 = np.array([
    127, 234, 93, 132, 58, 172, 150, 176, 152, 400, 379, 397, 288, 361, 323, 454, 356,
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 168, 197, 5, 1, 98, 97, 2, 326, 327,
    33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
    61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91, 78, 81, 13, 311, 308, 402, 14, 178,
])


def visible_views(W):
    """Keep readable front and three-quarter views, omitting the back of the head."""
    pitch = np.degrees(np.arcsin(W[:, 2, 1].clip(-1, 1)))
    yaw = np.degrees(np.arctan2(W[:, 2, 0], W[:, 2, 2]))
    return (np.abs(pitch) <= 37.0) & (np.abs(yaw) <= 65.0)


def detect_neutral_landmarks(frames, W, K, mesh_model, *, workers=4):
    """Return image-space positions, face logits and per-point crop variability."""
    from .tracking import Landmarks

    detector = Landmarks(mesh_model)
    n, height, width = frames.shape[:3]
    ids = np.flatnonzero(visible_views(W))
    xy = np.zeros((n, 478, 2), np.float32)
    deviation = np.zeros((n, 478), np.float32)
    score = np.zeros(n, np.float32)
    # Place an initial face window using the solved head-local coordinate system.
    # Off-axis crops follow the front of the face rather than the rotation origin.
    centers = project(np.array([[0.0, 26.0, -85.0]]), W, K)[:, 0]

    def extract(j):
        interpreter, _, _ = detector.runner()
        outputs = [row for row in interpreter.get_output_details() if np.prod(row["shape"]) == 1]
        if not outputs:
            raise ValueError("Expected the face-presence output of the landmark model")
        # The 478-landmark model has a face logit and may also expose a sigmoid score.
        presence = next((row for row in outputs if row["index"] == 472), outputs[0])
        frame = frames[j]
        depth = W[j, 2, 3] - 85 * W[j, 2, 2] + 26 * W[j, 2, 1]
        side = np.clip(285 * K[j, 0, 0] / max(1.0, depth), 0.77 * height, 1.22 * height)
        x, y = centers[j]
        estimate = detector.project(frame, x, y, side)
        lo, hi = np.percentile(estimate[:468], [.5, 99.5], axis=0)
        x, y = 0.55 * (lo + hi) * .5 + .45 * np.array([x, y])
        side = side * .42 + .58 * np.clip((hi - lo).max() * 1.52, .79 * side, 1.24 * side)
        points, scores = [], []
        for dx, dy, scale in [(0, 0, 1.), (5, -4, .96), (-7, 6, 1.045)]:
            points.append(detector.project(frame, x + dx * width / 720, y + dy * height / 720, side * scale))
            scores.append(float(interpreter.get_tensor(presence["index"]).item()))
        return j, np.mean(points, axis=0), np.std(points, axis=0).mean(-1), np.mean(scores)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for j, points, std, logit in pool.map(extract, ids):
            xy[j], deviation[j], score[j] = points, std, logit
    return dict(xy=xy, sd=deviation, score=score)


def observed_anchors(data, W):
    """Normalize dense or sparse detections, retaining the original camera row order."""
    n = len(W)
    xy = np.asarray(data["xy"], dtype=float)
    if xy.ndim != 3 or xy.shape[0] != n or xy.shape[1] not in (68, 468, 478) or xy.shape[2] != 2:
        raise ValueError("Expected 68, 468 or 478 image-space landmarks for each camera")
    sd = np.asarray(data.get("sd", np.zeros(xy.shape[:2])), dtype=float)
    if sd.shape != xy.shape[:2]:
        raise ValueError("Expected one uncertainty per observed landmark")
    if xy.shape[1] != 68:
        xy, sd = xy[:, MESH_TO_68], sd[:, MESH_TO_68]
    score = np.asarray(data.get("score", np.ones(n)), dtype=float)
    if score.shape != (n,):
        raise ValueError("Expected one face presence score per camera")
    available = visible_views(W) & np.isfinite(score)
    available &= score >= (7.0 if (score > 1).any() else 0.8)
    available &= np.isfinite(xy).all(-1).sum(1) >= 20
    precision = np.ones(68)
    precision[:17], precision[8] = 0.01, 1.6
    precision[17:27], precision[27:30] = .19, .17
    precision[36:48], precision[60:] = 2., 2.2
    valid = np.isfinite(xy).all(-1) & np.isfinite(sd) & (sd >= 0) & available[:, None]
    weight = np.where(valid, precision / (1 + (sd / 2.0) ** 2), 0.0)
    return np.where(valid[..., None], xy, 0.0), weight
