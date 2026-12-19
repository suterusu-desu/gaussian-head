"""Calibrate GNM expression coordinates and smooth the registration correction."""

from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from .register import register_temporal_tracks


def centered_expressions(seq, predicted: np.ndarray) -> np.ndarray:
    """Blend a neutral-relative GNM expression with the aligned subject track."""
    n = seq.dyn_size
    initial = np.asarray(seq.raw["e"])
    if initial.shape != (n, 383) or not np.isfinite(initial).all():
        raise ValueError("Expected a finite 383-D aligned expression per performance frame")
    result = np.empty_like(predicted)
    result[:n] = initial
    for a, b in seq.split.segments:
        if b - a < 5:
            raise ValueError("A calibrated take requires five initial neutral frames")
        # Identity and static fit offsets must not drive expression-dependent appearance.
        offset = predicted[a:a + 5].mean(0)
        relative = predicted[a:b] - offset
        result[a:b, :350] = 0.52 * initial[a:b, :350] + 0.48 * relative[:, :350]
        if a:
            result[a:b, 350:] = predicted[a:b, 350:]
    for j, (a, b) in enumerate(seq.ranges[len(seq.split.segments):], 1):
        obs = np.asarray(seq.fits[j]["u"])
        if obs.ndim == 2:
            obs = obs[seq.meas[j]["index"]]
        result[a:b, :350] = obs[..., :350]
        result[a:b, 350:] = predicted[a:b, 350:]
    if not np.isfinite(result).all():
        raise ValueError("Non-finite subject track")
    return result


def estimate_correction(delta, signal, valid, width, speed):
    """Interpolate the correction using only eligible frames from this take."""
    if not np.any(valid):
        raise ValueError("Every take needs at least one calibration frame")
    x = np.asarray(signal, dtype=float)
    u = np.arange(len(x))[:, None]
    d = cdist(x, x, "sqeuclidean") / width**2
    t = cdist(u, u, "sqeuclidean")
    z = np.sqrt(3 * t) / speed
    kernel = (0.50 * (1 + z) * np.exp(-z)
              + 0.42 * np.exp(-0.5 * d - 0.5 * t / 180.0**2)
              + 0.08 * np.exp(-0.5 * t / 1.4**2))
    anchors = delta[valid]
    mean = anchors.mean(0)
    gram = kernel[valid][:, valid] + 0.023 * np.eye(len(anchors))
    coef = solve(gram, anchors - mean, assume_a="pos")
    return mean + kernel[:, valid] @ coef


def merge_registration(seq, photo, reference):
    """Keep the observation timing and estimate separate upper and lower residuals."""
    e, g, w = (reference[key] for key in ("e", "g", "W"))
    result, gaze, camera = e.copy(), g.copy(), w.copy()
    pose = photo["e"].astype(float)
    rot = Rotation.from_matrix(photo["W"][:, :3, :3] @ w[:, :3, :3].transpose(0, 2, 1))
    extrinsic = np.column_stack((rot.as_rotvec(), photo["W"][:, :3, 3] - w[:, :3, 3]))
    for i, (a, b) in enumerate(seq.ranges):
        s = slice(a, b)
        fit = ~seq.check[s]
        if not np.any(fit):
            raise ValueError("Cannot calibrate a take with no training views")
        if i < len(seq.split.segments) or i == len(seq.ranges) - 1:
            lower = np.hstack((e[s, 200:350], e[s, 350:382] / 3.0))
            upper = np.hstack((e[s, :200], g[s] / 6.0))
            diff = pose[s] - e[s]
            result[s, :200] += estimate_correction(diff[:, :200], upper, fit, 9.0, 5.0)
            result[s, 200:] += estimate_correction(diff[:, 200:], lower, fit, 8.0, 5.0)
            gaze[s] += estimate_correction(photo["g"][s] - g[s], upper, fit, 7.0, 5.0)
            features, scale = np.hstack((upper, lower)), 14.0
        else:
            result[s] = pose[s][fit].mean(0)
            features, scale = photo["W"][s, :3, :3].reshape(-1, 9), 0.2
            gaze[s] = g[s] + estimate_correction(photo["g"][s] - g[s], features, fit, 0.2, 4.0)
        bias = estimate_correction(extrinsic[s], features, fit, scale, 7.0)
        camera[s, :3, :3] = Rotation.from_rotvec(bias[:, :3]).as_matrix() @ w[s, :3, :3]
        camera[s, :3, 3] += bias[:, 3:]
    result[:, :350] = result[:, :350].clip(-3.5, 3.5)
    result[:, 350:382] = result[:, 350:382].clip(-14.0, 14.0)
    return dict(e=result, g=gaze.clip(-43.0, 43.0), W=camera, K=reference["K"])


def calibrated_registration(ctx, cap, render_driver, flow, predictions, output, steps=360):
    """Register with and without rendered residuals, then calibrate in actor space."""
    seq = cap.sequence
    predicted, gaze = cap.prediction_seeds(predictions)
    e = centered_expressions(seq, predicted)
    output = Path(output)
    paths = []
    for folder, weight in (("photo", 1.25), ("reference", 0.0)):
        paths.append(register_temporal_tracks(
            ctx, seq, render_driver, flow, seq.paths.motion_dir / "timing.npy", e, gaze,
            output / folder, steps=steps, photo_weight=weight, reg_weight=0.41, center_weight=0.17,
        ))
    with np.load(paths[0], allow_pickle=False) as photo, np.load(paths[1], allow_pickle=False) as ref:
        result = merge_registration(seq, dict(photo), dict(ref))
    if not all(np.isfinite(values).all() for values in result.values()):
        raise ValueError("Non-finite calibrated registration")
    np.savez(output / "tracks.npz", **result)
    return output / "tracks.npz"
