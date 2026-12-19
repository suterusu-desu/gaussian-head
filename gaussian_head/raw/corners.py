"""Calibrate negative smile from an optional frontal sweep after fitting the actor.

Begin at neutral and hold a closed-mouth downturn in the first half.
The second half is reserved for evaluation. To enable the result, set
calibration.corner_motion in the actor manifest to the new archive.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from ..volumetric.context import AssetContext, file_sha256
from ..volumetric.corner_motion import actor_hashes, validate_corners
from .corner_fit import fit, refine
from .lower import _controller
from .sweeps import FRAMES


def _average(rows):
    offset = rows - np.median(rows, axis=0)
    weights = 1.0 / (0.3 + np.linalg.norm(offset, axis=1))
    return np.average(rows, axis=0, weights=weights)


def _coordinates(points):
    across = points[:, 263] - points[:, 33]
    span = np.linalg.norm(across, axis=1)
    if np.any(span < 1.0):
        raise ValueError("Missing outer-eye scale")
    x = across / span[:, None]
    y = x[:, ::-1] * [-1.0, 1.0]
    axes = np.stack([x, y], axis=2) * (100.0 / span[:, None, None])
    center = (points[:, 33] + points[:, 263]) * 0.5
    return (points - center[:, None]) @ axes, axes, center, span


def _metrics(points):
    x, y = points.transpose(2, 0, 1)

    def mean(*ids):
        return y[:, ids].mean(1)

    edge = mean(61, 291, 78, 308)
    middle = mean(13, 14)
    return np.stack(
        [
            edge - middle,
            x[:, 291] - x[:, 61],
            y[:, 14] - y[:, 13],
            y[:, 61] - y[:, 291],
            mean(145, 374) - mean(159, 386),
            edge,
            middle,
            mean(107, 336, 55, 285, 66, 296),
            mean(70, 300, 46, 276),
        ],
        axis=1,
    )


def _poses(points, keyframes, poses):
    metric = _metrics(points)
    valid = metric[:, 4] > 0.78 * np.percentile(metric[:, 4], 65)
    neutral = np.flatnonzero(valid)[: max(10, round(len(points) * 0.083))]
    if len(neutral) < 10:
        raise ValueError("No open-eye neutral segment")
    rest = np.median(metric[neutral], axis=0)
    delta = metric - rest
    sealed = (delta[:, 2] < 1.1) & (np.abs(delta[:, 3]) < 3.5) & valid
    if sealed.sum() < 4:
        raise ValueError("No closed-mouth corner holds")
    amplitude = np.percentile(delta[sealed, 0], 90)
    peak = np.flatnonzero(sealed & (delta[:, 0] > 0.945 * amplitude))
    if amplitude < 1.0 or len(peak) < 4:
        raise ValueError("No downward corner excursion with a seal")
    low, high = np.isin(keyframes, neutral), np.isin(keyframes, peak)
    if low.sum() < 2 or high.sum() < 3:
        raise ValueError("Insufficient neutral or depressed key poses")
    difference = np.median(metric[peak], axis=0) - rest
    return neutral, peak, difference, _average(poses[high]) - _average(poses[low])


def observations(glr, gmr, tracked):
    """Normalize the tracking and registered landmark differential by neutral eye span."""
    full = tracked["xy"]
    if full.ndim != 3 or full.shape[1:] != (478, 2) or len(full) < 40 or len(full) % 2:
        raise ValueError("Expected a complete 478-point sweep")
    n = len(full) // 2
    points = np.asarray(full[:n], dtype=np.float64)
    lm = np.asarray(glr["lm"])
    xy = np.asarray(glr["xy"][:n], dtype=np.float64)
    sigma = np.asarray(glr["sigma"][:n])
    ok = glr["ok"][:n]
    index, poses = gmr["keyframes"], gmr["gmr"]
    if index.ndim != 1 or index.dtype.kind not in "iu" or poses.shape != (index.size, 383):
        raise ValueError("Invalid corner key poses")
    # prediction.keyframes also ranks fast transitions over the entire sweep.
    # Only its fixed cadence is independent of movement in the withheld half.
    keep = (index < n) & (index % 8 == 0)
    f, e = index[keep], poses[keep]
    if (
        lm.shape != (729,)
        or lm.dtype.kind not in "iu"
        or lm.min() < 0
        or xy.shape != (n, 729, 2)
        or sigma.shape != (n, 729)
        or (sigma < 0).any()
        or ok.shape != (n,)
        or not (ok == 1).all()
        or f.size < 5
        or f.min() < 0
        or (np.diff(f.astype(np.int64)) <= 0).any()
        or not all(np.isfinite(a).all() for a in (points, xy, sigma, e))
    ):
        raise ValueError("Invalid or incomplete registered corner observations")
    aligned, transform, center, span = _coordinates(points)
    neutral, peak, target, pose = _poses(aligned, f, e)
    landmarks = (xy - center[:, None]) @ transform
    rest = np.median(landmarks[neutral], axis=0)
    residual = landmarks[peak] - rest
    shift = np.median(residual, axis=0)
    uncertainty = sigma[peak] * 100.0 / span[peak, None]
    spread = np.median(np.abs(residual - shift), axis=0)
    noise = np.hypot(np.median(uncertainty, axis=0), spread.mean(1))
    intrinsic = np.asarray(gmr["K"], dtype=np.float64)
    if intrinsic.ndim == 3:
        if len(intrinsic) < n:
            raise ValueError("Missing intrinsics for the calibration interval")
        intrinsic = intrinsic[neutral[0]]
    return {
        "lm": lm,
        "rest": rest,
        "shift": shift,
        "noise": noise,
        "target": target,
        "pose": pose,
        "image": np.median(xy[neutral], axis=0),
        "sigma": np.median(sigma[neutral], axis=0),
        "span": np.median(span[neutral]),
        "K": intrinsic,
    }


def _camera(rig, data):
    """Estimate only the neutral projection. The recovered displacement scale is actor-relative."""
    K = data["K"]
    lm = data["lm"]
    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or min(K[0, 0], K[1, 1]) <= 0
        or not np.allclose(K[2], (0.0, 0.0, 1.0))
        or lm.max() >= len(rig.V_rest)
    ):
        raise ValueError("Invalid neutral projection")
    full = rig.V_rest_np[lm].astype(np.float64)
    scale = data["span"]
    use = rig.G["skin_exterior"][lm] & (data["rest"][:, 1] < 60.0) & (data["sigma"] < 0.05 * scale)
    if use.sum() < 40:
        raise ValueError("Insufficient neutral skin landmarks")
    X, target = full[use], data["image"][use]
    ok, rotation, translation = cv.solvePnP(X, target, K, None, flags=cv.SOLVEPNP_SQPNP)
    if not ok:
        raise ValueError("Cannot register neutral face")
    params = np.r_[rotation.ravel(), translation.ravel()]
    sigma = np.maximum(data["sigma"][use], 0.005 * scale)
    for _ in range(10):
        uv, jac = cv.projectPoints(X, params[:3], params[3:], K, None)
        error = uv[:, 0] - target
        weight = 1.0 / (sigma * np.sqrt(1.0 + (error**2).sum(1) / (0.015 * scale) ** 2))
        w = np.repeat(np.sqrt(weight), 2)
        step = np.linalg.lstsq(jac[:, :6] * w[:, None], -error.ravel() * w, rcond=None)[0]
        params += step
        if np.linalg.norm(step) < 1.0e-7:
            break
    W = np.eye(4)
    W[:3, :3] = cv.Rodrigues(params[:3])[0]
    W[:3, 3] = params[3:]
    depth = full @ W[2, :3] + W[2, 3]
    if (
        not np.isfinite(W).all()
        or depth.min() <= 0
        or W[2, 2] < 0.8
        or np.median(np.linalg.norm(error, axis=1)) > 0.06 * scale
    ):
        raise ValueError("Unreliable or oblique neutral registration")
    return W, K


@torch.no_grad()
def calibrate(net, actions, glr, gmr, tracked):
    """Return optional CPU-calibrated actions, leaving model, inputs and RNG untouched."""
    if not hasattr(net, "articulate") or net.A.r.V_rest.device.type != "cpu":
        raise ValueError("Expected a fitted CPU Dental response")
    if "corner_depression" in actions or "corner_companion" in actions:
        raise ValueError("Calibrate from the unmodified lower-face controls")
    data = observations(glr, gmr, tracked)
    W, K = _camera(net.A.r, data)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        c = _controller(actions)
        closed = fit(net, c, data, W, K, lower=True)
        upper = fit(net, c, data, W, K, lower=False)
        fields = refine(net, c, data, W, K, closed, 0.78 * upper)
    finally:
        torch.set_num_threads(previous)
    validate_corners(fields)
    return fields


def _receipt(ctx, sweep):
    if sweep.name != "corners":
        raise ValueError("Expected the corners study from raw.sweeps")
    meta = json.loads((sweep.parent / "inputs.json").read_text(encoding="utf-8"))
    hashes = actor_hashes(ctx)
    if any(meta.get(k) != v for k, v in hashes.items()):
        raise ValueError("Study belongs to a different subject or rest mesh")
    source = Path(meta["source"]["corners"])
    if not source.is_absolute():
        source = sweep.parent / source
    digest = file_sha256(source)
    if digest != meta["sha256"]["corners"]:
        raise ValueError("Corner study source has changed")
    return {**hashes, "source_sha256": digest}


def run(actor, sweep, output):
    """Write an opt-in sidecar. The actor manifest and its action bank are unchanged."""
    from ..volumetric.loader import restore_volumetric_model

    sweep, output = Path(sweep).resolve(), Path(output)
    if output.exists():
        raise FileExistsError(output)
    ctx = AssetContext.from_json(actor)
    hashes = _receipt(ctx, sweep)
    if ctx.actions is None or ctx.checkpoint is None:
        raise ValueError("A fitted checkpoint and lower-face actions are required")
    with np.load(ctx.actions, allow_pickle=False) as bank:
        actions = dict(bank)
    with (
        np.load(sweep / "tracked.npz", allow_pickle=False) as tracked,
        np.load(sweep / "glr.npz", allow_pickle=False) as glr,
        np.load(sweep / "gmr.npz", allow_pickle=False) as gmr,
    ):
        if len(tracked["xy"]) != FRAMES or len(glr["ok"]) != FRAMES:
            raise ValueError("Incomplete corner study")
        net = restore_volumetric_model(ctx, device="cpu").eval().requires_grad_(False)
        fields = calibrate(net, actions, glr, gmr, tracked)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("xb") as handle:
        np.savez(handle, **fields, **hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", required=True, type=Path)
    parser.add_argument("--sweep", required=True, type=Path, help="Path to sweeps/corners")
    parser.add_argument("--output", required=True, type=Path, help="New corner_motion calibration archive")
    args = parser.parse_args()
    run(args.actor, args.sweep, args.output)


if __name__ == "__main__":
    main()
