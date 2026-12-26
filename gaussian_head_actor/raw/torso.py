"""Fit independent, head-relative collar rotations and translations on training frames.

Track [yaw, pitch, roll, dx, dy, dz] in yxz degrees and millimetres about
the runtime collar pivot. A pose is attached only to the recorded dynamics.
Unobserved close-ups, stereo holds and interactive orbits stay at identity.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..volumetric.context import AssetContext
from ..volumetric.skin_neck import bind_body
from ..volumetric.train.capture import RegisteredCapture
from ..volumetric.train.data import SplitSpec

PIVOT = np.array([5.0, 58.0, 8.0])
MAX_POSE = np.array([26.0, 12.0, 10.0, 18.0, 20.0, 12.0])


def _sides(frame, start=545):
    """Warm skin boundaries against the dark garment or hair, in full image coordinates."""
    rgb = frame[start:].astype(np.int16)
    red, green, blue = rgb.transpose(2, 0, 1)
    skin = (red - blue > 23) & (red > 68) & (red - green > 7)
    clean = median_filter(skin.astype(np.uint8), size=3)
    sides = np.stack(
        [
            np.argmax(clean, axis=1),
            frame.shape[1] - 1 - np.argmax(clean[:, ::-1], axis=1),
        ],
        axis=1,
    )
    valid = (clean.sum(1) >= 15) & (sides[:, 1] - sides[:, 0] < frame.shape[1] - 12)
    if valid.sum() < 30:
        return None
    y = np.arange(len(clean))
    filled = np.stack(
        [np.interp(y, y[valid], column[valid]) for column in sides.T], axis=1
    )
    return gaussian_filter1d(filled, 1.6, axis=0, mode="nearest")


def _project(x, w, k):
    p = (x @ w[:3, :3].T + w[:3, 3]) @ k.T
    return p[:, :2] / p[:, 2:]


def _move(x, influence, pose):
    rotation = Rotation.from_euler("yxz", pose[:3], degrees=True).as_matrix()
    return x + influence[:, None] * ((x - PIVOT) @ (rotation - np.eye(3)).T + pose[3:])


def _carrier(path):
    """Compute the same head/collar influence as the runtime on free-space samples."""
    with np.load(path) as f:
        x, q, s, o, c = [f[key].astype("f") for key in "xqsoc"]
        label = np.where(
            np.arange(len(x)) >= int(f["count"]), 1, np.where(f["kind"] == 0, 0, 2)
        )
    keep = x[:, 1] > 57.0
    x = x[keep]
    body = bind_body(
        SimpleNamespace(x=torch.from_numpy(x), part=torch.from_numpy(label[keep]))
    )
    alpha = np.zeros(len(x), "f")
    alpha[body.ix.numpy()] = body.weight[:, 0].numpy()
    rotation = Rotation.from_quat(q[keep][:, [1, 2, 3, 0]]).as_matrix().astype("f")
    safety = _basis(
        x[body.ix.numpy()], body.gradient[:, 0].numpy(), body.weight[:, 0].numpy()
    )
    return (x, rotation * s[keep, None, :], o[keep], c[keep], alpha), safety


def _anchors(carrier, w, k, im):
    """Ray-composite inward profile samples and back-project the measured contour."""
    edge = _sides(im)
    if edge is None:
        raise ValueError("Neutral capture has no visible shoulder profile")
    x, axes, opacity, color, weight = carrier
    v = x @ w[:3, :3].T + w[:3, 3]
    uv = _project(x, w, k)
    visible = np.flatnonzero(
        (opacity > 0.015)
        & (uv[:, 1] > 515)
        & (uv[:, 1] < 755)
        & (uv[:, 0] > -20)
        & (uv[:, 0] < 740)
    )
    if len(visible) < 12:
        raise ValueError("No projected shoulder support")
    coords = uv[visible]
    depth = v[visible, 2]
    perspective = np.tile(np.eye(2, 3, dtype="f"), (len(coords), 1, 1))
    perspective[:, :, 2] = -v[visible, :2] / depth[:, None]
    perspective *= np.array([k[0, 0], k[1, 1]])[None, :, None] / depth[:, None, None]
    j = perspective @ w[:3, :3] @ axes[visible]
    cov = j @ j.transpose(0, 2, 1) + np.eye(2, dtype="f") * 0.15
    inv = np.linalg.inv(cov)
    tree = cKDTree(coords)
    out = []
    for side in (0, 1):
        y = np.arange(549, 718)
        u = edge[y - 545, side]
        inward = np.array([1.0, 2.5, 4.0]) * (1.0 - 2.0 * side)
        pixels = np.stack([u, y], 1)
        query = (
            pixels[:, None, :]
            + np.column_stack([inward, np.zeros(len(inward))])[None, :, :]
        ).reshape(-1, 2)
        _, ids = tree.query(query, k=min(145, len(coords)))
        ids = np.take_along_axis(ids, np.argsort(depth[ids], axis=1), axis=1)
        d = coords[ids] - query[:, None]
        power = np.einsum("nki,nkij,nkj->nk", d, inv[ids], d)
        loc = visible[ids]
        a = np.clip(opacity[loc] * np.exp(-0.5 * power), 0.0, 0.999)
        transmission = np.concatenate(
            [np.ones_like(a[:, :1]), np.cumprod(1.0 - a[:, :-1], axis=1)], 1
        )
        chroma = np.clip(color[loc, 0] - color[loc, 2], 0.02, 0.55)
        mass = (a * transmission * chroma).reshape(len(y), -1)
        norm = mass.sum(1)
        mass /= np.maximum(norm[:, None], 1e-6)
        z = (depth[ids].reshape(len(y), -1) * mass).sum(1)
        g = (weight[loc].reshape(len(y), -1) * mass).sum(1)
        world = (
            np.column_stack([pixels, np.ones(len(pixels))])
            @ np.linalg.inv(k).T
            * z[:, None]
            - w[:3, 3]
        ) @ w[:3, :3]
        keep = (g > 0.11) & (norm > 0.078) & (world[:, 1] > 95.0)
        out.append(np.column_stack((world, g, np.full(len(y), side)))[keep])
    return np.concatenate(out)


def _side_residual(anchors, pose, w, k, observed):
    xyz, g, side = anchors[:, :3], anchors[:, 3], anchors[:, 4].astype(int)
    p = _move(xyz, g, pose)
    x, y = _project(p, w, k).T
    row = y - 545
    ix = np.clip(np.floor(row).astype(int), 0, len(observed) - 2)
    t = (row - ix).clip(-4.0, 4.0)
    a, b = observed[ix, side], observed[ix + 1, side]
    d = b - a
    residual = (x - (a + t * d)) / np.sqrt(1.0 + d * d)
    confidence = np.clip((728.0 - y) / 15.0, 0.0, 1.0) * np.clip(
        (y - 576.0) / 20.0, 0.0, 1.0
    )
    return confidence * residual, confidence


def _solve(anchors, w, k, obs, prior, tight=False):
    """Fit robust normal distances with a weak anatomical prior near the throat."""
    spine = np.array(
        [
            [-16.0, 108.0, -34.0],
            [5.0, 111.0, -40.0],
            [24.0, 109.0, -34.0],
            [5.0, 124.0, -39.0],
        ]
    )
    hold = np.array([0.32, 0.27, 0.32, 0.42])
    sigma = (
        np.array([1.65, 1.75, 1.45, 1.65, 1.45, 1.3])
        if tight
        else np.array([8.0, 5.0, 5.0, 4.0, 9.0, 3.0])
    )

    def objective(pose):
        diff, weight = _side_residual(anchors, pose, w, k, obs)
        support = (len(weight) / max(weight.sum(), 1.0)) ** 0.5
        normal = diff * np.sqrt(2.0 / (1.0 + np.sqrt(1.0 + (diff / 4.0) ** 2)))
        neck = (_move(spine, hold, pose) - spine) / [4.0, 3.0, 6.0]
        return np.r_[
            normal * support * 0.53, (pose - prior) / sigma * 6.0, neck.ravel() * 2.0
        ]

    fit = least_squares(
        objective,
        np.clip(prior, -MAX_POSE, MAX_POSE),
        bounds=(-MAX_POSE, MAX_POSE),
        max_nfev=20,
        ftol=0.00005,
        x_scale="jac",
    )
    return fit.x


def _basis(x, g, weights):
    """Point terms for det(I + w*D + (D*x + t) grad(w)^T), where D=R-I."""
    p = np.c_[x - PIVOT, np.ones(len(x))]
    h = (g[:, :, None] * p[:, None, :]).reshape(len(x), 12)
    w = weights[:, None]
    return np.column_stack([h, h * w, h * w * w, w * (1 - w)]).astype("f")


def _coefficients(poses):
    """Rotation and translation terms of the exact collar Jacobian determinant."""
    eye = np.eye(3)
    d = Rotation.from_euler("yxz", poses[:, :3], degrees=True).as_matrix() - eye
    tr = np.trace(d, axis1=1, axis2=2)
    linear = tr[:, None, None] * eye - d
    quadratic = np.cross(d[:, [1, 2, 0], :], d[:, [2, 0, 1], :]).transpose(0, 2, 1)
    rigid = np.concatenate((d, poses[:, 3:, None]), axis=2)
    return np.column_stack(
        [m.reshape(len(poses), 12) for m in (rigid, linear @ rigid, quadratic @ rigid)]
        + [tr]
    )


def _minimum(basis, poses):
    """Evaluate every supported 3D collar point, bounded-memory batches."""
    indices = []
    values = []
    for batch in np.array_split(poses, max(1, (len(poses) + 47) // 48)):
        jac = basis @ _coefficients(batch).astype("f").T
        lowest = jac.argmin(axis=0)
        indices.append(lowest)
        values.append(1 + jac[lowest, np.arange(len(lowest))])
    return np.concatenate(values), np.concatenate(indices)


def _protect(basis, poses):
    """Project the track onto non-collapsing deformations, regularize within this clip."""
    p = poses.copy()
    scale = np.array([3.0, 2.5, 2.0, 4.0, 4.0, 3.0])
    eps = 0.005 * np.eye(6)
    active = np.arange(len(p))
    for _ in range(6):
        det, index = _minimum(basis, p[active])
        bad = det < 0.40
        active = active[bad]
        if not len(active):
            break
        x = p[active]
        grad = np.stack(
            [
                np.sum(
                    (_coefficients(x + d) - _coefficients(x - d)) * basis[index[bad]],
                    axis=1,
                )
                / 0.01
                for d in eps
            ],
            axis=1,
        )
        direction = grad * scale**2
        factor = (0.425 - det[bad]) / np.maximum(1e-6, np.sum(direction * grad, axis=1))
        p[active] += direction * factor[:, None]
    y = poses + gaussian_filter1d(p - poses, 1.6, axis=0, mode="nearest")
    # Keep a safety margin under temporal filtering and around angle wrap.
    for _ in range(5):
        low, _ = _minimum(basis, y)
        if low.min() >= 0.33:
            return y, low.min()
        factor = np.minimum(1.0, 0.63 / np.maximum(1.0 - low, 0.01))
        y *= factor[:, None]
    raise ValueError("Could not keep the torso deformation orientation-preserving")


def _camera_prior(ref, w, baseline):
    """Weak relative motion prior within one take, evaluated on training frames only."""
    d = w[:3, :3].T @ ref[:3, :3]
    r = Rotation.from_euler("yxz", baseline[:3], degrees=True).as_matrix()
    angle = Rotation.from_matrix(d @ r).as_euler("yxz", degrees=True)
    offset = d @ (PIVOT + baseline[3:]) + w[:3, :3].T @ (ref[:3, 3] - w[:3, 3]) - PIVOT
    deviation = np.r_[angle, offset] - baseline
    return np.clip(
        baseline + deviation * np.array([0.41, 0.90, 0.85, 0.36, 0.53, 0.05]),
        -MAX_POSE,
        MAX_POSE,
    )


def _interpolate(ids, poses, start, stop):
    """Reconstruct missing frames and soften the track without crossing a cut."""
    time = np.arange(start, stop)
    values = np.stack(
        [np.interp(time, ids, col) for col in np.asarray(poses).T], axis=1
    )
    return gaussian_filter1d(values, 2.5, axis=0, mode="nearest")


def _register(carrier, scene, neutral, images, W, K, check, split, n):
    if not np.array_equal(split.dyn_check(), check[: len(split.dyn_check())]):
        raise ValueError("Rejected inconsistent validation labels")
    if len(split.segments) != 5:
        raise ValueError("Expected four dynamics and one close-up")
    carrier, basis = carrier
    result = np.zeros((n, 6), "f")
    candidates = split.neutral_train()
    for take, (start, stop) in enumerate(split.segments[:4]):
        ids = np.flatnonzero(~check[start:stop]) + start
        if len(ids) < 3:
            raise ValueError(f"Insufficient training frames for take {take + 1}")
        ref = W[
            ids[
                np.argmin(
                    np.linalg.norm(
                        W[ids, :3, :3] - np.median(W[ids, :3, :3], axis=0), axis=(1, 2)
                    )
                )
            ]
        ]
        dist = np.linalg.norm(scene["W"][candidates, :3, :3] - ref[:3, :3], axis=(1, 2))
        j = candidates[np.argmin(dist)]
        anchors = _anchors(carrier, scene["W"][j], scene["K"][j], neutral[j])
        if min((anchors[:, 4] == i).sum() for i in (0, 1)) < 12:
            raise ValueError(f"Insufficient shoulder support in neutral frame {j}")
        observations = {i: _sides(images[i]) for i in ids}
        ids = np.array([i for i in ids if observations[i] is not None])
        if len(ids) < 3:
            raise ValueError(f"No supported collar in take {take + 1}")
        # Establish the absolute take bias from several independent silhouettes.
        # Remove weak relative camera offsets before pooling.
        keys = ids[np.linspace(0, len(ids) - 1, min(14, len(ids))).astype(int)]
        zero = np.zeros(6)
        offsets = []
        for i in keys:
            est = _solve(anchors, W[i], K[i], observations[i], zero)
            offsets.append(est - _camera_prior(ref, W[i], zero))
        baseline = np.median(offsets, axis=0)

        raw = []
        for i in ids:
            prior = _camera_prior(ref, W[i], baseline)
            raw.append(_solve(anchors, W[i], K[i], observations[i], prior, tight=True))
        track = _interpolate(ids, raw, start, stop)
        result[start:stop], min_det = _protect(basis, track)
        errors = []
        for i in ids:
            record = []
            for pose in (zero, result[i]):
                d, weight = _side_residual(anchors, pose, W[i], K[i], observations[i])
                record.append(np.abs(d).sum() / max(weight.sum(), 1.0))
            errors.append(record)
        print(
            "take",
            take + 1,
            "neutral",
            j,
            "anchors",
            len(anchors),
            "observed",
            len(ids),
            "min det",
            round(float(min_det), 3),
            "training profile px (rest, fitted)",
            np.mean(errors, 0).round(2),
            "median",
            np.median(raw, 0).round(2),
            "max step",
            np.abs(np.diff(result[start:stop], axis=0)).max().round(3),
            flush=True,
        )
    return result


def estimate(ctx, source):
    """Use registered cameras if available, or raw observation cameras before fitting."""
    path = Path(source)
    if ctx.rest_mesh is None:
        raise ValueError("Set rest_mesh to the attached field.npz")
    if path.is_dir():
        split = SplitSpec()
        frames = np.load(path / "training.npy", mmap_mode="r")
        with np.load(path / "scene.npz") as sc:
            scene = {"W": sc["W"], "K": sc["K"]}
        with np.load(path / "measure/observations.npz") as obs:
            W = obs["camera"]
            K = np.tile(obs["K"], (len(W), 1, 1))
            check = obs["check"]
        n = len(W)
        for i in range(1, 5):
            with np.load(path / f"measure/held{i}.npz") as obs:
                n += len(obs["camera"])
    else:
        capture = RegisteredCapture.from_json(path)
        seq = capture.sequence
        frames = seq.source
        scene = {"W": seq.scene["W"], "K": seq.scene["K"]}
        W, K, check, split, n = capture.W, capture.K, seq.check, seq.split, seq.size
    dyn = split.segments[-1][1]
    if (
        len(frames) != dyn + split.neutral_count
        or frames.shape[1:] != (720, 720, 3)
        or frames.dtype != np.uint8
    ):
        raise ValueError("Expected calibrated RGB frames followed by the neutral orbit")
    if (
        check.dtype != np.bool_
        or len(W) < dyn
        or not np.isfinite(W).all()
        or not np.isfinite(K).all()
    ):
        raise ValueError("Invalid measured camera track or split")
    result = _register(
        _carrier(ctx.rest_mesh), scene, frames[dyn:], frames, W, K, check, split, n
    )
    if not np.isfinite(result).all() or np.any(np.abs(result) > 40):
        raise ValueError("Unsafe torso registration")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument(
        "capture", type=Path, help="Registered capture JSON or raw capture directory"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(2)
    result = estimate(AssetContext.from_json(args.actor), args.capture)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.save(f, result, allow_pickle=False)
    print("Saved", args.out, result.shape)


if __name__ == "__main__":
    main()
