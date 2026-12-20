# SPDX-License-Identifier: MIT
"""Optional multiview skin calibration on an existing full-head actor.

The GPU pass uses the adjoint of the actual splat compositor. For every
Gaussian i, it measures sum_p visibility_ip * [photo_p, 1]. Occluded
Gaussians get zero evidence, including behind the cheek and inside the jaw.
Fit the pose-dependent material and the neutral angular residual on CPU.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from ..volumetric.context import AssetContext, file_sha256
from ..volumetric.raster import T, project
from ..volumetric.skin_support import basis, directional_basis
from ..volumetric.train.capture import RegisteredCapture
from .pipeline import _write


def schedule(seq):
    """Measured training rows only, including both neutral orbits."""
    neutral = [seq.size + int(i) for i in seq.split.neutral_train() if i == 0 or (i >= 26 and i % 2 == 0)]
    moving = [
        int(i) for k, stride in enumerate((8, 4, 3, 3, 7, 2, 1, 1), start=1)
        for i in seq.training(k)[::stride]
    ]
    if not neutral or not moving or seq.check[moving].any():
        raise ValueError("Need separate moving and neutral training photographs")
    return np.array(neutral + moving)


def _visibility(A, field, mask, W, K, photo):
    x, cov, o, c = (v.detach() for v in field)
    with torch.enable_grad():
        tags = mask.float()[:, None].expand(-1, 4).contiguous().requires_grad_(True)
        _, alpha, projected, _ = project(
            x, None, None, o, c, W, K, A.bg, 720, A.eps, tags, cov=cov
        )
        raw = T(np.array(photo, copy=True)) / 255.
        # Only use contributions dominated by this surface. Do not infer
        # reflectance from uncertain mattes, eye whites or the mouth cavity.
        inside = (projected.detach()[:, :, 0] > .68) & (alpha[:, :, 0] > .99)
        valid = inside & ((raw[:, :, 0] - raw[:, :, 2]) > .045) & (raw[:, :, 0] > .19)
        values = torch.cat([raw, torch.ones_like(raw[:, :, :1])], 2)
        return torch.autograd.grad(projected, tags, valid[:, :, None] * values)[0]


def _source(actor, capture):
    ctx = AssetContext.from_json(actor)
    if "skin_support" in ctx.calibration or "skin_recovery" not in ctx.calibration:
        raise ValueError("Expected the original full-head actor with skin recovery")
    cap = RegisteredCapture.from_json(capture)
    if cap.torso is None or not ctx.asset_root or not ctx.checkpoint or not ctx.actions:
        raise ValueError("Need registered torso motion and a completed actor")
    if Path(cap.sequence.paths.scene_npz).resolve() != (ctx.asset_root / "capture/scene.npz").resolve():
        raise ValueError("Actor and capture belong to different runs")
    inputs = [ctx.checkpoint, ctx.actions, capture, cap.driver, cap.sequence.paths.scene_npz]
    return ctx, cap, np.asarray([file_sha256(p) for p in inputs])


def gather(actor, capture, folder):
    from ..volumetric.stage import VolumetricStage

    ctx, cap, hashes = _source(actor, capture)
    folder.mkdir(parents=True, exist_ok=False)
    seq = cap.sequence
    rows = schedule(seq)
    stage = VolumetricStage(ctx, fade=False, base=0)
    A = stage.A
    x, y, z = A.x.unbind(1)
    mask = (A.part == 0) & (y > 6) & (y < 154) & (z < 25)
    ids = torch.where(mask)[0]
    w0, k0 = seq.scene["W"], seq.scene["K"]
    e0, g0 = np.zeros(383, "f"), np.zeros(2, "f")
    points = stage.field(e0, g0, w0[0])[0][ids].cpu().numpy()
    grid = np.unique(np.round(points / 12.) * 12., axis=0)
    seed = cKDTree(points).query(grid)[1]
    probes = ids[torch.as_tensor(np.unique(seed), device=x.device)]
    observations = np.lib.format.open_memmap(
        folder / "observed.npy", mode="w+", dtype=np.float16, shape=(len(rows), len(ids), 7)
    )
    motion, views = [], []
    for j, i in enumerate(rows):
        if i >= seq.size:
            t = i - seq.size
            W, K = w0[t], k0 if k0.ndim == 2 else k0[t]
            e, g, pose = e0, g0, None
        else:
            W, K, e, g, pose = cap.W[i], cap.K[i], cap.e[i], cap.g[i], cap.torso[i]
        field = stage.field(e, g, W, pose)
        motion.append(field[0][probes].cpu().numpy())
        views.append(-W[2, :3])
        data = _visibility(A, field, mask, stage.W, T(K), seq.image(i))[ids]
        observations[j] = torch.cat([data, field[3][ids]], 1).half().cpu().numpy()
    observations.flush()
    np.savez(folder / "chart.npz", ids=ids.cpu().numpy(), probes=probes.cpu().numpy(), points=points,
             rest=A.x[ids].cpu().numpy(), motion=np.stack(motion), views=np.stack(views),
             rows=rows, neutral=rows >= seq.size, hashes=hashes,
             observed=file_sha256(folder / "observed.npy"))


def _cover(X, count, tolerance=0.):
    selected = [0]
    distance = np.full(len(X), np.inf)
    while len(selected) < count:
        distance = np.minimum(distance, np.sum((X - X[selected[-1]])**2, axis=1))
        if distance.max() <= tolerance**2:
            break
        selected.append(int(distance.argmax()))
    return X[selected]


def features(chart):
    # Nine displacement modes measured on a sparse canonical skin grid, in
    # RMS mm. Gaze, camera pose and absolute head rotation are not inputs.
    x, y, z = chart["motion"][0].T
    use = (y > 34) & (y < 115) & (z < -45) & (np.abs(x - 4) < 48)
    if use.sum() < 9:
        raise ValueError("Insufficient moving skin support")
    points = chart["motion"][:, use]
    center = points[0]
    delta = (points - center).reshape(len(points), -1)
    _, _, axes = np.linalg.svd(delta, full_matrices=False)
    proj = (axes[:9] / np.sqrt(use.sum())).astype("f")
    q = delta @ proj.T
    centers = _cover(q, 22)
    if len(centers) != 22:
        raise ValueError("Too few distinct jaw and smile poses")
    B = basis(torch.from_numpy(q), torch.from_numpy(centers)).numpy()
    sites = _cover(np.column_stack([q / 3.6, chart["views"] / .57]), 164, .19)
    gram = np.exp(-.5 * np.sum((sites[:, None] - sites[None])**2, axis=-1))
    precision = np.linalg.inv(gram + .013 * np.eye(len(gram)))
    return B, dict(probe=chart["probes"][use], center=center, proj=proj, centers=centers,
                   sites=sites, precision=precision.astype("f"))


def regression(B, samples):
    """Robust ridge regression. Samples are premultiplied RGB and visible mass."""
    photo = samples[:, :, :3] / np.maximum(samples[:, :, 3:4], 1.e-6)
    mass = np.maximum(0., samples[:, :, 3])
    weight = np.sqrt(mass) * np.minimum(mass / .04, 1.)
    confidence = weight.sum(1)
    weight /= np.maximum(confidence[:, None], .0001)
    ridge = np.eye(B.shape[1], dtype="f") * .009
    ridge[0, 0] = 1.e-6
    for _ in range(2):
        Xt = B.T[None] * weight[:, None]
        coeff = np.linalg.solve(Xt @ B + ridge, Xt @ photo)
        error = (photo - B @ coeff).mean(2)
        weight *= np.minimum(1., .054 / np.maximum(np.abs(error), .0001))
    return coeff, confidence


def solve(chart, obs):
    if len(chart["ids"]) < 32 or obs.shape != (len(chart["rows"]), len(chart["ids"]), 7):
        raise ValueError("Invalid optical measurement layout")
    B, result = features(chart)
    # Fit only neutral view variation. Reuse real material detail, without
    # allowing unrelated expression residuals to rotate into a profile.
    neutral = chart["neutral"]
    H = directional_basis(torch.from_numpy(chart["views"][neutral])).numpy().astype(float)
    inv = np.linalg.solve(H.T @ H + .03 * np.eye(9), H.T)
    colors = obs[neutral, :, 4:].reshape(len(H), -1)
    result["lighting"] = inv.astype("f") @ colors.astype("f")
    points = chart["points"]
    coeff = np.empty((len(points), B.shape[1], 3), "f")
    conf = np.empty(len(points), "f")
    for start in range(0, len(points), 4096):
        s = slice(start, start+4096)
        values = np.ascontiguousarray(obs[:, s, :4].transpose(1, 0, 2), dtype="f")
        coeff[s], conf[s] = regression(B, values)
    # Fill sparsely observed Gaussians from local photographic support.
    tree = cKDTree(points)
    out = np.empty_like(coeff)
    for start in range(0, len(points), 4096):
        s = slice(start, start+4096)
        d, ix = tree.query(points[s], 32)
        weights = np.exp(-.5 * (1.5 * d / d[:, -1:].clip(.8, 6.))**2) * (conf[ix] / 8.).clip(.001, 1.)
        weights /= weights.sum(1, keepdims=True).clip(1.e-6)
        nearby = np.einsum("ij,ijmk->imk", weights, coeff[ix])
        w = (conf[s] / 23.).clip(0., 1.)[:, None, None]
        out[s] = nearby + w*w*(3.-2.*w) * (coeff[s] - nearby)
    result["material"] = np.ascontiguousarray(out.transpose(1, 0, 2).reshape(len(B.T), -1))
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Non-finite skin fit")
    return result


def driver_support(drivers):
    """Estimate the tightest linear relationships between lower-face controls.

    Distance to individual frames penalizes valid interpolation between
    exposures. Instead use the least-varying 5% of directions in the
    measured 182-D driver. Allow five times the observed scatter, with
    a minimum tolerance for numerical error and quiet performances.
    """
    if (drivers.ndim != 2 or drivers.shape[1] != 182 or len(drivers) < 182
            or not np.isfinite(drivers).all()):
        raise ValueError("Need at least 182 finite lower-face training drivers")
    center = drivers.mean(axis=0, dtype=np.float64)
    delta = drivers - center
    _, _, axes = np.linalg.svd(delta, full_matrices=False)
    normal = axes[-9:]
    scatter = np.linalg.norm(delta @ normal.T, axis=1).max()
    return dict(driver_center=center.astype("f"),
                driver_normal=(normal / max(.20, 5. * scatter)).astype("f"))


def fit(actor, capture, folder, out):
    from ..volumetric.loader import restore_volumetric_model
    from .actuation_motion import regularize_jaw
    from .controls import verify
    from .diagonal_gaze import down_follow

    ctx, cap, hashes = _source(actor, capture)
    with np.load(folder / "chart.npz", allow_pickle=False) as data:
        chart = dict(data)
    if (not np.array_equal(hashes, chart["hashes"])
            or not np.array_equal(schedule(cap.sequence), chart["rows"])
            or str(chart["observed"]) != file_sha256(folder / "observed.npy")):
        raise ValueError("Skin measurements belong to a different run or changed")
    obs = np.load(folder / "observed.npy", mmap_mode="r", allow_pickle=False)
    result = solve(chart, obs)
    # The GNM code can be novel even for familiar surface displacements.
    # Use every measured lower-face driver in the training split.
    result.update(driver_support(cap.e[~cap.sequence.check, 200:382]))
    with np.load(ctx.actions, allow_pickle=False) as bank:
        actions = dict(bank)
    net = restore_volumetric_model(ctx, device="cpu").eval().requires_grad_(False)
    actions.update(regularize_jaw(net.A.r, actions))
    actions["gaze_follow"] = down_follow(cap, actions["gaze_follow"])
    out.mkdir(parents=True, exist_ok=False)
    support = out / "skin.npz"
    np.savez(support, checkpoint=hashes[0], ids=chart["ids"], rest=chart["rest"], **result)
    target = out / "actions.npz"
    np.savez(target, **actions)
    verify(target)
    _write(out / "fit.json", dict(rows=chart["rows"].tolist(), source=hashes.tolist(),
                                  skin=file_sha256(support), actions=file_sha256(target)))
    dst = replace(ctx, calibration=dict(ctx.calibration, skin_support=support), actions=target)
    _write(out / "actor.json", asdict(dst))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("gather", "fit"))
    p.add_argument("actor", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    paths = (args.actor.resolve(), args.capture.resolve(), args.folder.resolve())
    if args.phase == "gather":
        gather(*paths)
    elif args.out:
        fit(*paths, args.out.resolve())
    else:
        p.error("fit requires --out")
