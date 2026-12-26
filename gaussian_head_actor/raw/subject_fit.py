"""Fit neutral identity, expression and pose, then recover a shell-preserving actor basis."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

from ..volumetric.base_rig import rodrigues
from .geometry import align_similarity, project, triangulate


def anchors(v, indices, weights):
    return (v[indices] * weights[..., None]).sum(1)


def initialize(v, xy, weight, W, K):
    """Bootstrap a metric pose without any stored actor transform or fitted coefficients."""
    xyz, quality = triangulate(xy, weight, W, K)
    influence = quality.copy()
    for _ in range(4):
        R, t = align_similarity(v, xyz, influence)
        error = np.linalg.norm(v @ R + t - xyz, axis=1)
        influence = quality / (1 + (error / 6) ** 2)
    scale = np.linalg.norm(R[0])
    if not .4 < scale < 1.8:
        raise ValueError(f"Unexpected head scale {scale:.3f}. Check scene units and face tracks")
    center = np.average(v, axis=0, weights=quality)
    x = v - center

    def pose(params):
        return Rotation.from_rotvec(params[:3]).as_matrix() * np.exp(params[3]), params[4:]

    def loss(params):
        matrix, shift = pose(params)
        return ((project(x @ matrix + shift, W, K) - xy) * np.sqrt(weight[..., None])).ravel()

    init = np.r_[Rotation.from_matrix(R / scale).as_rotvec(), np.log(scale), center @ R + t]
    result = least_squares(loss, init, loss="soft_l1", f_scale=6.0, x_scale="jac", max_nfev=100)
    R, t = pose(result.x)
    return R, t - center @ R


def _robust(x, scale):
    return 2 * scale**2 * (torch.sqrt(1 + (x / scale).square()) - 1)


def fit_neutral(model, groups, indices, weights, W, K, xy, confidence, cloud, *, device, steps, seed_steps):
    """Two-pass metric GNM registration with reprojection and bidirectional surface constraints."""
    origin = np.array([0., 300., 100.])
    mean = model["template_vertex_positions"] * 1000.0 - origin
    R, t = initialize(anchors(mean, indices, weights), xy, confidence, W, K)
    scale = np.linalg.norm(R[0])
    if not .4 < scale < 1.8:
        raise ValueError("Initial face alignment diverged. Check image and camera ordering")

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    def index(a):
        return torch.as_tensor(a, dtype=torch.long, device=device)

    base = tensor(mean)
    identity = tensor(model["vertex_identity_basis"]).flatten(1) * 1000
    expression = tensor(model["expression_basis"]).flatten(1) * 1000
    neutral_rotation = tensor(R / scale)
    rotation = tensor(np.zeros(3)).requires_grad_()
    size = tensor(scale).requires_grad_()
    offset = tensor(t).requires_grad_()
    coeff = tensor(np.zeros(len(identity))).requires_grad_()
    rest_expr = tensor(np.zeros(len(expression))).requires_grad_()
    cameras, calibration = tensor(W), tensor(K)
    target, weight = tensor(xy), tensor(confidence)
    li, lw = index(indices), tensor(weights)
    exterior = np.flatnonzero(groups["skin_exterior"])
    tree = cKDTree(cloud) if len(cloud) else None
    near = None
    history = []
    # A seam prior is justified only if neutral footage actually shows sealed lips.
    upper, lower = xy[:, 62], xy[:, 66]
    seen = (confidence[:, 62] > 0) & (confidence[:, 66] > 0)
    span = np.linalg.norm(xy[:, 36] - xy[:, 45], axis=-1)
    closed = bool(seen.any() and np.median((lower - upper)[seen, 1] / np.maximum(span[seen], 1)) < .025)

    def evaluate():
        change = coeff @ identity + rest_expr @ expression
        q = base + change.view(-1, 3)
        turn = neutral_rotation @ rodrigues(rotation)
        v = q @ turn * size + offset
        lm = (v[li] * lw[..., None]).sum(1)
        points = lm @ cameras[:, :3, :3].transpose(-1, -2) + cameras[:, None, :3, 3]
        uv = points @ calibration.transpose(-1, -2)
        residual = uv[..., :2] / uv[..., 2:].clamp_min(1.) - target
        return v, lm, residual

    for joint, count in ((False, seed_steps), (True, steps)):
        if not count:
            continue
        init_coeff = coeff.detach().clone()
        init_scale = size.detach().clone()
        rates = [0.035, 0.0012, 0.00085, 0.061] if joint else [0.068, 0.002, 0.0017, 0.09]
        variables = [coeff, rotation, size, offset]
        if joint:
            variables.append(rest_expr)
            rates.append(.035)
        optimizer = torch.optim.Adam([{"params": [p], "lr": lr} for p, lr in zip(variables, rates, strict=True)],
                                     eps=1e-10)
        milestones = (155, 269, 310) if joint else (135, 205)
        for i in range(count):
            if i in milestones:
                for group in optimizer.param_groups:
                    group["lr"] *= .39 if joint else .32
            optimizer.zero_grad(set_to_none=True)
            rest_expr.grad = None
            v, lm, residual = evaluate()
            if i % 12 == 0 and tree is not None:
                verts = v[exterior].detach().cpu().numpy()
                d, match = tree.query(verts, workers=2)
                keep = d < (10.0 if joint else 14.0)
                d2, other = cKDTree(verts).query(cloud, workers=2)
                reverse = d2 < (9.0 if joint else 15.0)
                near = (index(exterior[keep]), tensor(cloud[match[keep]]),
                        index(exterior[other[reverse]]), tensor(cloud[reverse]))
            photo = (_robust(residual, 4.5 if joint else 5.0).mean(-1) * weight).sum() / weight.sum()
            surface = photo.new_zeros(())
            if near is not None:
                fwd, points, rev, samples = near
                if len(fwd):
                    surface = _robust(v[fwd] - points, 2.0 if joint else 3.0).mean()
                if len(rev):
                    surface = surface + (.45 if joint else .74) * _robust(
                        v[rev] - samples, 2.0 if joint else 4.0).mean()
            if joint:
                prior = (1.85 * coeff.square().mean() + .8 * (coeff - init_coeff).square().mean()
                         + 2.4 * rest_expr.square().mean() + 225 * (size - init_scale).square())
                if closed:
                    prior = prior + .62 * (lm[[61, 62, 63], 1] - lm[[67, 66, 65], 1] + .24).square().mean()
                total = photo + .8 * surface + prior
            else:
                prior = 2.6 * coeff.square().mean() + 160 * (size - init_scale).square()
                total = photo + surface * min(3.2, .6 + .035 * i) + prior
            total.backward()
            optimizer.step()
            if (i + 1) % 85 == 0 or i + 1 == count or i == 0:
                if not torch.isfinite(total):
                    raise ValueError("Nonfinite identity objective")
                report = dict(joint=joint, step=i + 1, image=float(photo.detach()),
                              surface=float(surface.detach()), scale=float(size.detach()))
                history.append(report)
                print("neutral", report, flush=True)

    with torch.no_grad():
        v, _, _ = evaluate()
    return v.cpu().numpy(), history


def recover_identity(model, groups, shell, amount, cloud, *, dental_targets=()):
    """Recover identity with the measured shell fixed and optional measured tooth-edge constraints.

    Dental targets are tuples of (vertex indices, axis, position in mm, confidence).
    Their positions are in the calibrated neutral coordinate system.
    """
    mean = np.asarray(model["template_vertex_positions"], dtype=float) * 1000.0
    basis = model["vertex_identity_basis"] * 1000.0
    ext, ears, eyes = groups["skin_exterior"], groups["ears"], groups["eyes"]
    dental = groups["teeth"] | groups["gums"]
    fit = ext & ((amount > .3) | ears | groups["forehead_region"] | groups["chin_region"])
    training = np.flatnonzero((ext & (amount > .05)) | ears | eyes)
    goal = shell.copy()
    supported = np.empty(0, dtype=int)
    if len(cloud):
        distance, closest = cKDTree(cloud).query(shell[training])
        ok = (distance < 3) & ext[training]
        supported = training[ok]
        goal[supported] += .26 * (cloud[closest[ok]] - goal[supported])

    sample = np.union1d(training[::3], np.flatnonzero(dental)[::6])
    prior = np.maximum(.15, amount[sample]) ** .5
    prior[eyes[sample]] = 1.5
    prior[dental[sample]] = .18
    coeff = np.zeros(len(basis))
    flat = basis.reshape(len(basis), -1)
    for _ in range(7):
        pred = mean + (coeff @ flat).reshape(-1, 3)
        R, t = align_similarity(pred[fit], shell[fit])
        base = mean @ R + t
        d = np.linalg.norm(pred[sample] @ R + t - goal[sample], axis=1)
        weight = prior * np.maximum(1, d / 2.5) ** -.5
        X = ((basis[:, sample] @ R) * weight[None, :, None]).reshape(len(basis), -1).T
        y = ((goal[sample] - base[sample]) * weight[:, None]).ravel()
        if dental_targets:
            extra, values = [], []
            for ids, axis, mm, strength in dental_targets:
                ids = np.asarray(ids, dtype=int)
                if (axis not in (0, 1, 2) or ids.ndim != 1 or not len(ids) or (ids < 0).any()
                        or (ids >= len(base)).any() or not dental[ids].all()
                        or not np.isfinite([mm, strength]).all() or strength <= 0):
                    raise ValueError("Invalid dental edge constraint")
                extra.append((basis[:, ids].mean(1) @ R)[:, axis] * strength)
                values.append((mm - base[ids, axis].mean()) * strength)
            X = np.vstack([X, extra])
            y = np.r_[y, values]
        # The ridge term makes the symmetric system positive definite even for
        # tooth components that have no direct neutral observation.
        H = X.T @ X + 2.8 * np.eye(len(basis))
        coeff = solve(H, X.T @ y, assume_a="pos").clip(-3., 3.)

    raw = (mean + (coeff @ flat).reshape(-1, 3)) @ R + t
    joint = model["template_joint_positions"] + np.einsum("i,ijk->jk", coeff, model["joint_identity_basis"])
    v = shell.copy()
    mobile = dental | groups["tongue"]
    v[mobile] = raw[mobile]
    result = dict(v=v.astype("f"), identity=coeff, joints=(joint * 1000 @ R + t).astype("f"),
                  basis=(model["expression_basis"] * 1000 @ R).astype("f"), R=R, t=t,
                  residual=(v - raw).astype("f"))
    return result, len(supported)
