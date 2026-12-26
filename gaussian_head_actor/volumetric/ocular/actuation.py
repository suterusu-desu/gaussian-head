"""MIT. Measure consensual eyelid following independently from active brow and cheek controls."""

from __future__ import annotations

from copy import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

from gaussian_head_actor.raw.eyelids_fit import Shape, load_geometry, solved
from gaussian_head_actor.raw.measure_contours import LIDS
from gaussian_head_actor.volumetric.controls import _gaze_follow_apply


def displacement(points, W, K, rest, ids):
    """Recover vertical and horizontal rim displacement in a fixed head tangent frame."""
    if len(ids) < 4:
        raise ValueError("Need at least four admitted front views")
    points, W, K = points[ids], W[ids], K[ids]
    anchor = rest[:, :18].reshape(-1, 3)
    camera = anchor @ W[:, :3, :3].transpose(0, 2, 1) + W[:, None, :3, 3]
    if (camera[:, :, 2] <= 0.0).any():
        raise ValueError("Camera behind mean aperture")
    homogeneous = camera @ K.transpose(0, 2, 1)
    screen = homogeneous[:, :, :2] / homogeneous[:, :, 2:]
    ref = screen.reshape(len(W), 2, 2, 9, 2)
    observed = points[:, np.asarray(LIDS)]
    delta = observed - ref
    scale = (
        camera[:, :, 2].reshape(len(W), 2, 2, 9, 1) / K.diagonal(axis1=1, axis2=2)[:, None, None, None, :2]
    )
    field = np.einsum("bseaj,bji->bseai", delta * scale, W[:, :2, :2])
    if not np.isfinite(field).all():
        raise ValueError("Invalid admitted rim observation")
    return np.median(field, axis=0)


def front(W, allowed, rest):
    center = rest[:, 18:20].mean((0, 1))
    origin = -np.einsum("bji,bj->bi", W[:, :3, :3], W[:, :3, 3]) - center
    horizontal = np.rad2deg(np.arctan2(origin[:, 0], -origin[:, 2]))
    vertical = np.rad2deg(np.arctan2(origin[:, 1], np.linalg.norm(origin[:, [0, 2]], axis=1)))
    return np.flatnonzero(allowed & (abs(horizontal) < 14.0) & (abs(vertical) < 8.0))


def neutral(seq, rest):
    path = Path(seq.paths.scene_npz).parent / "neutral_landmarks.npz"
    with np.load(path, allow_pickle=False) as data:
        points = data["xy"]
    W, K = seq.scene["W"], seq.scene["K"]
    if points.shape != (len(W), 478, 2) or len(W) != seq.split.neutral_count:
        raise ValueError("Invalid primary neutral data")
    allowed = np.zeros(len(W), bool)
    allowed[seq.split.neutral_train()] = True
    ids = front(W, allowed, rest)
    return displacement(points, W, K, rest, ids), ids.tolist()


def markers(m):
    return torch.stack(
        [
            torch.stack([v[torch.linspace(0, len(v) - 1, 9).round().long()] for v in pair])
            for pair in m.r.eye_rim_tensors
        ]
    )


def follow_target(m, pose, raw, amount):
    ix = markers(m)
    base = m.V[ix]
    delta = pose[:, :18].reshape(2, 2, 9, 3) - base
    target = delta.clone()
    observed = torch.as_tensor(raw[..., 1], dtype=torch.float32)
    # A bilateral held pose estimates consensual vertical travel independently
    # of small rigid offsets between different captures.
    symmetric = 0.5 * (observed + observed.flip((0, 2)))
    target[..., 1] = torch.lerp(delta[..., 1], 0.25 * observed + 0.75 * symmetric, amount)
    return target


def solve(m, prior, observed, pose, amount=0.62):
    """Inverse GNM control, preserving gaze-independent brow, forehead and cheek response."""
    indices = markers(m)
    initial = torch.as_tensor(prior[:200], dtype=torch.float32)
    origin = torch.zeros_like(initial)
    raw, a, _ = m.geometry(initial)
    rest, az, bz = m.geometry(origin)
    desired = follow_target(m, pose, observed, amount)
    before = pose[:, :18].reshape(2, 2, 9, 3) - m.V[indices]
    target = raw[indices] + desired - before
    x, y, z = m.V.T
    centers = pose[:, 18:20].mean(1)
    mx, my, mz = centers.mean(0)
    distance = (centers[1] - centers[0]).norm()
    skin = torch.as_tensor(m.r.G["skin_exterior"]) & (z < mz + 0.47 * distance)
    forehead = (
        skin & (y < my - 0.42 * distance) & (y > my - 0.73 * distance) & ((x - mx).abs() < 0.84 * distance)
    )
    lateral = skin & ((x - mx).abs() > 0.70 * distance) & ((y - my).abs() < 0.33 * distance)
    if not forehead.any() or not lateral.any():
        raise ValueError("Actor has insufficient facial support")
    weights = initial.new_tensor([0.45, 0.72, 1.0, 1.18, 1.22, 1.18, 1.0, 0.72, 0.45])

    def objective(v):
        with torch.enable_grad():
            e = torch.tensor(v, dtype=torch.float32, requires_grad=True)
            h, c, d = m.geometry(e)
            penalty = 0.049 * (e - initial).square().mean() + 0.033 * e.square().mean()
            penalty = (
                penalty
                + 0.72 * (c - a).square().mean()
                + 0.26 * (c - az).square().mean()
                + 0.24 * (d - bz).square().mean()
            )
            baseline = h - rest
            for mask, k in (
                (m.keep, 1.4),
                (m.face, 0.65),
                (m.cheek, 2.2),
                (m.inner, 4.5),
                (forehead, 7.5),
                (lateral, 2.4),
                (m.brow, 14.0),
            ):
                penalty = penalty + k * baseline[mask].square().mean()
            penalty = penalty + 1.6 * (h[m.lids] - raw[m.lids]).square().mean()
            error = h[indices] - target
            penalty = (
                penalty
                + 19.0 * (error[..., 1].square() * weights).mean()
                + 3.8 * (error[..., [0, 2]].square()).mean()
            )
            grad = torch.autograd.grad(penalty, e)[0]
            return float(penalty.detach()), grad.numpy().astype("d")

    result = minimize(
        objective,
        (0.65 * initial).numpy().astype("d"),
        jac=True,
        bounds=[(-3.46, 3.46)] * len(initial),
        method="L-BFGS-B",
        options={"maxiter": 80, "ftol": 1e-8, "maxcor": 8},
    )
    ctrl = solved(result)
    response = m.geometry(ctrl)[0]

    after = before + response[indices] - raw[indices]
    report = {
        "cost": float(result.fun),
        "iterations": int(result.nit),
        "target_rim": desired[:, :, 4, 1].tolist(),
        "prior_rim": before[:, :, 4, 1].tolist(),
        "solved_rim": after[:, :, 4, 1].tolist(),
        "brow_drift_mm": float((response - rest)[m.brow, 1].abs().mean()),
    }
    return ctrl.numpy(), report


def commanded(sweep, controller):
    e, g = controller(gaze_x=float(sweep.g[0]), gaze_y=float(sweep.g[1]))
    if not np.allclose(g, sweep.g, atol=1.0e-4):
        raise ValueError("Gaze outside controller support")
    return replace(sweep, e=e, g=g)


def knot(g):
    # Resolve the real controller basis, including diagonal gaze dependencies.
    weight = _gaze_follow_apply(np.eye(6), float(g[0]), float(g[1]))
    which = int(np.argmax(weight))
    if which >= 4 or weight[which] < 0.58 or np.sum(abs(weight)) - weight[which] > 0.30:
        raise ValueError("Expected a held, substantially axial gaze for follow calibration")
    return which


@torch.inference_mode(False)
def fit_follow(stage, seq, takes, *, amount=0.62):
    """Fit only the relevant gaze knots. Return a detached bank, the resulting sweeps and a receipt."""
    if not 0.0 < amount <= 1.0:
        raise ValueError("Invalid aperture correction strength")
    ctx, net = stage.ctx, stage.net
    # Retain other in-memory actor calibrations on the stage during the probe.
    controller = copy(stage.control)
    controller.d = stage.control.d.copy()
    bank = controller.d["gaze_follow"].copy()
    if bank.shape != (6, 383) or not np.isfinite(bank).all():
        raise ValueError("Invalid gaze bank")
    rest = net.lid_field.rest.detach().cpu().numpy()
    reference, rows = neutral(seq, rest)
    targets = {}
    with torch.no_grad():
        for take in takes:
            s = take.samples
            direction = knot(s.g)
            if direction in targets:
                raise ValueError("Ambiguous duplicate gaze endpoint")
            ids = front(s.W, s.training, rest)
            if s.held[ids].any():
                raise ValueError("Reserved view in rim solve")
            observed = displacement(s.points, s.W, s.K, rest, ids) - reference
            posed = commanded(s, controller)
            stage.load(posed.e, posed.g, s.W[ids[0]])
            _, _, _, V, _ = net.field(stage.e, stage.g, stage.W, fade=False)
            space = V[net.lid_field.vertices].detach().cpu().clone()
            targets[direction] = (observed, space, ids.tolist())
    model = Shape(load_geometry(ctx))
    report = {"neutral": rows, "knots": []}
    for direction, (observed, pose, ids) in targets.items():
        bank[direction, :200], receipt = solve(model, bank[direction], observed, pose, amount)
        report["knots"].append({"axis": direction, "training": ids, **receipt})
    controller.d["gaze_follow"] = bank
    return bank, tuple(commanded(t.samples, controller) for t in takes), report
