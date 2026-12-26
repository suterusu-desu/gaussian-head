"""Fit upper-face squeeze and cheek pressure from the actor's own pose bank."""

import numpy as np
import torch
from scipy.optimize import minimize

from .eyelids_fit import Shape, solved


def _upper(v):
    a = torch.as_tensor(v, dtype=torch.float32)
    if a.ndim != 1 or len(a) < 200 or not torch.isfinite(a[:200]).all():
        raise ValueError("Invalid upper-face donor")
    return a[:200]


def _solve(shape, start, prior, targets):
    rest, eye, mid = shape.geometry(prior)

    def evaluate(arr):
        with torch.enable_grad():
            e = torch.tensor(arr, dtype=torch.float32, requires_grad=True)
            dv, left_right, middle = shape.geometry(e)
            loss = 0.095 * (e - start).square().mean() + 0.16 * (dv[shape.face] - rest[shape.face]).square().mean()
            loss = loss + 0.64 * (dv[shape.keep] - rest[shape.keep]).square().mean()
            loss = loss + 7.5 * (eye - left_right).square().mean() + 1.6 * (middle - mid).square().mean()
            for region, goal, weight in targets:
                loss = loss + weight * (dv[region] - goal[region]).square().mean()
            grad = torch.autograd.grad(loss, e)[0].numpy().astype("d")
            return float(loss.detach()), grad

    trial = minimize(
        evaluate,
        start.numpy().astype("d"),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-3.46, 3.46)] * 200,
        options={"maxiter": 64, "ftol": 1.0e-8, "maxcor": 7},
    )
    return solved(trial).numpy()


@torch.no_grad()
def expression_vectors(shape: Shape, actions, partial, contact):
    """Keep independent brow, gaze and contact controls out of the smile response."""
    raw, partial, contact = map(_upper, (actions["squint"], partial, contact))
    smile = _upper(actions["smile_eye"])
    grin = _upper(actions["canthus_poses"][1])
    x, y, z = shape.V.T
    side = (x - 4.0).abs()
    skin = torch.as_tensor(shape.r.G["skin_exterior"]) & (z < -45.0)
    lower = skin & (y > 8) & (y < 19) & (side > 17) & (side < 47)
    upper = skin & (y > -7) & (y < 5) & (side > 16) & (side < 48)
    if min(int(lower.sum()), int(upper.sum())) < 32:
        raise ValueError("Insufficient periorbital support")

    def geometry(e):
        return shape.geometry(e)[0]

    squeeze, lift, seal, grin_pose, neutral = map(geometry, (raw, partial, contact, grin, torch.zeros_like(raw)))
    # Carry lower-lid compression into a squeeze without forcing the upper lid shut.
    start = 0.65 * raw + 0.10 * partial + 0.25 * contact
    lid = torch.lerp(squeeze, seal, 0.30)
    opened = _solve(shape, start, start, [
        (shape.hi, lid, 17.0), (upper, lid, 2.5),
        (shape.lo, lift, 17.0), (lower, lift, 5.0), (shape.cheek, lift, 4.0),
        (shape.brow, torch.lerp(squeeze, lift, 0.26), 4.0),
        (shape.inner, torch.lerp(squeeze, lift, 0.70), 3.0),
    ])

    # The held grin raises the cheek and lower rim with little upper-lid descent.
    start = 0.72 * grin + 0.14 * partial + 0.14 * smile
    cheek = torch.lerp(grin_pose, lift, 0.16)
    lid = torch.lerp(grin_pose, neutral, 0.36)
    pressure = _solve(shape, start, smile, [
        (shape.hi, lid, 20.0), (upper, lid, 4.0),
        (shape.lo, cheek, 20.0), (lower, cheek, 8.0), (shape.cheek, cheek, 5.0),
        (shape.brow, neutral, 6.0), (shape.inner, neutral, 5.0),
    ])
    # Leave room for lash thickness beyond the geometric rim.
    return {"squint_open": np.float32(0.72) * opened, "smile_pressure": pressure}
