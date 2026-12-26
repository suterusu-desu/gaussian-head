"""MIT. Fit angular material on admitted native rays after the primary optical solve."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse

from .angular import directions, view_basis
from .basis import ramp


@dataclass
class _View:
    response: sparse.csr_matrix
    color: np.ndarray
    residual: np.ndarray
    confidence: np.ndarray
    basis: np.ndarray


def _observation(layer, sample, centers, dc):
    # The contact field and the emitter must match the values used in playback.
    # Do not regress the already explained incident energy back into pigment.
    tensor = layer.radius.new_tensor
    v, W = tensor(sample.v), tensor(sample.W)
    color, geo, env = layer.evaluate(
        tensor(sample.xyz), tensor(sample.color), v, W, tensor(sample.geo), tensor(sample.env)
    )
    light = sample.flux(geo.cpu().numpy(), env.cpu().numpy())
    color = color.cpu().numpy()
    diffuse = sample.primary - sample.light + sample.response @ (color - sample.color)
    confidence = sample.weight * (1.0 - 0.62 * ramp((light.mean(1) - 0.012) / 0.074))
    keep = confidence > 0.064
    response = sample.response[keep].tocsr()
    response.data[response.data < 0.001] = 0.0
    response.eliminate_zeros()
    camera = -W[:3, :3].T @ W[:3, 3]
    view = F.normalize(camera - v[:, 18:20].mean((0, 1)), dim=0)
    basis = view_basis(view, centers, dc).cpu().numpy()
    return _View(response, color, (sample.source - diffuse - light)[keep], confidence[keep], basis)


def _solve(views):
    # Only material seen by the original sensor participates in the solve.
    support = np.sum([np.asarray(q.response.sum(0)).ravel() for q in views], axis=0)
    rows = np.flatnonzero(support > 0.014)
    if not len(rows):
        raise ValueError("No trusted angular carriers")
    for q in views:
        q.response = q.response[:, rows].tocsr()
        q.color = q.color[rows]

    def local(basis, field):
        return np.einsum("j,jnc->nc", basis, field)

    ridge = 0.039
    field = np.zeros((12, len(rows), 3), dtype=np.float32)
    for scale in (0.072, 0.045):
        # Robust reweighting with a diagonal preconditioner. Keep some gradient
        # at a saturated step so later corrections can reduce the magnitude.
        diag = np.full_like(field, ridge)
        rhs = -ridge * field
        terms = []
        for q in views:
            A = q.response
            delta = local(q.basis, field)
            room = np.where(delta > 0.0, 1.055 - q.color, q.color).clip(0.0, 0.205)
            applied = room * np.tanh(delta / np.maximum(room, 1e-5))
            slope = (1.0 - np.tanh(delta / np.maximum(room, 0.012)) ** 2).clip(0.09, 1.0)
            error = q.residual - A @ applied
            weight = q.confidence / np.sqrt(1.0 + np.mean(error**2, 1) / scale**2)
            p = q.basis[:, None, None]
            rhs += p * (slope * (A.T @ (weight[:, None] * error)))[None]
            diag += p**2 * (slope**2 * (A.T.multiply(A.T) @ weight)[:, None])[None]
            terms.append((q, p, slope, weight[:, None]))

        step = np.zeros_like(field)
        direction = rhs / diag
        energy = float(np.sum(direction * rhs))
        for _ in range(16):
            if energy < 1e-7:
                break
            product = ridge * direction
            for q, p, slope, weight in terms:
                A = q.response
                ray = A @ (local(q.basis, direction) * slope)
                product += p * (slope * (A.T @ (weight * ray)))[None]
            amount = energy / max(1e-8, float(np.sum(direction * product)))
            step += direction * amount
            rhs -= product * amount
            next_direction = rhs / diag
            residual = float(np.sum(next_direction * rhs))
            direction = next_direction + (residual / energy) * direction
            energy = residual
        field += step
    if not np.isfinite(field).all() or np.max(abs(field)) >= 1.0:
        raise ValueError("Unstable local angular calibration")
    return rows, field


@torch.no_grad()
def fit_angular(layer, groups):
    """Use only the validated group matrices. Discard cameras after fitting."""
    if layer.angular is not None or len(groups) != len(layer.poses):
        raise ValueError("Expected a primary contact model and one group per pose")
    centers = layer.radius.new_tensor(directions())
    dc = layer.radius.new_tensor([0.37])
    estimates = []
    for group in groups:
        views = [_observation(layer, d, centers, dc) for d in group]
        estimates.append(_solve(views))
    rows = np.unique(np.concatenate([r for r, _ in estimates])).astype(np.int64)
    coeff = np.zeros((len(estimates), 12, len(rows), 3), np.float32)
    for panel, (index, values) in zip(coeff, estimates, strict=True):
        panel[:, np.searchsorted(rows, index)] = values
    return {"angular_rows": rows, "angular_coeff": coeff}
