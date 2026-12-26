# SPDX-License-Identifier: MIT
"""Auxiliary surface measurements for a mesh fit, using the actor's own rasterizer.

A tilted ellipsoid has an axial slope across its footprint. Assigning its
centre depth to every pixel makes neighbouring views see different surfaces.
Under the local projection used for a Gaussian footprint, its conditional
mean depth is affine in the pixel coordinates. Composite those coefficients
with exactly the RGB visibility weights and evaluate them once per pixel.

These channels are estimates for fitting, never changes to the live head.
"""

from __future__ import annotations

from typing import NamedTuple

import torch


class RayDepth(NamedTuple):
    depth: torch.Tensor
    tissue: torch.Tensor
    fraction: torch.Tensor
    within_sigma: torch.Tensor


def features(x, cov, W, K, eps, tissue):
    """Return eight features per Gaussian for the stage's extra channels.

    Supply the full world covariance, world-to-camera transform, pinhole
    intrinsics, the stage's positive eps2d in square pixels and a tissue
    membership in [0, 1] per Gaussian. Units match x. Translation along Z
    is added after compositing to preserve precision in distant views.
    """
    if (x.ndim != 2 or x.shape[1] != 3 or cov.shape != (len(x), 3, 3)
            or tissue.shape != (len(x),) or W.shape != (4, 4) or K.shape != (3, 3)):
        raise ValueError("Expected a pinhole, XYZ centres, covariances and one membership per Gaussian")
    if not eps > 0:
        raise ValueError("A positive footprint variance is required")
    R = W[:3, :3]
    position = x @ R.T + W[:3, 3]
    # The renderer rejects centres behind its unit near plane.
    z = position[:, 2:3].clamp_min(1.0)
    uv = position[:, :2] / z
    f = K.diagonal()[:2]
    J = (R[:2] - uv[..., None] * R[2]) * (f / z)[..., None]
    jc = J @ cov
    screen = jc @ J.mT
    # For a projected point Y and depth Z, solve Var(Y) * a = Cov(Y, Z).
    xx = screen[:, 0, 0] + eps
    xy = screen[:, 0, 1]
    yy = screen[:, 1, 1] + eps
    det = (xx * yy - xy.square()).clamp_min(eps * eps)
    cross = jc @ R[2]
    u, v = cross.unbind(-1)
    gradient = torch.stack((yy * u - xy * v, xx * v - xy * u), 1) / det[:, None]
    intercept = x @ R[2] - (gradient * (uv * f)).sum(1)
    variance = ((cov @ R[2]) * R[2]).sum(1) - (gradient * cross).sum(1)
    affine = torch.cat((intercept[:, None], gradient), 1)
    mask = tissue.to(x.dtype)[:, None]
    return torch.cat((affine, affine * mask, mask, variance.clamp_min(0)[:, None]), 1)


def resolve(mass, alpha, W, K):
    """Decode visibility-weighted integrals returned by the rasterizer.

    depth uses all contributors. tissue is conditional on the supplied
    membership. Consult fraction before using tissue. within_sigma measures
    thickness inside the Gaussians only. It excludes separation between layers
    and must not replace the renderer's independent depth-spread test.
    """
    if (mass.ndim != 3 or mass.shape[2] != 8 or W.shape != (4, 4) or K.shape != (3, 3)
            or alpha.shape not in (mass.shape[:2], mass.shape[:2] + (1,))):
        raise ValueError("Expected eight integrated channels and one matched alpha image")
    h, w, _ = mass.shape
    a = alpha.reshape(h, w)
    valid = a > 1e-4
    inv = torch.where(valid, a.clamp_min(1e-4).reciprocal(), 0)
    x = torch.arange(w, device=mass.device, dtype=mass.dtype) + 0.5 - K[0, 2]
    y = torch.arange(h, device=mass.device, dtype=mass.dtype) + 0.5 - K[1, 2]

    def mean(terms, scale, visible):
        b, u, v = terms.unbind(-1)
        offset = (b + u * x[None, :] + v * y[:, None]) * scale
        return torch.where(visible, offset + W[2, 3], 0)

    weight = mass[..., 6]
    depth = mean(mass[..., :3], inv, valid)
    selected = mean(mass[..., 3:6], weight.clamp_min(1e-4).reciprocal(), valid & (weight > 1e-4))
    return RayDepth(depth, selected, (weight * inv).clamp(0, 1), (mass[..., 7] * inv).clamp_min(0).sqrt())
