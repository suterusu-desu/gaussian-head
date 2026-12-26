# SPDX-License-Identifier: MIT
"""Calibrated angular transmission of fixed Gaussians.

The projected footprint of a very thin sheet becomes a line at grazing
incidence. An image-space anti-aliasing floor can keep the line opaque.
Use the measured support of each ellipse to correct just those conflicts.
For terminal surfaces, signed contour observations instead constrain a
smooth directional opacity. Both corrections are applied in 3D before
depth sorting. No source camera list or photographs are required by the actor.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from ..base_rig import quat_to_rotmat
from ..context import file_sha256
from ..raster import smooth


def cubic(a, b, c):
    """Independent polynomial basis through degree three on a unit sphere."""
    aa, bb, cc = a * a, b * b, c * c
    return (
        a, b, c, a * b, a * c, b * c, aa - bb, cc - 1.0 / 3.0,
        a * (aa - 3.0 * bb), b * (3.0 * aa - bb), 2.0 * a * b * c, (aa - bb) * c,
        a * (cc - 0.2), b * (cc - 0.2), c * (cc - 0.6),
    )


def direction_score(ray, coefficients):
    basis = torch.stack(cubic(*ray.unbind(-1)), -1)
    return coefficients[:, 0] + (basis * coefficients[:, 1:]).sum(1)


def sheet_response(ray, inverse):
    # det(proj(S S^T)) = det(S)^2 |S^-1 v|^2. Normalize by the
    # maximum projected area, using the smallest principal radius.
    area2 = (inverse @ ray[:, :, None]).squeeze(-1).square().sum(-1).clamp(1e-7, 1.0)
    tan2 = (1.0 - area2) / area2
    return 1.0 / (1.0 + (0.11 * tan2).pow(4))


class Visibility(NamedTuple):
    sheet: torch.Tensor
    inverse: torch.Tensor
    risk: torch.Tensor
    terminal: torch.Tensor
    coefficients: torch.Tensor
    confidence: torch.Tensor

    def apply(self, x, opacity, W, body=None):
        camera = -(W[:3, :3].T @ W[:3, 3])
        if self.sheet.numel():
            ray = F.normalize(camera - x[self.sheet], dim=1)
            v = sheet_response(ray, self.inverse)
            value = opacity[self.sheet] * (1.0 - self.risk * (1.0 - v))
            opacity = opacity.index_copy(0, self.sheet, value)
        if self.terminal.numel():
            xyz = x[self.terminal]
            ray = camera - xyz
            if body is not None:
                ray = body.pull_back(xyz, ray)
            score = direction_score(F.normalize(ray, dim=1), self.coefficients)
            visibility = 1.0 - self.confidence * smooth((score - 0.03) / 0.51)
            opacity = opacity.index_copy(0, self.terminal, opacity[self.terminal] * visibility)
        return opacity


class Body:
    """Pull each terminal ray back through the actor's torso deformation.

    The collar smoothly moves from the head frame into the torso frame.
    Invert its 3 by 3 local derivative up to scale with cofactors so the
    CPU and captured CUDA stage have no per-frame matrix solver.
    """

    def __init__(self, layer, collar, pose):
        ids = layer.terminal
        j = torch.searchsorted(collar.ix, ids).clamp_max(len(collar.ix) - 1)
        valid = (collar.ix[j] == ids).float()
        self.w = collar.weight[j] * valid[:, None]
        self.gradient = collar.gradient[j] * valid[:, None, None]
        self.eye, self.pivot, self.pose = collar.eye, collar.pivot, pose

    def pull_back(self, x, ray):
        from ..skin_neck import _collar_rotation

        r = _collar_rotation(self.pose) - self.eye
        delta = (x - self.pivot) @ r.T + self.pose[3:]
        jac = self.eye + self.w[:, :, None] * r + delta[:, :, None] * self.gradient
        a, b, c = jac.unbind(2)
        inv = torch.stack((torch.linalg.cross(b, c), torch.linalg.cross(c, a), torch.linalg.cross(a, b)), 1)
        return (inv @ (ray - self.w * delta)[:, :, None]).squeeze(-1)


def _indices(data, key, part):
    v = data[key]
    if v.ndim != 1 or v.dtype.kind != "i" or (v.size and (
        v.min() < 0 or v.max() >= len(part) or np.any(np.diff(v) <= 0)
    )):
        raise ValueError(f"Invalid {key} ordering")
    idx = torch.as_tensor(v, device=part.device, dtype=torch.long)
    if not (part[idx] == 1).all():
        raise ValueError("Silhouette support intersects an articulated site")
    return idx


def _data(data, key, ref, shape, low=None, high=None):
    v = data[key]
    if v.shape != shape or v.dtype != np.float32 or not np.isfinite(v).all():
        raise ValueError(f"Invalid {key} data")
    if (low is not None and np.any(v < low)) or (high is not None and np.any(v > high)):
        raise ValueError(f"Unexpected {key} range")
    return ref.new_tensor(v)


@torch.no_grad()
def configure(stage):
    """Bind an independent material calibration before graph capture and controls."""
    net, A = stage.net, stage.net.A
    if hasattr(net, "silhouette"):
        raise ValueError("Silhouette already bound")
    with np.load(stage.ctx.calibration["silhouette"], allow_pickle=False) as f:
        if int(f["version"].item()) != 1 or str(f["rest"].item()) != file_sha256(A.rest_path):
            raise ValueError("Wrong rest volume for silhouette")
        i = _indices(f, "sheet", A.part)
        j = _indices(f, "terminal", A.part)
        k = _indices(f, "repair", A.part)
        layer = Visibility(
            i, _data(f, "inverse", A.x, (len(i), 3, 3), -1.001, 1.001),
            _data(f, "risk", A.x, (len(i),), 0.0, 1.0),
            j, _data(f, "coefficients", A.x, (len(j), 16), -128.0, 128.0),
            _data(f, "confidence", A.x, (len(j),), 0.0, 1.0),
        )
        x, q, s, o, c, H = [
            _data(f, key, A.x, (len(k), *getattr(A, key).shape[1:])) for key in "xqsocH"
        ]
        if (
            (x - A.x[k]).abs().gt(1.01).any() or (q.norm(dim=1) - 1.0).abs().gt(0.001).any()
            or (s <= 0.0).any() or (s > A.s[k].clamp_min(0.012) * 2.0).any()
            or (o < 0.0).any() or (o > 1.0).any()
            or c.abs().gt(128.0).any() or H.abs().gt(128.0).any()
        ):
            raise ValueError("Out-of-bounds silhouette repair")
    body = None
    if hasattr(net, "collar") and len(net.collar.ix) and j.numel():
        body = Body(layer, net.collar, net.torso)

    # These indices never enter the articulated face basis. Update the
    # fixed rest data and all cached views of it together, once at load.
    R = quat_to_rotmat(q)
    B = R * s[:, None, :]
    for ref, value in (
        (A.x, x), (A.q, q), (A.s, s), (A.o, o), (A.opa, o),
        (A.c, c), (A.H, H), (A.low_order_H, H), (A.R, R), (A.cov0, B @ B.transpose(1, 2)),
    ):
        ref.index_copy_(0, k, value)
    net.silhouette = layer
    net.silhouette_body = body
