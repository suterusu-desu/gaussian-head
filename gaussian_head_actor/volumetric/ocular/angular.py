"""MIT. Small angular bases tied to visible carriers and measured pigment."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .entrance import pigment, smooth

WIDTH = 0.175


def directions():
    yaw = np.linspace(-1.0, 1.0, 11, dtype=np.float32)
    return np.stack([np.sin(yaw), np.zeros_like(yaw), -np.cos(yaw)], 1)


def view_basis(view, centers, dc):
    lobes = torch.exp(-0.5 * (centers - view).square().sum(1) / WIDTH**2)
    lobes = lobes * torch.rsqrt(0.02 + lobes.square().sum())
    support = smooth((0.26 - view[1].abs()) / 0.21) * smooth((-view[2] - 0.25) / 0.26)
    return torch.cat([dc, lobes]) * support


def guarded_change(color, delta, bound, core):
    """Positive diffuse changes never lift a dark core above the pigment envelope."""
    limit = torch.where(delta > 0.0, 1.055 - color, color).clamp(0.0, 0.205)
    change = limit * torch.tanh(delta / limit.clamp_min(1e-5))
    room = (bound - color).clamp_min(0.0)
    bright = room * torch.tanh(change.clamp_min(0.0) / room.clamp_min(1e-5))
    protected = torch.minimum(change, bright)
    return change + (protected - change) * core[:, None]


class AngularField:
    """Sparse rows index the already validated carrier order in the contact archive."""

    def __init__(self, data, layer):
        rows = data["angular_rows"]
        coeff = data["angular_coeff"]
        if (
            rows.ndim != 1
            or rows.dtype != np.int64
            or not len(rows)
            or rows[0] < 0
            or rows[-1] >= len(layer.ids)
            or np.any(np.diff(rows) <= 0)
        ):
            raise ValueError("Invalid angular carrier subset")
        if (
            coeff.shape != (len(layer.poses), 12, len(rows), 3)
            or coeff.dtype != np.float32
            or not np.isfinite(coeff).all()
            or np.max(abs(coeff)) >= 1.0
        ):
            raise ValueError("Invalid angular field")
        self.rows = layer.ids.new_tensor(rows, dtype=torch.long)
        self.side = layer.side[self.rows]
        self.globe = layer.globe[self.rows]
        self.coeff = layer.radius.new_tensor(coeff)
        self.centers = layer.radius.new_tensor(directions())
        self.dc = layer.radius.new_tensor([0.37])

    def __call__(self, color, camera, pose, weights, profile, rho, cosine, depth):
        view = F.normalize(camera - pose[:, 18:20].mean((0, 1)), dim=0)
        basis = view_basis(view, self.centers, self.dc)
        radiance = (basis @ self.coeff.view(len(weights), 12, -1)).reshape(len(weights), -1, 3)
        delta = (radiance * weights[:, self.side, None]).sum(0)
        i = self.rows
        _, bound = pigment(rho[i], profile, self.side)
        core = smooth((1.13 - rho[i]) / 0.37) * smooth((cosine[i] + 0.12) / 0.35)
        core = core * self.globe * smooth((depth[i] - 0.60) / 0.70)
        base = color[i]
        result = base + guarded_change(base, delta, bound, core)
        return color.index_copy(0, i, result)
