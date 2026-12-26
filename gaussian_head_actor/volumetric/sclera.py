"""Estimate a binocular range of admissible scleral radiance in actor space.

A common diffuse prior learned from measured non-window regions. A carrier
at the iris border still uses the acquired melanin estimate. Its emission
and support are never replaced. Optical transmission remains independent.
"""

import torch
from torch import nn

from .oral import _ramp as smooth


def basis(x, kind):
    # After removing the first 7 components of chamber.observe.
    size = x[:, :1]
    xyz = x[:, 1:4]
    uv = x[:, 5:7]
    front = x[:, 7:9]
    direct = x[:, 9:11]
    u = uv[:, :1]
    v = uv[:, 1:2]
    h = xyz[:, 1:2]
    # Avoid conditioning on hemisphere or pupil direction. They are
    # correlated in the available exposures, including fast saccades.
    if kind == "horizontal":
        return torch.cat(
            (
                uv,
                uv.square(),
                h,
                v - h,
                xyz[:, 2:3] + 1.0,
                front,
                torch.tanh(front * 2.0),
                size,
            ),
            1,
        )
    if kind == "ambient":
        # Elliptical cap in head coordinates, near and far clearance,
        # and actual opening. Prevent extrapolation on large azimuth.
        return torch.cat(
            (
                xyz[:, :2],
                xyz[:, :2].square(),
                u.square(),
                direct,
                torch.tanh(direct * 2.0),
                size,
            ),
            1,
        )
    if kind == "surface":
        return torch.cat(
            (
                xyz[:, :2],
                xyz[:, :2].square(),
                uv.square(),
                h * v,
                front,
                torch.tanh(direct * 2.0),
                torch.tanh(front * 2.0),
                size,
            ),
            1,
        )
    raise ValueError(kind)


class Opal(nn.Module):
    def __init__(self, kind="surface", blend="bounded"):
        super().__init__()
        self.kind = kind
        self.blend = blend
        k = basis(torch.zeros(1, 15), kind).shape[1]
        self.luminance = nn.Sequential(
            nn.Linear(k, 24), nn.Tanh(), nn.Linear(24, 20), nn.SiLU(), nn.Linear(20, 6)
        )
        self.register_buffer("strength", torch.ones(1))

    def bands(self, v):
        y = self.luminance(v)
        t = torch.sigmoid(y[:, :3])
        gain = 0.29 * torch.sigmoid(y[:, 3:])
        return t - gain, t, t + gain

    def predict(self, q):
        return self.bands(basis(q[:, 7:22], self.kind))

    def resolve(self, q, base, guide):
        _low, mid, high = self.predict(q)
        face = q[:, 7:8]
        support = 1.0 - smooth((q[:, 30:31] - 0.30) / 0.56)
        reach = smooth((face - 0.39) / 0.48)
        # Smooth transition using apparent optical depth *and* the
        # confidence of the actual rotating pigment support.
        radius = q[:, 26:27] * 0.32 + q[:, 27:28] * 0.68
        mel = guide[:, 4:5]
        outside = smooth((radius - 0.965) / 0.224)
        white = outside * (1.0 - 0.81 * mel)
        if self.blend == "lateral":
            # Preserve the iris edge when globe rotation exposes the far side.
            white = smooth((radius - 1.036) / 0.241) * (1.0 - 0.74 * mel)
        uncertainty = high - mid
        lift = (mid - base).mean(1, keepdim=True)
        # Retain skin gradients and sparse vessels. Only regularize the
        # contrast unexplained by matched views at this head location.
        k = uncertainty.mean(1, keepdim=True)
        limit = lift - 0.28 * k
        delta = (mid - base) - 0.071 * torch.tanh((mid - base) / 0.115)
        amt = white * reach * support * self.strength
        if self.blend == "bounded":
            return base + amt * smooth(limit / 0.123) * delta
        if self.blend == "lateral":
            limit = lift - 0.20 * k
            residual = 0.046 * torch.tanh((mid - base) / 0.124)
            return base + amt * smooth(limit / 0.156) * (mid - base - residual)
        if self.blend == "shared":
            change = mid - base
            return base + amt * smooth(limit / 0.11) * (
                change - 0.045 * torch.tanh(change / 0.15)
            )
        if self.blend == "broad":
            limit = lift - 0.15 * k
            ext = smooth((radius - 0.932) / 0.20) * (1.0 - 0.64 * mel)
            return base + ext * reach * support * smooth(limit / 0.120) * (
                mid - base - 0.035 * torch.tanh((mid - base) / 0.117)
            )
        raise ValueError(self.blend)
