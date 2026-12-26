# SPDX-License-Identifier: MIT
"""Transport neutral brow fibers by measured gaze lift and the local deformation gradient."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as nn
from scipy import sparse

from ...hooks import Brow
from ...raster import make_stage_cam
from ..gaze.emitter import smooth


def spline(a, start, width, count):
    # Cubic C2 material coordinates.
    t = (a - start) / width
    p = np.arange(-1, count + 1, dtype="f")
    u = abs(t[:, None] - p)
    raw = (np.clip(2.0 - u, 0.0, 2.0) ** 3 - 4.0 * np.clip(1.0 - u, 0.0, 1.0) ** 3) / 6.0
    return raw / np.maximum(raw.sum(1, keepdims=True), 0.01)


def material_basis(X):
    u = X[:, 0] - 4.0
    B = spline(abs(u), 7.0, 7.0, 9)
    H = spline(-X[:, 1], 5.0, 3.5, 9)
    w = (B[:, :, None] * H[:, None, :]).reshape(len(X), -1)
    left = np.where(u[:, None] < 0.0, w, 0.0)
    right = w - left
    return sparse.csr_matrix(np.column_stack([left, right]))


def envelope(x):
    u = (x[:, 0] - 4.0).abs()
    up = smooth((x[:, 1] + 34.0) / 11.0)
    down = smooth((-x[:, 1] - 4.5) / 5.7)
    lateral = smooth((u - 4.0) / 10.0) * smooth((61.0 - u) / 12.0)
    return up * down * lateral * smooth((-x[:, 2] - 55.0) / 12.0)


def prepare(stage, main):
    A = stage.A
    qb = stage.net.quiet_brow
    f = qb.f
    camera = make_stage_cam(0.0, 0.0, device=None)[0]
    env = envelope(A.x) * (A.part == 0)
    ids = torch.where(env > 1.0e-5)[0]
    if not len(ids):
        raise ValueError("No eligible brow support")
    bank = {}

    def snapshot(field, W):
        bank["F"] = [a[ids].clone() for a in field]
        return qb.apply(field, W)

    try:
        stage.net.quiet_brow = SimpleNamespace(apply=snapshot)
        stage.load(*stage.control(gaze_x=float(main[0]), gaze_y=float(main[1])), camera)
        stage.net.field(stage.e, stage.g, stage.W, fade=stage.fade)
    finally:
        stage.net.quiet_brow = qb
    x, C, o, c = bank["F"]
    dc = A.c[ids]
    H = A.low_order_H[ids]

    def neutral_color(W):
        center = -(W[:3, :3].T @ W[:3, 3])
        return f.shade(dc, H, nn.normalize(x - center, dim=1))

    fiber = SimpleNamespace(
        X=x,
        C=C,
        o=o,
        ids=ids,
        neutral_color=neutral_color,
        delta=c - neutral_color(stage.W),
        I=f.I,
        side=(x[:, 0] < 4.0).long(),
        w=env[ids],
    )
    target = Brow(fiber, stage.control.d["quiet_brow"], qb.values)
    stage.load(*stage.control(), camera)
    return fiber, target


def activation(gaze, band, horizontal, vertical):
    """Use the lateral and vertical factors together. Straight-up gaze keeps its own calibration."""
    gx, gy = gaze
    return smooth((torch.stack([gx, -gx]) - band) / (horizontal - band)) * smooth(-gy / vertical)


def effort_weight(command, muscles):
    return smooth(1.0 - command.abs()) * (1.0 - smooth(muscles.norm(dim=1) / 3.5))


class Response:
    """Replace only the diagonal response. Blink and deliberate brow controls stay live."""

    @torch.no_grad()
    def __init__(self, stage, data):
        base = stage.net.quiet_brow
        self.base = base
        self.values = base.values
        self.gaze = base.gaze
        self.pressure = stage.net.arc.command
        # Muscle rows [383:583] follow two gaze values and a 4x4 camera in the live buffer.
        self.effort = stage.native[401:601].reshape(2, 100)
        self.f, self.ref = prepare(stage, data["main"])
        x = self.f.X
        self.sign = (x[:, 0] - 4.0).sign()
        u = (x[:, 0] - 4.0).abs()
        knots = x.new_tensor(data["coord"])
        heights = x.new_tensor(data["target"])
        width = torch.diff(knots).median()
        d = (u[:, None] - knots) / width
        g = (-0.5 * d.square()).softmax(1)
        gd = g * ((g * d).sum(-1, keepdim=True) - d) / width
        self.y = g @ heights.T
        self.slope = (gd @ heights.T) * self.sign[:, None]
        self.vertical = x.new_tensor([0.0, 1.0, 0.0])
        self.lateral = self.vertical[:, None] @ x.new_tensor([[1.0, 0.0, 0.0]])
        self.band = float(data["band"])
        self.h, self.v = map(abs, map(float, data["tx"]))

    def apply(self, field, W):
        orig = self.base.apply(field, W)
        f = self.f
        gain = activation(self.gaze, self.band, self.h, self.v)
        self.amount = gain.sum()
        self.weight = f.w * effort_weight(self.pressure, self.effort)[f.side] * self.amount
        t = self.values[:2][f.side]
        # The two rows follow the contralateral and ipsilateral eye independently.
        which = (self.gaze[0] * self.sign >= 0.0).long()[:, None]
        dy = torch.gather(self.y, 1, which).squeeze(1)
        tangent = torch.gather(self.slope, 1, which).squeeze(1)
        height = dy * (1.0 - 0.09 * t)
        pos = f.X + t[:, None] * self.ref.v + height[:, None] * self.vertical
        J = f.I + t[:, None, None] * self.ref.J + (tangent * (1.0 - 0.09 * t))[:, None, None] * self.lateral
        cov = J @ f.C @ J.transpose(1, 2)
        neutral = (f.delta + f.neutral_color(W)).clamp(0.0, 2.0)

        def move(old, new):
            alpha = self.weight.reshape(-1, *([1] * (old.ndim - 1)))
            previous = old[f.ids]
            return old.index_copy(0, f.ids, torch.where(alpha > 0.0, torch.lerp(previous, new, alpha), previous))

        return tuple(move(a, b) for a, b in zip(orig, (pos, cov, f.o, neutral)))

    def set_material(self, data):
        x = self.f.X
        limit = float(data["limit"])
        beta = material_basis(x.detach().cpu().numpy()) @ data["coeff"]
        self.correction = x.new_tensor(limit * np.tanh(beta / limit))
        self.factor = x.new_tensor([0.299, 0.587, 0.114])
        self.high, self.width = float(data["cap"]), float(data["width"])

    def tint(self, c):
        """Use only the measured skin shoulder. Never touch corneal specular lobes."""
        ids = self.f.ids
        color = c[ids]
        y = color @ self.factor
        d = (y - self.high).clamp_min(0.0)
        excess = d * torch.rsqrt(1.0 + (d / self.width).square()) - d
        alpha = self.weight[:, None]
        value = color + alpha * (self.correction + color * (excess / y.clamp_min(0.01))[:, None])
        z = torch.where(alpha > 0.0, value.clamp(0.0, 2.0), color)
        return c.index_copy(0, ids, z)
