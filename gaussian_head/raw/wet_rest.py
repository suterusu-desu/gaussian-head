"""Fit bounded globe-local residuals on the neutral orbit through native GS visibility."""

from dataclasses import dataclass

import numpy as np
import torch

from ..volumetric.optics import RestLight, integrate
from .wet_lids import archive, pose


def orbit_ids(seq):
    """Match real, training-only yaw and pitch cameras in front of the face."""
    allowed = seq.split.neutral_train()
    W = seq.scene["W"][allowed]
    yaw = np.rad2deg(np.arctan2(W[:, 2, 0], W[:, 0, 0]))
    pitch = np.rad2deg(np.arcsin(np.clip(W[:, 2, 1], -1, 1)))
    goals = [(y, 0.0) for y in (-50, -35, -30, -20, -10, 0, 10, 20, 30, 35, 50)]
    goals.extend((0.0, p) for p in (-25, -15, 0, 15, 25))
    return np.unique([allowed[np.argmin((yaw - y) ** 2 + (pitch - p) ** 2)] for y, p in goals])


@dataclass
class RestView:
    # Each camera has its own sparse set of visible globe carriers.
    ids: torch.Tensor
    row: torch.Tensor
    slots: torch.Tensor
    weight: torch.Tensor
    basis: torch.Tensor
    base: torch.Tensor
    residual: torch.Tensor
    confidence: torch.Tensor

    def combine(self, channels):
        return self.residual.new_zeros(self.residual.shape).index_add_(
            0, self.row, channels[self.slots] * self.weight
        )

    def evaluate(self, C):
        z = (C[:, self.ids] * self.basis[:, None, None]).sum(0)
        h = torch.tanh(z / 0.42)
        color = self.base + 0.42 * h * self.confidence
        error = self.combine(color.clamp(0.0, 2.0) - self.base) - self.residual
        robust = error * torch.rsqrt(1.0 + (error / 0.047) ** 2)
        slope = (1.0 - h.square()) * self.confidence * torch.where(color < 0.0, 0.01, 1.0)
        adj = torch.zeros_like(color).index_add_(0, self.slots, robust[self.row] * self.weight)
        gradient = self.basis[:, None, None] * (adj * slope)[None]
        return error.abs().mean(), gradient


@torch.no_grad()
def fit_residual(views, count, steps=95):
    if not views:
        raise ValueError("Need visible neutral training views for rest irradiance")
    C = views[0].base.new_zeros((3, count, 3))
    penalty = C.new_tensor([0.002, 0.006, 0.006])[:, None, None]
    mom = torch.zeros_like(C)
    var = torch.zeros_like(C)
    initial = best = None
    for step in range(steps + 1):
        grad = penalty * C
        losses = []
        for view in views:
            err, part = view.evaluate(C)
            grad.index_add_(1, view.ids, part)
            losses.append(err)
        mae = torch.stack(losses).mean()
        if step == 0:
            initial = mae
            best = mae
            params = C.clone()
        if step % 5 == 0 or step == steps:
            if not torch.isfinite(mae):
                raise ValueError("Nonfinite rest-light calibration")
            if mae < best:
                params = C.clone()
                best = mae
        if step == steps:
            break
        mom.lerp_(grad, 0.11)
        var.lerp_(grad.square(), 0.02)
        rate = 0.032 * (0.95 - 0.80 * step / steps)
        C.addcdiv_(mom, var.sqrt() + 1.0e-6, value=-rate)
    if not best < initial:
        raise ValueError("Neutral ocular fitting did not reduce training residuals")
    return params, [float(255 * initial), float(255 * best)]


@torch.no_grad()
def neutral_views(net, cap, transport):
    A = net.A
    seq = cap.sequence
    e, g = pose(net, np.zeros(383, "f"), np.zeros(2, "f"))
    gl = A.globe
    rest = net.lid_field.rest
    axis = RestLight.axis(rest)
    side = (A.x[gl, 0] > 4.0).long()
    views = []
    for i in orbit_ids(seq):
        W, K = [A.x.new_tensor(seq.scene[key][i]) for key in ("W", "K")]
        field, _, _, V, _ = net.field(e, g, W)
        image, _, witness, meta = integrate(
            field, W, K, A.bg, 720, A.eps, gl, net.reflection.packet, witness=True
        )
        visible = witness[:, :, 3]
        y, x = torch.where(visible > 0.0001)
        if len(x) < 16:
            continue
        row, all_ids, weight, _ = transport(meta, torch.stack([x, y], 1))
        vis = visible[y, x]
        check = torch.zeros_like(vis).index_add_(0, row, weight)
        if not torch.isfinite(check).all() or (check - vis).abs().max() > 0.002:
            raise ValueError("Rest calibration differs from native globe visibility")
        ids, slots = torch.unique(all_ids, return_inverse=True)
        p = V[net.lid_field.vertices]
        dist = (p[:, :18] - rest[:, :18]).square().sum(2).mean(1)
        tilt = (RestLight.axis(p) - axis).square().sum(1)
        q = dist / 0.51**2 + tilt / 0.11**2
        alpha = ((5.0 - q) / 2.0).clamp(0.0, 1.0)
        trust = (-q).exp() * alpha.square() * (3.0 - 2.0 * alpha)
        target = A.x.new_tensor(seq.image(seq.size + i))[y, x] / 255.0
        basis = torch.cat([W.new_ones(1), -W[2, :2]])
        views.append(
            RestView(
                ids,
                row,
                slots,
                weight[:, None],
                basis,
                field[3][gl[ids]],
                target - image[y, x],
                trust[side[ids], None],
            )
        )
    return views


def bake_rest(net, cap, out, transport):
    views = neutral_views(net, cap, transport)
    C, errors = fit_residual(views, len(net.A.globe))
    print("neutral globe views", len(views), "RGB training MAE", errors, flush=True)
    path = out / "rest-light.npz"
    digest = archive(path, gl=net.A.globe.cpu().numpy(), C=C.cpu().numpy())
    net.reflection.rest_light = RestLight(net, path)
    return path, {"amount": 1.0, "source": "neutral", "sha256": digest}, errors
