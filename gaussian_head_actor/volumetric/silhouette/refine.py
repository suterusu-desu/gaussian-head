# SPDX-License-Identifier: MIT
"""Local 3D material recovery after correcting excessive optical depth."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from ..raster import ensure_gsplat
from ..train.backing import PhotographicBacking
from ..train.freespace import _draw_freespace
from ..train.losses import at_rate, band, make_optimizer, robust
from . import Visibility
from .evidence import measure, ratio, sheet_model, transmission


class Plates(NamedTuple):
    W: torch.Tensor
    K: torch.Tensor
    bg: torch.Tensor
    backing: PhotographicBacking
    target: torch.Tensor
    ids: np.ndarray
    eps: float

    def observation(self, i):
        j = self.backing.indices[int(i)]
        photo = self.backing.frames[j].float() / 255.0
        target = self.target[j].float() / 255.0
        plate = self.backing.colors[j]
        tr, trust = transmission(photo, target, plate, self.bg)
        return photo, target, plate, tr, trust

    def render(self, field, layer, i):
        x, q, s, o, c, H = field
        if layer is not None:
            o = layer.apply(x, o, self.W[i])
        return _draw_freespace(
            [x, q, s, o, c, H], self.W[i], self.K[i], self.bg, eps=self.eps, with_alpha=True
        )


def exposure(field, layer, plates):
    """Find the fixed 3D sites whose *new* visibility explains a residual.

    An opacity correction can reveal bright substrate or a missing occluder.
    Recover those sites using the exact visibility derivative of the raster.
    Use a small neighborhood for strand edges. Never move an articulated site.
    """
    raster, _ = ensure_gsplat()
    x, q, s, o, _, _ = field
    features = o.new_zeros((len(x), 3), requires_grad=True)
    total, peak = torch.zeros_like(features), torch.zeros_like(features)
    for i in plates.ids:
        with torch.no_grad():
            _, target, _, tr, trust = plates.observation(i)
            base, a0 = plates.render(field, None, i)
            image, a = plates.render(field, layer, i)
            exposed = (a0 - a).squeeze(-1)
            jump = (image - base).abs().amax(-1)
            hurt = (image - target).abs().amax(-1) - (base - target).abs().amax(-1)
            holes = (1.0 - tr - a[..., 0]).relu()
            hot = ((jump + exposed.abs() - 0.025) / 0.18).clamp(0.0, 1.0) * trust
            leak = (image - target).mean(-1).clamp_min(0.0) * hot
            weight = torch.stack([hot, (hurt.relu() + holes) * hot, leak], 0)
            weight = F.max_pool2d(weight[None], 5, 1, 2)[0].permute(1, 2, 0)
        v, _, _ = raster(
            x, q, s, layer.apply(x, o, plates.W[i]), features,
            plates.W[i:i+1], plates.K[i:i+1], target.shape[1], target.shape[0],
            packed=False, eps2d=plates.eps, near_plane=1.0, far_plane=5000.0,
        )
        derivative = torch.autograd.grad(v, features, weight[None].contiguous())[0]
        total += derivative
        torch.maximum(peak, derivative, out=peak)
    return total, peak


def recover(field, layer, free, attachment, plates, epochs=5):
    """Five short color and footprint passes over exposed strand support."""
    total, peak = exposure(field, layer, plates)
    changed = (total[:, 1] > 0.004) & (peak[:, 1] > 0.00054)
    # Keep the terminal contour fit from changing the cervical material.
    idx = (free & changed & (attachment < 0.12)).nonzero().flatten()
    x, q, s, o, c, H = (v[idx] for v in field)
    print("Exposed strand sites", len(idx), flush=True)
    if not idx.numel():
        return idx, [v[idx] for v in field]

    critical = (0.07 + (peak[idx, 2] * 60.0).clamp(0.0, 1.0) * 0.93)[:, None]
    delta = torch.zeros_like(c)
    lamp = torch.zeros_like(c[:, :1])
    logit = torch.logit(o.clamp(0.00003, 0.99997))
    move, grow, tip = torch.zeros_like(x), torch.zeros_like(s), torch.zeros_like(q)
    opt = make_optimizer([
        (move, 0.029), (grow, 0.023), (tip, 0.011), (logit, 0.068), (delta, 0.067), (lamp, 0.11),
    ])

    def updated():
        # A shared gain preserves spectral ratios and angular variation.
        gain = torch.exp(torch.tanh(lamp) * 1.67 * critical)
        return [
            x + move.tanh() * 0.35,
            F.normalize(q + tip.tanh() * 0.017, dim=1),
            (s * (grow.tanh() * 0.6).exp()).clamp_min(0.012),
            logit.sigmoid(),
            c * gain + 0.035 * delta.tanh() * critical,
            H * gain[:, :, None],
        ]

    rng = np.random.default_rng(12298)
    for epoch in range(epochs):
        at_rate(opt, max(0.08, 0.5 + 0.5 * np.cos(np.pi * epoch / epochs)))
        losses = []
        for i in rng.permutation(plates.ids):
            photo, target, plate, tr, trust = plates.observation(i)
            opt.zero_grad(set_to_none=True)
            changed = [base.index_copy(0, idx, update) for base, update in zip(field, updated(), strict=True)]
            y, a = plates.render(changed, layer, i)
            pale = y + (1.0 - a) * (plate - plates.bg)
            miss = tr + a[..., 0] - 1.0
            raw = (0.42 + 0.58 * trust) * (1.0 + 1.5 * tr * (1.0 - tr)) * (
                0.90 * robust(miss, 0.023) + 0.87 * robust(pale - photo).mean(-1)
                + 0.45 * robust(y - target).mean(-1)
            )
            tail = 0.65 * (pale - photo).square().mean() + 0.88 * miss.square().mean()
            reg = (0.000018 * (lamp.square().mean() + delta.square().mean())
                   + 0.00003 * (grow.square().mean() + move.square().mean()))
            loss = raw.mean() + tail + 0.56 * band(pale - photo).abs().mean() + reg
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        print("Material pass", epoch + 1, float(torch.stack(losses).mean()), flush=True)
    with torch.no_grad():
        return idx, updated()


def identify(q, s, part, contours, evidence, W):
    data = {key: torch.as_tensor(v, device=q.device) for key, v in contours.items()}
    root = data["attachment"]
    sheet = sheet_model(q, s, W, (part == 1) & (root < 0.12), evidence)
    sites = data["terminal"]
    interference = ratio(evidence)[sites]
    limit = torch.where(root[sites] > 0.23, 0.002, 0.008)
    eligible = (interference > limit) & (evidence.views[sites] > 3)
    if not torch.all(part[sites] == 1):
        raise ValueError("Unexpected articulated terminal observation")
    confidence = ((data["peak"] - 1.4) / 1.8).clamp(0.0, 1.0) * (interference / 0.009).clamp(0.0, 1.0)
    return Visibility(*sheet, sites[eligible], data["coefficients"][eligible], confidence[eligible])


def pack(layer, idx, repaired, transfer):
    arrays = dict(layer._asdict(), repair=idx, **dict(zip("xqsocH", repaired, strict=True)))
    result = {}
    for key, value in arrays.items():
        x = value.detach().cpu().numpy()
        if key in ("sheet", "terminal", "repair"):
            x = transfer[x]
            if np.any(x < 0) or np.any(np.diff(x) <= 0):
                raise ValueError(f"Failed dense transfer of {key}")
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite {key} during visibility calibration")
        result[key] = x
    return result


def reconstruct(field, contours, W, K, photos, composites, ids, background):
    device = torch.device("cuda")
    base = [field[k].to(device) for k in "xqsocH"]
    part = field["part"].to(device)
    attachment = torch.as_tensor(contours["attachment"], device=device)
    backing = PhotographicBacking(photos, composites.shape, ids, device)
    plates = Plates(
        torch.as_tensor(W, device=device), torch.as_tensor(K, device=device),
        torch.as_tensor(background, device=device), backing,
        torch.as_tensor(composites[ids], device=device), ids, field["eps"],
    )
    evidence = measure(
        *base[:4], field["eps"], plates.W, plates.K, plates.bg, backing, plates.target, ids
    )
    layer = identify(base[1], base[2], part, contours, evidence, plates.W[ids])
    print("Incidence and terminal corrections", len(layer.sheet), len(layer.terminal), flush=True)
    idx, repaired = recover(base, layer, part == 1, attachment, plates)
    return pack(layer, idx, repaired, contours["index"])
