"""Build an actor-only pose bank and regularize novel pose combinations."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from ..raster import make_stage_cam, project


def pose_bank(samples, studies):
    allowed = np.flatnonzero(~samples.S.check)
    poses = [samples.e.new_zeros((1, 383)), samples.e[allowed]]
    for _, rows, _, _ in studies.clips.values():
        mask = rows["train"]
        if mask.dtype != bool or (mask & (rows["hold"] | ~rows["valid"])).any():
            raise ValueError("Invalid shared material training split")
        poses.append(torch.as_tensor(rows["e"][mask], device=samples.e.device, dtype=samples.e.dtype))
    bank = torch.cat(poses)
    if not torch.isfinite(bank).all():
        raise ValueError("Nonfinite pose in training set")
    return bank


def fine_excess(actual, reference, mask):
    """Only penalize excess high frequencies on opaque interior skin."""
    pair = torch.stack([actual, reference.detach()])[None]
    high = pair - F.avg_pool2d(pair, 5, stride=1, padding=2)
    support = -F.max_pool2d(-mask.detach()[None, None], 5, stride=1, padding=2)[0, 0]
    support = ((support - .8) * 6.).clamp(0., 1.)
    excess = F.relu(high[0, 0].abs() - high[0, 1].abs() - .022)
    return (excess.square() * support).sum() / support.sum().clamp_min(1.)


def unpaired_loss(net, bank, rng):
    """Two trained motions, one unseen combination, no pseudo-target imagery."""
    top, bottom = rng.integers(0, len(bank), size=2)
    pose = torch.cat([bank[top, :200], bank[bottom, 200:]])
    W, K = make_stage_cam(float(rng.uniform(-62, 62)), float(rng.uniform(-15, 15)),
                          res=640, zoom=.8, device=pose.device)
    A = net.A
    (x, cov, opacity, color) = net.field(pose, A.eye0, W, fade=False)[0]
    # Rasterize both materials through identical geometry and visibility. Do
    # not let the penalty hide primitives or flatten the character's shape.
    material = x.new_zeros(len(x)).index_fill(0, net.skin_map.full, 1.)
    luminance = x.new_tensor([.28, .59, .13])
    layers = torch.stack([color @ luminance, A.c @ luminance, material], 1)
    image = project(x.detach(), None, None, opacity.detach(), layers, W, K,
                    x.new_zeros(3), 640, A.eps, cov=cov.detach())[0]
    return fine_excess(*image.unbind(-1))
