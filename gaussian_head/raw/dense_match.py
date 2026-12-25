"""Dense subpixel matches between video frames, without learned weights.

A regular grid of source pixels is followed into other frames by registering
small normalized patches from coarse to fine. Every match carries the 2x2
information of its patch, so an edge constrains only the direction across it.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..volumetric.train.backing import plate_color


def pyramid(frames, levels=4, device="cuda"):
    """Gray level at each scale (1, 1, N, H, W)."""
    result = [[] for _ in range(levels)]
    tone = torch.tensor([0.299, 0.587, 0.114], device=device)
    blur = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=device) / 16.0
    for part in np.array_split(np.arange(len(frames)), max(1, len(frames) // 16)):
        gray = (
            torch.as_tensor(np.asarray(frames[part]), device=device).float() @ tone
        )[:, None] / 255.0
        for level in range(levels):
            if level:
                gray = F.conv2d(
                    F.pad(gray, (2, 2, 2, 2), mode="replicate"),
                    (blur[:, None] * blur)[None, None],
                )
                gray = F.avg_pool2d(gray, 2)
            result[level].append(gray.transpose(0, 1)[None])
    return [torch.cat(level, 2) for level in result]


def subject(frames, *, margin=8, threshold=0.07, device="cuda"):
    """Pixels at least `margin` inside the photographed silhouette, over a pale studio backdrop."""
    inside = []
    for image in frames:
        image = np.asarray(image)
        plate = torch.as_tensor(plate_color(image), device=device)
        distance = (
            (torch.as_tensor(image, device=device) / 255.0 - plate).abs().amax(-1)
        )
        mask = (distance > threshold)[None, None].float()
        # Close pinholes, drop loose hair, then keep clear of the occluding contour.
        mask = -F.max_pool2d(
            -F.max_pool2d(mask, 9, 1, 4), 9 + 2 * margin, 1, 4 + margin
        )
        inside.append(mask[0, 0] > 0.5)
    return torch.stack(inside)


def sample(stack, index, xy):
    """Bilinear lookup in images `index` (P,) at pixel positions (P, M, 2). Centers lie at half integers."""
    n, h, w = stack.shape[2:]
    # The stack is one volume, read exactly at the depth of an image.
    layer = ((index + 0.5) * (2.0 / n) - 1.0).to(xy.dtype)[:, None].expand(xy.shape[:2])
    spot = torch.stack(
        (xy[..., 0] * (2.0 / w) - 1.0, xy[..., 1] * (2.0 / h) - 1.0, layer), -1
    )
    found = F.grid_sample(
        stack,
        spot[None, None],
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return found[0, 0, 0]


def _follow(levels, sizes, source, target, p, q, warp, radius, iterations):
    """Register patches of `source` at p into `target` near q. `warp` maps source to target offsets."""
    axis = torch.arange(-radius, radius + 1, device=p.device, dtype=p.dtype)
    offset = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1).reshape(-1, 2)
    axis = torch.arange(-radius - 1, radius + 2, device=p.device, dtype=p.dtype)
    margin = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1).reshape(-1, 2)
    weight = torch.exp(-0.5 * offset.square().sum(1) / (0.55 * radius) ** 2)
    weight = (weight / weight.sum())[None]
    start = q.clone()
    for level, steps in iterations:
        scale = 2.0**level
        stack = levels[level]
        patch = sample(stack, source, p[:, None] / scale + margin).view(
            len(p), 2 * radius + 3, 2 * radius + 3
        )
        value = patch[:, 1:-1, 1:-1].flatten(1)
        slope = torch.stack(
            (
                patch[:, 1:-1, 2:] - patch[:, 1:-1, :-2],
                patch[:, 2:, 1:-1] - patch[:, :-2, 1:-1],
            ),
            -1,
        )
        slope = 0.5 * slope.flatten(1, 2)
        value = value - (weight * value).sum(1, keepdim=True)
        spread = (weight * value.square()).sum(1, keepdim=True).add(1.0e-7).sqrt()
        value = value / spread
        slope = slope / spread[..., None]
        # Gain and offset are free, so remove what they could explain.
        slope = slope - (weight[..., None] * slope).sum(1, keepdim=True)
        slope = slope - value[..., None] * (
            weight[..., None] * value[..., None] * slope
        ).sum(1, keepdim=True)
        normal = torch.einsum("m,pma,pmb->pab", weight[0], slope, slope)
        # Damp by the noise of a compressed 8-bit frame relative to this patch.
        damp = (0.004 / spread).square() + 1.0e-3
        solve = torch.linalg.inv(
            normal + damp[..., None] * torch.eye(2, device=p.device, dtype=p.dtype)
        )
        bent = torch.einsum("pab,mb->pma", warp, offset)
        for k in range(steps + 1):
            seen = sample(stack, target, q[:, None] / scale + bent)
            seen = seen - (weight * seen).sum(1, keepdim=True)
            seen = (
                seen / (weight * seen.square()).sum(1, keepdim=True).add(1.0e-7).sqrt()
            )
            if k < steps:
                move = torch.einsum(
                    "pab,pb->pa",
                    solve,
                    torch.einsum("m,pma,pm->pa", weight[0], slope, value - seen),
                )
                move = move * (1.5 / move.norm(dim=1, keepdim=True).clamp_min(1.5))
                q = q + scale * torch.einsum("pab,pb->pa", warp, move)
    score = (weight * value * seen).sum(1)
    reach = 4.0 * 2.0 ** max(level for level, _ in iterations)
    size = torch.tensor(sizes, device=q.device, dtype=q.dtype)
    ok = (
        ((q - start).norm(dim=1) < reach)
        & (q > 1).all(1)
        & (q < size - 1).all(1)
        & q.isfinite().all(1)
    )
    # Covariance of the position in target pixels at the last scale.
    noise = (2.0 * (1.0 - score).clamp_min(0.0) + 0.02) / (2.0 * radius**2)
    covariance = noise[:, None, None] * scale**2 * warp @ solve @ warp.transpose(1, 2)
    return q, covariance, score, ok


class Matcher:
    """Follows grid pixels between frames of one image stack."""

    def __init__(self, frames, device="cuda", levels=4):
        self.levels = pyramid(frames, levels, device)
        self.size = (frames.shape[2], frames.shape[1])
        self.device = device

    def follow(
        self,
        source,
        target,
        p,
        q,
        warp=None,
        *,
        radius=5,
        iterations=((2, 4), (1, 3), (0, 3)),
        backward=1.0,
        floor=0.15,
        least=0.75,
        chunk=60_000,
    ):
        """Matches of flat point lists. Returns positions and square roots of their information.

        The root is zero for a rejected match, and close to one for a sharp corner.
        """
        if warp is None:
            warp = torch.eye(2, device=p.device, dtype=p.dtype).expand(len(p), 2, 2)
        found, roots = (
            torch.empty_like(q),
            torch.zeros(len(q), 2, 2, device=q.device, dtype=q.dtype),
        )
        fine = ((0, 3),)
        for part in torch.arange(len(p), device=p.device).split(chunk):
            s, t, a = source[part], target[part], warp[part]
            y, cov, score, ok = _follow(
                self.levels, self.size, s, t, p[part], q[part], a, radius, iterations
            )
            ok &= score > least
            back = torch.linalg.inv(a)
            home, *_ = _follow(
                self.levels, self.size, t, s, y, p[part].clone(), back, radius, fine
            )
            miss = (home - p[part]).norm(dim=1)
            ok &= miss < backward
            eye = torch.eye(2, device=p.device, dtype=p.dtype)
            cov = cov + (floor**2 + 0.25 * miss.square())[:, None, None] * eye
            root = floor * torch.linalg.cholesky(
                torch.linalg.inv(cov.double())
            ).transpose(1, 2).to(p.dtype)
            found[part] = y
            roots[part] = torch.where(ok[:, None, None], root, torch.zeros_like(root))
        return found, roots.nan_to_num(0.0)
