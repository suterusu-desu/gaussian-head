"""Keep measured strand transmittance when fitting against a darker studio plate."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def plate_color(image: np.ndarray) -> np.ndarray:
    """Estimate the pale backdrop from neutral rays at the edge of this shot."""
    strip = min(24, min(image.shape[:2]) // 4)
    samples = np.concatenate(
        [area.reshape(-1, 3) for area in (image[:strip], image[-strip:], image[:, :strip], image[:, -strip:])]
    )
    pale = samples[(np.ptp(samples, axis=1) <= 20) & (samples.min(1) > 147) & (samples.max(1) < 252)]
    if len(pale) < max(12, len(samples) // 100):
        raise ValueError("Need a visible neutral studio margin in each paired orbit view")
    return np.median(pale, axis=0).astype(np.float32) / 255.0


def soft_matte(target, photo, plate, background):
    """Coverage, reliability and raw transmittance of each ray seen over two known backdrops."""
    direction = plate - background
    delta = photo - target
    trans = (delta * direction).sum(-1, keepdim=True) / direction.square().sum(-1, keepdim=True).clamp_min(0.01)
    # Project the difference of the backings onto their measured color
    # difference. Off-axis changes may be bad unmixed pixels. They are
    # less reliable, but do not switch off all neighboring observations.
    transmission = trans.clamp(0.0, 1.0)
    off_axis = (delta - transmission * direction).abs().amax(-1, keepdim=True)
    return 1.0 - transmission, 1.0 / (1.0 + (off_axis / 0.055).square()), trans


def local_plate(target, photo, plate, background, cell=16, reach=9):
    """Smooth backdrop color behind the subject, continued inward from the empty pixels.

    A studio backdrop darkens toward the head. Against one flat color that shade
    would pass for a thin gray layer around the hair.
    """
    empty = ((target - background).abs().amax(-1, keepdim=True) < 0.006).to(photo.dtype)
    pack = torch.cat((photo * empty, empty), -1).permute(2, 0, 1)[None]
    total = F.avg_pool2d(pack, cell, ceil_mode=True)
    for _ in range(2):
        total = F.avg_pool2d(total, reach, 1, reach // 2)
    prior = 1.0e-3
    color = (total[:, :3] + prior * plate[:, None, None]) / (total[:, 3:] + prior)
    size = target.shape[:2]
    smooth = F.interpolate(color, size=size, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    # Beside the subject the photograph itself is the better witness.
    return torch.where(empty > 0, photo, smooth)


def paired_loss(
    rendered: torch.Tensor,
    alpha: torch.Tensor,
    target: torch.Tensor,
    photo: torch.Tensor,
    plate: torch.Tensor,
    background: torch.Tensor,
) -> torch.Tensor:
    """Supervise coverage and strand gradients with the same sorted Gaussian rays.

    Both composition equations have the same premultiplied foreground. A
    dark-on-dark fit can hide an opaque, background-colored halo. It will not
    match the recorded bright view. Estimate reliability from the target pair
    alone, so optimizing coverage cannot switch off a hard ray.
    """
    with torch.no_grad():
        direction = plate - background
        delta = photo - target
        coverage, trust, trans = soft_matte(target, photo, plate, background)
        # Near-silhouette support includes opaque wisps next to a gap.
        t = ((trans - 0.012) / 0.16).clamp(0, 1)
        edge = F.max_pool2d(t[..., 0][None], 5, 1, 2)[0, ..., None]
        chroma = (delta - trans * direction).abs().amax(-1, keepdim=True)
        confidence = 1.0 / (1.0 + (chroma / 0.052).square())
        weight = edge * confidence
    # Retain gradients through both terms, in particular through coverage.
    residual = rendered + (1.0 - alpha) * direction - photo
    # This bounded slope ignores sub-code-value noise on the studio plate.
    error = (torch.sqrt(residual.square() + 0.0001) - 0.01) * weight
    lum = residual.mean(-1)
    dx = (lum[:, 1:] - lum[:, :-1]).abs() * weight[:, 1:, 0]
    dy = (lum[1:] - lum[:-1]).abs() * weight[1:, :, 0]
    edge_loss = 0.78 * error.mean() + 0.12 * (dx.mean() + dy.mean())

    # Opaque interiors constrain the rays too. In particular, a dark collar
    # can acquire bright pinholes on a light plate while matching dark RGB.
    # Direct transmission supervision keeps that degeneracy out of the
    # color basis, including areas far from the outer silhouette.
    miss = coverage - alpha
    coverage = ((torch.sqrt(miss.square() + 0.0004) - 0.02) * trust).mean()
    photo_loss = ((torch.sqrt(residual.square() + 0.0001) - 0.01) * trust).mean()
    return 0.65 * edge_loss + 0.29 * photo_loss + 0.44 * coverage


class PhotographicBacking:
    """The raw plate associated with each training camera, with no check-frame statistics."""

    def __init__(self, frames, shape, train_ids, device):
        if frames.shape != (*shape[:3], 3) or frames.dtype != np.uint8:
            raise ValueError("Expected one original RGB uint8 plate per calibrated neutral view")
        ids = list(train_ids)
        self.indices = {int(i): j for j, i in enumerate(ids)}
        if not ids or len(self.indices) != len(ids) or min(ids) < 0 or max(ids) >= len(frames):
            raise ValueError("Expected distinct neutral training indices")
        colors = np.stack([plate_color(frames[i]) for i in ids])
        self.colors = torch.as_tensor(colors, device=device)
        self.frames = torch.as_tensor(frames[ids], device=device)

    def matte(self, index, target, background):
        j = self.indices[int(index)]
        photo = self.frames[j].float() / 255.0
        return soft_matte(target, photo, local_plate(target, photo, self.colors[j], background), background)[:2]

    def loss(self, index, rendered, alpha, target, background):
        j = self.indices[int(index)]
        return paired_loss(rendered, alpha, target, self.frames[j].float() / 255.0, self.colors[j], background)
