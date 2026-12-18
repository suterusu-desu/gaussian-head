"""Full-resolution photometric, edge, and local contrast energy losses (RD12/RD13)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

_GAUSS_CACHE: dict[tuple[torch.device, torch.dtype, int], torch.Tensor] = {}


def fullres_dssim(img1: torch.Tensor, img2: torch.Tensor, win: int = 11) -> torch.Tensor:
    """Native-resolution Gaussian-window D-SSIM for (H, W, 3) images in [0, 1]."""
    win = min(win, int(img1.shape[0]), int(img1.shape[1]))
    if win % 2 == 0:
        win = max(1, win - 1)
    key = (img1.device, img1.dtype, win)
    kernel = _GAUSS_CACHE.get(key)
    if kernel is None:
        coords = torch.arange(win, device=img1.device, dtype=img1.dtype) - win // 2
        g = torch.exp(-(coords ** 2) / (2.0 * 1.5 ** 2))
        g = g / g.sum()
        kernel = (g[:, None] * g[None, :])[None, None, :, :].repeat(3, 1, 1, 1)
        _GAUSS_CACHE[key] = kernel
    x = img1.permute(2, 0, 1)[None]
    y = img2.permute(2, 0, 1)[None]
    pad = win // 2
    mu1 = F.conv2d(x, kernel, padding=pad, groups=3)
    mu2 = F.conv2d(y, kernel, padding=pad, groups=3)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = F.conv2d(x * x, kernel, padding=pad, groups=3) - mu1_sq
    s2 = F.conv2d(y * y, kernel, padding=pad, groups=3) - mu2_sq
    s12 = F.conv2d(x * y, kernel, padding=pad, groups=3) - mu12
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2.0 * mu12 + c1) * (2.0 * s12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (s1 + s2 + c2) + 1e-8
    )
    return (1.0 - ssim).mean() * 0.5


def sobel_edge_loss(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    """Native-resolution finite-difference gradient L1 for crisp lashes, pores, and teeth."""
    dx1 = img1[:, 1:, :] - img1[:, :-1, :]
    dx2 = img2[:, 1:, :] - img2[:, :-1, :]
    dy1 = img1[1:, :, :] - img1[:-1, :, :]
    dy2 = img2[1:, :, :] - img2[:-1, :, :]
    return 0.5 * ((dx1 - dx2).abs().mean() + (dy1 - dy2).abs().mean())


def perceptual_photo_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """RD13 composite photometric loss: L1 + full-res D-SSIM + Sobel edge L1."""
    return (
        0.72 * (pred - target).abs().mean()
        + 0.24 * fullres_dssim(pred, target)
        + 0.16 * sobel_edge_loss(pred, target)
    )


def luminance_highpass(img: torch.Tensor) -> torch.Tensor:
    """3x3 local high-frequency luminance residual (used for training contrast & splitting)."""
    lum = img.mean(dim=2)[None, None]
    return (lum - F.avg_pool2d(lum, 3, 1, 1, count_include_pad=False))[0, 0]


def highfreq_radius_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """High-frequency edge + local contrast energy agreement (prevents blurry view averaging)."""
    b = luminance_highpass(pred)
    bt = luminance_highpass(target)
    pool_k = min(7, int(b.shape[0]), int(b.shape[1]))
    pool_s = max(1, min(3, pool_k))
    mag = F.avg_pool2d(torch.stack([b.abs(), bt.abs()]), pool_k, pool_s)
    return 0.22 * (b - bt).abs().mean() + 0.19 * (mag[0] - mag[1]).abs().mean()
