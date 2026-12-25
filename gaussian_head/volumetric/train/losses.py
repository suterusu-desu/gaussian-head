"""Photometric, perceptual, edge, landmark, and optimization utilities for volumetric training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

_GAUSS_CACHE: dict[tuple[torch.device, torch.dtype, int], torch.Tensor] = {}


@dataclass(frozen=True)
class Refinement:
    """Optional training terms, all of them off in the default instance."""

    view_ratio: float = 1.0  # share of splats that may change color with the view
    perceptual: float = 0.0  # weight of the VGG-19 feature distance, last quarter of training only
    backdrop: float = 0.0  # weight of the matte loss, with a new random backdrop every step
    normal_axis: float = 0.0  # weight of the sign-free normal agreement of bound surfels

    def __post_init__(self):
        if not 0.0 < self.view_ratio <= 1.0 or min(self.perceptual, self.backdrop, self.normal_axis) < 0.0:
            raise ValueError("Expected a view ratio in (0, 1] and nonnegative loss weights")


PLAIN = Refinement()


def ssim_map(img1: torch.Tensor, img2: torch.Tensor, win: int = 11) -> torch.Tensor:
    """Full-resolution Gaussian-window SSIM at every pixel and color."""
    key = (img1.device, img1.dtype, win)
    if key not in _GAUSS_CACHE:
        coords = torch.arange(win, device=img1.device, dtype=img1.dtype) - win // 2
        g = torch.exp(-(coords**2) / (2.0 * 1.5**2))
        g = g / g.sum()
        k2d = (g[:, None] * g[None, :])[None, None, :, :].repeat(3, 1, 1, 1)
        _GAUSS_CACHE[key] = k2d
    kernel = _GAUSS_CACHE[key]
    x = img1.permute(2, 0, 1)[None]
    y = img2.permute(2, 0, 1)[None]
    pad = win // 2
    mu1 = F.conv2d(x, kernel, padding=pad, groups=3)
    mu2 = F.conv2d(y, kernel, padding=pad, groups=3)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = F.conv2d(x * x, kernel, padding=pad, groups=3) - mu1_sq
    s2 = F.conv2d(y * y, kernel, padding=pad, groups=3) - mu2_sq
    s12 = F.conv2d(x * y, kernel, padding=pad, groups=3) - mu12
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2 * mu12 + c1) * (2 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1 + s2 + c2) + 1e-8)
    return ssim[0].permute(1, 2, 0)


def fullres_dssim(img1: torch.Tensor, img2: torch.Tensor, win: int = 11) -> torch.Tensor:
    """Full-resolution Gaussian-window D-SSIM (no downsampling)."""
    return (1.0 - ssim_map(img1, img2, win)).mean() * 0.5


def sobel_edge_loss(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    """Native-resolution finite-difference edge L1 loss for crisp lashes, teeth, lips, and pores."""
    dx1 = img1[:, 1:, :] - img1[:, :-1, :]
    dx2 = img2[:, 1:, :] - img2[:, :-1, :]
    dy1 = img1[1:, :, :] - img1[:-1, :, :]
    dy2 = img2[1:, :, :] - img2[:-1, :, :]
    return 0.5 * ((dx1 - dx2).abs().mean() + (dy1 - dy2).abs().mean())


def percept(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Standard volumetric photometric + structural + edge loss."""
    return 0.72 * (pred - target).abs().mean() + 0.24 * fullres_dssim(pred, target) + 0.16 * sobel_edge_loss(pred, target)


class FeatureLoss(torch.nn.Module):
    """Distance between frozen features of two images, each normalized over its channels."""

    MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    TAPS = (3, 8, 17, 26)  # last ReLU of the first four VGG-19 blocks

    def __init__(self, layers, taps=TAPS):
        super().__init__()
        self.layers, self.taps = layers.eval().requires_grad_(False), taps
        self.register_buffer("mean", torch.tensor(self.MEAN)[:, None, None])
        self.register_buffer("std", torch.tensor(self.STD)[:, None, None])

    @classmethod
    def load(cls, device):
        """ImageNet VGG-19 from torchvision, or nothing when it cannot be had."""
        try:
            from torchvision.models import VGG19_Weights, vgg19

            layers = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[: cls.TAPS[-1] + 1]
        except (ImportError, OSError, RuntimeError) as error:
            print("Perceptual loss skipped, no VGG-19 features:", error, flush=True)
            return None
        for layer in layers:
            if isinstance(layer, torch.nn.ReLU):
                layer.inplace = False
        return cls(layers).to(device)

    def features(self, image):
        x = (image.permute(2, 0, 1)[None] - self.mean) / self.std
        found = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i in self.taps:
                found.append(x)
        return found

    def forward(self, pred, target):
        with torch.autocast(pred.device.type, dtype=torch.bfloat16):
            with torch.no_grad():
                goal = self.features(target)
            found = self.features(pred)
        unit = lambda t: F.normalize(t.float(), dim=1, eps=1.0e-6)
        return sum((unit(a) - unit(b)).square().sum(1).mean() for a, b in zip(found, goal, strict=True)) / len(goal)


def over_backdrop(image, coverage, old, new):
    """Replace the backdrop seen through an already composited image."""
    return image + (1.0 - coverage) * (new - old)


def random_backdrop(background, trust):
    """A new color centered on the known backdrop, which stays where coverage is uncertain.

    Uniform colors average to mid gray, so any haze that remains would be painted
    gray. Around the known backdrop, haze gains nothing from a color of its own.
    """
    return background + trust * (torch.rand(3, device=background.device) - 0.5)


def matte_loss(alpha, coverage, trust):
    """Robust distance of rendered from photographed coverage, soft wisps included."""
    return (robust(alpha - coverage, 0.02) * trust).mean()


class ViewGate:
    """Reserves higher-order harmonics for the splats whose color really depends on the view.

    A diffuse splat gets contradicting gradients on its harmonics that cancel over
    the views. A glossy one gets a consistent pull. Sum the signed gradients at
    zero harmonics, keep the strongest share, and hold all others at zero.
    """

    def __init__(self, harmonics, ratio):
        self.ratio = ratio
        self.pull = torch.zeros_like(harmonics)

    @torch.no_grad()
    def observe(self, harmonics):
        """Take the gradient of one step, and withhold it from the optimizer."""
        if harmonics.grad is not None:
            self.pull += harmonics.grad
            harmonics.grad = None

    @torch.no_grad()
    def close(self, harmonics, eligible=None):
        """Clear the harmonics of all but the chosen splats, and return who was chosen."""
        score = self.pull.flatten(1).norm(dim=1)
        eligible = torch.ones_like(score, dtype=torch.bool) if eligible is None else eligible
        count = round(self.ratio * int(eligible.sum()))
        chosen = ~eligible
        chosen[torch.topk(score.masked_fill(~eligible, -1.0), count).indices] = True
        harmonics[~chosen] = 0.0
        return chosen


def hold_views(harmonics, chosen):
    """Keep the harmonics of diffuse splats at zero during one optimizer step."""
    if harmonics.grad is not None:
        harmonics.grad[~chosen] = 0.0


def freespace_crit(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """2x prefiltered 7x7 moment SSIM + L1 criterion used in initial free-space 3DGS reconstruction."""
    A, B = [F.avg_pool2d(x.permute(2, 0, 1)[None], 2, 2) for x in (a, b)]
    ma, mb, aa, bb, ab = F.avg_pool2d(
        torch.cat((A, B, A * A, B * B, A * B), 1), 7, 1, 3, count_include_pad=False
    ).chunk(5, 1)
    s = (((2 * ma * mb + 0.0001) * (2 * (ab - ma * mb) + 0.0009)) / (
        (ma**2 + mb**2 + 0.0001) * (aa + bb - ma**2 - mb**2 + 0.0009)
    )).mean()
    return 0.8 * (a - b).abs().mean() + 0.2 * (1.0 - s)


def band(y: torch.Tensor) -> torch.Tensor:
    """High-pass microtexture luminance band (training objective only; never applied at inference)."""
    lum = y.mean(2)[None, None]
    return (lum - F.avg_pool2d(lum, 3, 1, 1, count_include_pad=False))[0, 0]


def radius_loss(y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """High-frequency detail & local contrast energy agreement."""
    b = band(y)
    bt = band(z)
    mag = F.avg_pool2d(torch.stack([b.abs(), bt.abs()]), 7, 3)
    return 0.22 * (b - bt).abs().mean() + 0.19 * (mag[0] - mag[1]).abs().mean()


def robust(t: torch.Tensor, d: float = 0.015) -> torch.Tensor:
    """Charbonnier robust error sqrt(t^2 + d^2) - d."""
    return torch.sqrt(t.square() + d * d) - d


def bbox(pts: np.ndarray, dx: float, dy: float, res: int = 720) -> tuple[slice, slice]:
    """Build a valid integer image ROI slice around 2D landmarks."""
    a = pts.min(0)
    b = pts.max(0)
    left, top = np.maximum(a - [dx, dy], 0).astype(int)
    right, bottom = np.minimum(b + [dx, dy], res).astype(int)
    if right - left < 32 or bottom - top < 32:
        raise RuntimeError("Empty training ROI")
    return (slice(int(top), int(bottom)), slice(int(left), int(right)))


def make_optimizer(seq: list[tuple[torch.Tensor, float]], eps: float = 1.0e-11) -> torch.optim.Adam:
    return torch.optim.Adam([dict(params=[v.requires_grad_()], lr=r, start=r) for v, r in seq], eps=eps, fused=True)


def at_rate(opt: torch.optim.Optimizer, scale: float) -> None:
    for g in opt.param_groups:
        g["lr"] = g["start"] * scale


def nn_clip(net: torch.nn.Module, max_norm: float = 0.28) -> torch.Tensor:
    return torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm, foreach=True)


def glr729_reprojection_loss(
    V_def: torch.Tensor,
    W: torch.Tensor,
    K: torch.Tensor,
    lm_idx: torch.Tensor,
    lm_weights: torch.Tensor,
    target_xy: torch.Tensor,
    target_sig: torch.Tensor,
    res: float = 720.0,
    *,
    rest: torch.Tensor | None = None,
) -> torch.Tensor:
    """Inverse-sigma weighted Huber reprojection loss on exact 729-vertex landmarks.

    `rest` is where the detector sees each landmark of a resting face, relative to the mesh, in mm.
    """
    pts = V_def[lm_idx]
    if rest is not None:
        pts = pts + rest
    pc = (W[:3, :3] @ pts.T).T + W[:3, 3]
    z = pc[:, 2:3].clamp_min(10.0)
    uv = (K @ pc.T).T[:, :2] / z
    diff = uv - target_xy
    conf = (1.0 / target_sig.clamp_min(1.0).square()) * (target_sig < 8.5).float()
    w = conf * lm_weights
    w_sum = w.sum().clamp_min(1e-6)
    dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-6)
    huber = torch.where(dist < 2.0, 0.5 * dist * dist, 2.0 * (dist - 1.0))
    return (w * huber).sum() / w_sum / res


def build_glr_landmark_weights(rig, lm_idx: torch.Tensor) -> torch.Tensor:
    """Focus landmark reprojection strictly on apertures and intraoral anatomy."""
    idx_np = lm_idx.cpu().numpy()
    w = np.zeros(len(idx_np), dtype=np.float32)
    G = rig.G
    for grp, wt in [
        ("eyes", 2.5),
        ("eyelid_keepabove", 3.0),
        ("upper_lip", 2.5),
        ("lower_lip", 2.5),
        ("upper_teeth_and_gums", 4.0),
        ("lower_teeth_and_gums", 4.5),
        ("tongue", 2.0),
    ]:
        if grp in G:
            w = np.maximum(w, np.where(G[grp][idx_np], wt, 0.0))
    return torch.as_tensor(w, dtype=torch.float32, device=rig.device)
