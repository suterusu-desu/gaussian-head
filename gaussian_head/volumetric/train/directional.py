"""Choose subdivision directions from observed detail in the moving material frame."""

import torch
import torch.nn.functional as F


def edge_tensor(target, rendered):
    """Structure tensor of sensor detail still missing in the prediction, in x,y order."""
    def gradient(rgb):
        luma = rgb.mean(-1)
        x = F.pad(luma[:, 2:] - luma[:, :-2], (1, 1))
        y = F.pad(luma[2:] - luma[:-2], (0, 0, 1, 1))
        return torch.stack([x, y]) * .5

    g = gradient(target)
    energy = torch.linalg.vector_norm(g, dim=0)
    pred = torch.linalg.vector_norm(gradient(rendered), dim=0)
    # Allow the corresponding rendered edge to be a pixel away. Avoid
    # spending the resolution budget on small registration discrepancies.
    blur = F.avg_pool2d(torch.stack([energy, pred]), 3, 1, 1)
    missing = (blur[0] - blur[1]).clamp_min(0.)
    strength = (.2 * energy + missing).clamp_max(.14) / (energy.square() + .012**2)
    x, y = g.unbind(0)
    return torch.stack([x*x, x*y, y*y], -1) * strength[..., None]


def axis_energy(x, support, W, K, adjoint):
    """Pull sensor tensors back along the three deformed one-sigma axes.

    Each adjoint is the sum of screen-space tensors for a splat, weighted by
    its actual contribution after occlusion. Perspective foreshortening and
    expression shear both precede the choice of a canonical split axis.
    """
    P = K @ W[:3]
    point = x @ P[:, :3].T + P[:, 3]
    depth = point[:, 2:].clamp_min(1.)
    ray = point[:, :2] / depth
    projected = P[:, :3] @ support
    dx, dy = ((projected[:, :2] - ray[:, :, None] * projected[:, 2:]) / depth[:, :, None]).unbind(1)
    xx, xy, yy = adjoint.split(1, dim=1)
    power = xx * dx.square() + 2 * xy * dx * dy + yy * dy.square()
    # Saturate broad kernels. A single very oblique exposure must not dominate.
    return power.clamp_min(0.) / (1. + .25 * (dx.square() + dy.square()))


def choose_axes(axes, sizes, votes):
    """Change only two-way split direction, keeping both principal axes and parent count."""
    if votes.ndim != 3 or votes.shape[1:] != axes.shape or not torch.isfinite(votes).all() or (votes < 0).any():
        raise ValueError("Invalid directional evidence")
    ranked = votes.gather(2, axes[None].expand(votes.size(0), -1, -1))
    a, b = ranked[..., 0], ranked[..., 1]
    # One bounded vote per recorded take. Avoid rotating into the thin
    # normal of a surfel or following an isolated specular highlight.
    margin = (b - a) / (a + b + .03)
    eligible = (sizes[:, 1] > .17) & (sizes[:, 1] > .45 * sizes[:, 0])
    swap = eligible & ((margin > .10).sum(0) >= 2) & (margin.sum(0) > .45)
    result = axes.clone()
    result[swap, :2] = axes[swap, :2].flip(1)
    return result
