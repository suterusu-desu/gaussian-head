"""3D Gaussian projection for the expression parent with surface coherence.

Keep the initial free-space hair ellipsoids. Give each bound face point the
same finite normal thickness used in the first canonical 3D field. The
optional auxiliary channels are measured by the very same visibility weights
as RGB. They regularize the depth distribution over moving tissue.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..volumetric.base_rig import quat_to_rotmat
from ..volumetric.raster import project


def thickness(s, hair, original):
    """Matches the downstream canonical volume. Preserve static anisotropy."""
    if len(hair) != len(original):
        raise ValueError("Mismatched static Gaussian support")
    uv = s[:, :2]
    depth = (0.36 * uv.amin(1, keepdim=True)).clamp_min(0.017)
    return torch.cat((uv, depth), 1).index_copy(0, hair, original)


def moments(x, q, W, support):
    """Five additional channels keep the raster inside an eight-channel kernel."""
    # Centering before squaring avoids catastrophic cancellation in mm at long range.
    z = x @ W[2, :3]
    normal = quat_to_rotmat(q)[:, :, 2] @ W[:3, :3].T
    normal = torch.where(normal[:, 2:] > 0, -normal, normal)
    slope = normal[:, :2] / (1.0 - normal[:, 2:])
    values = torch.cat((z[:, None], z[:, None].square(), slope), dim=1)
    return torch.cat((support, values * support), 1)


@torch.no_grad()
def depth_normals(depth, mass, K):
    """Back-project central depth differences, with occlusion cuts excluded."""
    h, w = depth.shape
    d = depth[1:-1, 1:-1]
    dx = 0.5 * (depth[1:-1, 2:] - depth[1:-1, :-2])
    dy = 0.5 * (depth[2:, 1:-1] - depth[:-2, 1:-1])
    x = torch.arange(1, w - 1, device=d.device, dtype=d.dtype) + 0.5 - K[0, 2]
    y = torch.arange(1, h - 1, device=d.device, dtype=d.dtype) + 0.5 - K[1, 2]
    nz = -(d + x[None, :] * dx + y[:, None] * dy)
    g = torch.stack((dx * K[0, 0], dy * K[1, 1], nz), dim=-1)
    good = ((mass[1:-1, 1:-1] > 0.8) & (mass[1:-1, 2:] > 0.8) &
            (mass[1:-1, :-2] > 0.8) & (mass[2:, 1:-1] > 0.8) & (mass[:-2, 1:-1] > 0.8) &
            (dx.abs() < 2.0) & (dy.abs() < 2.0))
    return F.pad(F.normalize(g, dim=-1), (0, 0, 1, 1, 1, 1)), F.pad(good, (1, 1, 1, 1))


def distributions(features, W, K):
    mass = features[..., 0].detach().clamp(0.0, 1.0)
    aux = features[..., 1:] / features[..., :1].clamp_min(0.05)
    variance = (aux[..., 1] - aux[..., 0].square()).clamp_min(0)
    # Robust dispersion in mm. Bound the influence of genuine internal layers.
    width = (variance + 0.04).sqrt() - 0.2
    distortion = width / (1 + 0.5 * width)
    p = aux[..., 2:4]
    length = p.square().sum(dim=-1, keepdim=True)
    normals = torch.cat((2.0 * p, length - 1), -1) / (1.0 + length)
    surface, valid = depth_normals(aux[..., 0] + W[2, 3], mass, K)
    # No directional penalty at disocclusions. Alpha and color remain visible.
    surface = torch.where(valid[..., None], surface, normals.detach())
    return mass, normals, surface, distortion


def draw(x, q, s, opacity, c, W, K, size, bg, support, *, regularize=True, absgrad=False):
    extra = moments(x, q, W, support) if regularize else support
    rgb, alpha, aux, meta = project(x, q, s, opacity, c, W, K, bg, size=size, eps=0.09,
                                    extra=extra, absgrad=absgrad)
    if regularize:
        mass, normals, surface, distortion = distributions(aux, W, K)
    else:
        mass = aux[..., 0].detach().clamp(0.0, 1.0)
        normals = surface = distortion = None
    return dict(rgb=rgb, alpha=alpha[..., 0], meta=meta, surf_mask=mass,
                render_normals=normals, surf_normals=surface, distort=distortion,
                opacities=opacity)
