"""MIT. Separate diffuse lid spill and reflected energy on the same visibility rays."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..optics import coordinates, integrate, view_rays
from .entrance import axis, radius_on_ray, smooth
from .support import local_frame, tail_mass


def excess(x, cov, opacity, color, pose, W, lid, cal):
    """Isolate unsupported Gaussian tails with a large positive material excursion."""
    side = lid.side
    dist, sigma, along, guard, _ = local_frame(x, cov, pose, side, lid.top, lid.lock)
    mass = tail_mass(dist, sigma, opacity, lid.limits)
    # Probe one standard deviation toward the opening in the tarsal frame.
    inward = x + along / sigma[:, None]
    camera = -W[:3, :3].T @ W[:3, 3]
    rho, cosine, _ = radius_on_ray(inward, pose, camera, side, cal.vertical, cal.chart, cal.shape)
    cone = smooth((0.83 - rho) / 0.39) * smooth((cosine - 0.10) / 0.34)
    energy = color.mean(1)
    light = smooth((energy - 0.33) / 0.32)
    drift = smooth((energy - lid.rest_color - 0.11) / 0.19)
    broad = smooth((sigma - 0.68) / 0.59)
    reaches = smooth((mass[:, 2] - 0.010) / 0.04)
    within = smooth((dist + sigma - 1.4) / 1.2)
    unsupported = smooth(((mass - lid.supported).amax(1) - 0.009) / 0.05)
    pulse = within * broad * reaches * light * cone * lid.confidence * drift * guard * unsupported
    return (color - 0.055).clamp_min(0.0) * pulse[:, None]


def _radius(ray, side, pose, W, cal):
    """Evaluate the existing refracted entrance ellipse directly on optical rays."""
    center, n = axis(pose)
    ex = F.normalize(torch.cross(n, cal.vertical.expand_as(n), dim=1), dim=1)
    ey = torch.cross(ex, n, dim=1)
    chart = cal.chart
    origin = center + chart[:, :1] * ex + chart[:, 1:2] * ey + chart[:, 4:5] * n
    camera = -W[:3, :3].T @ W[:3, 3]
    delta = camera - origin
    distance = delta.norm(dim=1)
    view = F.normalize(delta, dim=1)
    t = view[side]
    radial = (t - ray / (t * ray).sum(1, keepdim=True).clamp_min(0.1)) * (distance / cal.radius)[side, None]
    k, d, r = cal.shape.unbind()
    h = 1.0 - (view * n).sum(1).clamp(-1.0, 1.0).square()
    width2 = 1.0 - (1.0 - k.square()) * h
    a = (radial * n[side]).sum(1)
    q = radial.square().sum(1) + (
        (1.0 - k.square()) * a.square() - 2.0 * d * a + d.square() * h[side]
    ) / width2[side]
    return q.clamp_min(1e-9).sqrt() / r


def attenuation(ray, side, pose, W, cal, geometry, emitter, coverage):
    """Reserve a full interpolation cell around light in incident angular coordinates."""
    rel, factor, _ = coordinates(ray, side, geometry)
    energy = (emitter * geometry[:, 15:18, None, None]).mean(1)
    page = energy / energy.amax((1, 2), keepdim=True).clamp_min(0.10)
    footprint = F.max_pool2d(page[:, None], 3, stride=1, padding=1)[:, 0]
    value = F.grid_sample(footprint[None], (rel / 3.65)[None, None], align_corners=True)[0, :, 0].T
    incident = value.gather(1, side[:, None])[:, 0] * factor[:, 0]
    rho = _radius(ray, side, pose, W, cal)
    return (
        smooth((coverage - 0.33) / 0.44)
        * smooth((1.12 - rho) / 0.37)
        * smooth((0.30 - incident) / 0.27)
    )


def integrate_wet(operator, field, W, K, bg, size, eps, globe, packet, extra=None):
    """Share native splat sorting, opacity and occlusion with diffuse and reflected RGB."""
    lid = operator.support.support
    cal = operator.contact
    pose = operator.pose
    x, cov, opacity, color = field
    idx = lid.ids
    tags = color.new_zeros(len(x), 5)
    tags[globe, operator.support.side.long()] = 1.0
    tags[idx, 2:] = excess(x[idx], cov[idx], opacity[idx], color[idx], pose, W, lid, cal)
    if extra is not None:
        tags = torch.cat([tags, extra], 1)
    rgb, alpha, channels, info = integrate(field, W, K, bg, size, eps, globe, packet, tags)
    coverage = channels[:, :, :2].sum(2)
    y, x = torch.nonzero((coverage > 0.33) & (channels[:, :, 2:5].amax(2) > 0.0), as_tuple=True)
    if len(y):
        side = channels[y, x, :2].argmax(1)
        ray = view_rays(torch.stack([x, y], 1).to(rgb.dtype) + 0.5, K, W)
        phase = attenuation(ray, side, pose, W, cal, packet[0], packet[1], coverage[y, x])
        corrected = rgb.clone()
        corrected[y, x] = rgb[y, x] - phase[:, None] * channels[y, x, 2:5]
        rgb = corrected
    return rgb, alpha, channels[:, :, 5:], info
