# SPDX-License-Identifier: MIT
"""Measured angular diffuse response, separate from the specular packet."""

from __future__ import annotations

import torch

from ...eyelids import Rim
from .emitter import smooth
from .geometry import dot, mul


def profiles(x, n, slope=1.0):
    centers = torch.linspace(-1.0, 1.0, n, device=x.device, dtype=x.dtype)
    sigma = 2.0 * slope / (n - 1)
    return (-0.5 * ((x[:, None] - centers) / sigma).square()).softmax(1)


def modes(u, v):
    return (u[:, :, None] * v[:, None, :]).flatten(1)


def condition(color, radius, coords, rim_coordinates, side, coverage, data, evidence=None, pigment=None):
    # Extend the measured pigment rolloff under the corners of the aperture.
    # Apply a one-sided bound to bright leakage. Genuine dark detail stays live.
    lo, hi = rim_coordinates.amin(1)[side], rim_coordinates.amax(1)[side]
    rel = (2.0 * coords - hi - lo) / (hi - lo).clamp_min(1.0)
    edge = smooth((rel.abs() - 0.35) / 0.45)
    area = ((data.mid + data.width_r * (3.0 * edge) - radius) / data.width_r).sigmoid()
    excess = ((color @ data.luma - data.bound) / data.sigma).clamp_min(0.0)
    support = coverage[side]
    if evidence is not None:
        # Independent optical evidence reinforces the measured iris interior.
        # The moving lid still occludes these rays in the native compositor.
        core = evidence[side] * smooth((data.mid - radius) / data.width_r)
        physical = support if pigment is None else torch.maximum(support, pigment[side])
        support = support + core * (1.0 - support) * physical
    level = area * support * smooth(excess)
    aim = data.mean + (color - data.mean) * torch.rsqrt(1.0 + excess.square())[:, None]
    target = torch.lerp(color, aim, level[:, None])
    return torch.where(level[:, None] > 0.0, target, color)


def basis(m, x, c, pt, center, P, W, cov, f):
    """Jacobian of the unsaturated diffuse residual wrt the 93 shared coefficients."""
    camera = -W[:3, :3].T @ W[:3, 3]

    # The projection maps an ocular surface carrier onto the lid tangent plane.
    def plane(points, origin, P, cam):
        d = points - cam
        den = dot(d, P[:, 2]).clamp_min(1.0)
        t = dot(origin - cam, P[:, 2]) / den
        return mul(P, cam - origin + t[:, None] * d)

    eye = m.contour_side
    contour = plane(pt.reshape(-1, 3), center[eye], P[eye], camera).reshape(2, 2, 9, 3)
    gl = m.globe
    eye = m.all_side
    q = plane(x, center[eye], P[eye], camera)
    t = contour[:, :, :, 0].reshape(2, -1)
    low = t.amin(1)[eye]
    high = t.amax(1)[eye]
    lr = m.polarity
    xi = lr * (2.0 * q[:, 0] - low - high) / (high - low).clamp_min(1.0)
    curves, slopes = Rim.local_fit(q, contour[eye])
    h = curves[:, 0].reshape(-1, 2)
    scale = (1.0 + slopes.reshape(-1, 2).square()).rsqrt()
    a, b = h.unbind(-1)
    up = (q[:, 1] - a) * scale[:, 0]
    dn = (b - q[:, 1]) * scale[:, 1]
    vertical = 2.0 * (up - dn) / (up + dn).abs().clamp_min(2.0)
    # Surface-attached iris modes in the true finite-camera chart.

    uv = f[:, 2:4]
    r = f[:, 5]
    u, w = uv.unbind(-1)
    iris = ((m.mid - r) / m.width_r).sigmoid()
    ones = torch.ones_like(xi)
    m0 = len(gl)
    I = slice(None, m0)
    S = slice(m0, None)
    body = modes(
        profiles(r / 0.70 - 1.0, 7, 0.78), torch.stack([ones[I], u.clamp(-1.0, 1.0), w.clamp(-1.0, 1.0)], 1)
    )
    body = body * iris[:, None]
    # Medial, temporal, upper and lower shadow are independent of iris rotation.
    upper = torch.exp(-0.5 * (up / 1.60).square())
    lower = torch.exp(-0.5 * (dn / 1.20).square())
    white = modes(profiles(xi[I], 9, 0.82), torch.stack([ones[I], upper[I], lower[I], vertical[I].tanh()], 1))
    white = white * (1.0 - iris[:, None])
    eye_light = torch.cat([body, white], 1) * cov[eye[I], None]
    # Keep out of face skin away from the measured moving boundary.
    surface = xi[S]
    bound = up[S].minimum(dn[S])
    extent = torch.exp(-0.5 * (bound / 1.55).square())
    opacity = smooth((1.20 - surface.abs()) / 0.28) * m.near
    color = c.mean(1)
    tissue = modes(profiles(surface, 9, 0.82), torch.stack([ones[S], upper[S], lower[S], color - 0.40], 1))
    tissue = tissue * (cov[eye[S]] * extent * opacity)[:, None]
    return eye_light, tissue
