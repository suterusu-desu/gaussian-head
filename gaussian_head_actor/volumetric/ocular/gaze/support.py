# SPDX-License-Identifier: MIT
"""Conditional Gaussian support outside the iris and the measured lid opening."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from ...eyelids import Rim, gate
from .emitter import smooth
from .geometry import dot, mul


def frame(vertices, triangles):
    t = vertices[triangles]
    a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    normal = F.normalize(torch.cross(a, b, dim=1), dim=1)
    return torch.stack((a, b, normal), dim=2)


def visible_iris(x, C, o, W, v, eyes):
    # Fit a projected ellipse to the refracted iris material, never to the image.
    camera = -W[:3, :3].T @ W[:3, 3]
    center = v[:, 18:20].mean(1)
    axis = F.normalize(center - camera, dim=1)
    dx = F.normalize(torch.stack([-axis[:, 2], axis[:, 0] * 0.0, axis[:, 0]], 1), dim=1)
    dy = torch.cross(dx, axis, dim=1)
    P = torch.stack([dx, dy], dim=1)
    values = []
    for eye, (idx, fraction) in enumerate(eyes):
        p = x[idx]
        cov = C[idx]
        L = P[eye]
        Q = L @ cov @ L.T
        det = Q[:, 0, 0] * Q[:, 1, 1] - Q[:, 0, 1].square()
        a = det.clamp_min(0.0).sqrt() * fraction * o[idx]
        w = a / a.sum().clamp_min(1.0e-8)
        m = w @ p
        r = (p - m) @ L.T
        B = (w[:, None, None] * Q).sum(0) + (r * w[:, None]).T @ r
        b00, b01, b11 = B[0, 0], B[0, 1], B[1, 1]
        inv = torch.stack([b11, -b01, -b01, b00]).reshape(2, 2) / (b00 * b11 - b01.square()).clamp_min(0.01)
        values.append((m, L.T @ inv @ L))
    return torch.stack([p[0] for p in values]), torch.stack([p[1] for p in values])


def truncated(p, C, alpha, rho, gradient, rate, radius=2.0):
    # Linearize rho(p) about the support center. The region outside the ellipse
    # is rho >= radius. A soft boundary models subpixel uncertainty. Retain a
    # fraction 1-rate of the interior mass. The conditional moments below are
    # exact in this half-space model before the safety bound on the translation.
    covector = mul(C, gradient)
    var = (covector * gradient).sum(-1).clamp_min(0.0001)
    inv = (var + 0.1**2).rsqrt()
    z = ((radius - rho) * inv).clamp(-6.0, 6.0)
    outside = 0.5 * torch.erfc(0.7071067811865476 * z)
    prob = (1.0 - rate + rate * outside).clamp_min(1.0e-6)
    hazard = 0.3989422804014327 * (-0.5 * z.square()).exp() * rate / prob
    direction = covector * inv[:, None]
    shift = direction * hazard[:, None]
    # Keep the moment near its own GNM support even for nearly empty tails.
    shift = shift * torch.rsqrt(1.0 + shift.square().sum(1, keepdim=True) / 0.80**2)
    norm = var * inv.square()
    factor = (hazard * (hazard - z)).clamp(0.0, 0.95)
    result = C - direction[:, :, None] * direction[:, None, :] * factor[:, None, None]
    # Conserve the surviving optical mass under contraction and bound depth.
    ratio = (prob * torch.rsqrt(1.0 - norm * factor)).clamp_max(1.0)
    opacity = -torch.expm1(torch.log1p(-alpha.clamp(0.0, 0.999995)) * ratio)
    return p + shift, result, opacity


class Support:
    def __init__(self, net):
        A = net.A
        rim = net.opening
        self.idx, self.vtx, self.side = rim.idx, rim.ids, rim.side
        self.sign, self.row, self.near, self.I = rim.sign, rim.row, rim.near, rim.I
        self.c0 = A.c[self.idx].mean(1)
        self.triangles = A.r.F[A.b[self.idx]]
        base = frame(A.r.V_rest, self.triangles)
        self.mobile = torch.linalg.det(base).abs() > 1.0e-4
        base = torch.where(self.mobile[:, None, None], base, self.I)
        self.local = torch.linalg.solve(base, A.R[self.idx] * A.s[self.idx, None, :])
        lens = net.lens
        fraction = lens.fraction.flatten()
        ids = A.globe[lens.center]
        self.eyes = []
        for side in (0, 1):
            select = (lens.eye[lens.center] == side) & (fraction > 0.5)
            if not bool(select.any()):
                raise ValueError("Missing refracted iris material")
            self.eyes.append((ids[select], fraction[select]))

    def proxy(self, field, V, W, v, axes, level):
        """A light-colored layer on the rim can cover the rotating iris in novel views."""
        x, C, o, c = field
        i, eye = self.idx, self.side
        p, cov = x[i], C[i]
        center, Q = visible_iris(x, C, o, W, v, self.eyes)
        u = p - center[eye]
        q = mul(Q[eye], u)
        rho = dot(q, u).clamp_min(0.0001).sqrt()
        gradient = q / rho[:, None]
        curves, slope = Rim.local_fit(p, v[:, :18].reshape(2, 2, 9, 3)[eye])
        b = slope[self.row]
        n = torch.stack([-b, torch.ones_like(b), torch.zeros_like(b)], 1)
        n = n * (self.sign * (1.0 + b.square()).rsqrt())[:, None]
        edge = (p[:, 1] - curves[self.row, 0]) * n[:, 1]
        extent = dot(n, mul(cov, n)).clamp_min(1.0e-5).sqrt()
        gap = curves[1::2, 0] - curves[0::2, 0]
        phi = gate((-axes[eye, 1] + 0.025) / 0.17)
        y = c[i].mean(1)
        residual = gate((y - 0.27) / 0.31) * gate((y - self.c0 - 0.02) / 0.20)
        prox = gate((edge + 1.55 * extent + 0.25) / 1.5)
        weight = level[eye] * prox * residual * gate((gap - 2.0) / 3.5) * phi * self.near
        center, moment, opacity = truncated(p, cov, o[i], rho, gradient, weight)

        # Already skinned. Use the deformed triangle only as a detached upper
        # bound on normal spread, never a second transformation of the carrier.
        basis = frame(V, self.triangles)
        basis = torch.where(self.mobile[:, None, None], basis, self.I)
        projected = (basis @ self.local).detach()
        prior = mul(projected.transpose(1, 2), n).norm(dim=1).clamp(0.30, 0.76)
        height = dot(mul(moment, n), n).clamp_min(1.0e-5).sqrt()
        tail = (height - prior).clamp_min(0.0)
        fraction = weight * smooth(tail / 0.68) * (tail / height)
        J = self.I - fraction[:, None, None] * n[:, :, None] * n[:, None, :]
        moment = J @ moment @ J.transpose(1, 2)
        active = weight > 0.0
        return (
            torch.where(active[:, None], center, p),
            torch.where(active[:, None, None], moment, cov),
            torch.where(active, opacity, o[i]),
        )

    def move(self, p, cov, atlas, gain, level):
        tilt = (gain[0] * atlas[0] + gain[1] * atlas[1]) * level[self.side, None]
        J = self.I + tilt[:, 3:].view(-1, 3, 3)
        active = tilt.abs().amax(1) > 1.0e-6
        return (
            torch.where(active[:, None], p + tilt[:, :3], p),
            torch.where(active[:, None, None], J @ cov @ J.transpose(1, 2), cov),
        )

    def expose(self, p, cov, alpha, center, planes, rim, level):
        """Compute an inward signed distance and outward normal at each Gaussian."""
        eye = self.side
        B = planes[eye]
        chart = (rim - center[:, None]) @ planes.transpose(1, 2)
        q = mul(B, p - center[eye])
        curves, slope = Rim.local_fit(q, chart.reshape(2, 2, 9, 3)[eye])
        h = curves[:, 0].reshape(-1, 2)
        a = slope.reshape(-1, 2)
        dy = q[:, 1:2] - h
        scale = (1.0 + a.square()).rsqrt()
        n = scale[:, :, None] * (a[:, :, None] * B[:, None, 0] - B[:, None, 1])
        bounds = chart[:, :, 0]
        xl = bounds.amin(1)[eye]
        xr = bounds.amax(1)[eye]
        d = torch.stack([dy[:, 0] * scale[:, 0], -dy[:, 1] * scale[:, 1], q[:, 0] - xl, xr - q[:, 0]], 1)
        grad = torch.stack([n[:, 0], -n[:, 1], -B[:, 0], B[:, 0]], 1)
        dist = -0.20 * torch.logsumexp(-d / 0.20, 1)
        direction = ((-d / 0.20).softmax(1)[:, :, None] * grad).sum(1)
        rate = self.near * level[eye]
        xyz, moment, opacity = truncated(p, cov, alpha, -dist, direction, rate, radius=0.0)
        active = rate > 0.0
        return (
            torch.where(active[:, None], xyz, p),
            torch.where(active[:, None, None], moment, cov),
            torch.where(active, opacity, alpha),
        )
