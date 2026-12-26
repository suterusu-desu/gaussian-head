"""Opt-in strain onset for sharing mandibular correction with the lower lip."""

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn.functional import normalize

from .oral import SublingualFinish, _ramp, _travel


class TensionFinish(SublingualFinish):
    """Retain ordinary seating while the central lip span remains unconstrained."""

    def modify(self, n, V, x, cov, o, c):
        v = V[n.arch]
        center = v.mean(0)
        R = n.localfit @ (v - center)
        lips = V[self.lip].flatten()
        z = (torch.cat([lips, center]) - self.guide) @ self.basis
        distance = torch.linalg.vector_norm(self.support - z, dim=1).amin()
        support = _ramp((distance - 0.83) / 1.80)
        rim = V[self.contact.lower_rim].mean(0)
        gap = rim[1] - V[self.contact.upper_rim, 1].mean()
        p0 = (rim - center) @ R.T + n.arch_c
        h = p0[1] - 72.0
        share = _ramp((gap - 28.5) / 4.4)
        if self.seat or self.relief:
            d = (
                0.46
                * (1.0 - torch.tanh((h + 0.58) / 1.10))
                * _ramp((gap - 24.0) / 8.5)
                * support
                if self.seat
                else 0.0
            )
            if self.split_pressure:
                d = (1.0 - 0.62 * share) * d
            e = 0.65 * support * _ramp((gap - 20.0) / 9.0) if self.relief else 0.0
            k = self.contact.tongue
            p = (x[k] - center) @ R.T + n.arch_c
            travel = _travel(p[:, None] + self.steps, d, e)
            delta, plus, minus = travel.split([1, 3, 3], dim=1)
            J = self.eye + R.T @ ((plus - minus).transpose(1, 2) / 0.64) @ R
            cov = cov.index_copy(0, k, J @ cov[k] @ J.transpose(1, 2))
            x = x.index_copy(0, k, x[k] + delta[:, 0] @ R)
            if self.seat:
                i = self.mandible
                x = x.index_copy(0, i, x[i] - d * R[1])
        if self.split_pressure:
            tension = (
                _ramp((gap - 23.0) / 7.0)
                * _ramp((1.0 - h) / 2.25)
                * _ramp((-p0[2] - 92.68) / 2.1)
            )
            residual = 0.23 * _ramp((-h - 0.4) / 0.9)
            step = 0.70 * share * tension * (residual + (1.0 - residual) * support)
            axis = 0.36 * R[1] + 0.64 * self.down
            j = self.redline
            x = x.index_copy(0, j, x[j] + step * self.falloff[:, None] * axis)
        c = self._radiance(n, V, x, c, center, R, support, gap)
        return x, cov, o, c


def _smooth(x):
    x = x.clip(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class InnerFold(torch.nn.Module):
    """All bindings are anatomical. Only the lateral inner lining moves."""

    def __init__(self, A, reattach=True, mucosa=True):
        super().__init__()
        self.reattach = reattach
        self.mucosa = mucosa

        def bind(name, value, dtype=torch.float32):
            self.register_buffer(
                name,
                torch.as_tensor(value, device=A.x.device, dtype=dtype),
                persistent=False,
            )

        tags = A.part.detach().cpu().numpy()
        face = A.r.F_np[A.b.detach().cpu().numpy()]
        rest = A.x.detach().cpu().numpy()
        x, y, z = A.r.V_rest_np[face].mean(1).T
        dx = abs(x - 5.0)
        area = (
            _smooth((29.0 - dx) / 7.0)
            * _smooth((-z - 74.0) / 11.0)
            * _smooth((y - 64.0) / 6.0)
            * _smooth((84.0 - y) / 7.0)
        )
        j = np.flatnonzero(np.isin(tags, [4, 5, 8]) & (area > 0.001))
        scope = area[j] * _smooth((21.5 - dx[j]) / 4.25)
        keep = scope > 0.0
        if mucosa:
            # Robust DC patch center on the same tissue. Do not pool across closed lips.
            knn = np.empty((len(j), 18), np.int64)
            distance = np.empty_like(knn, np.float32)
            for tag in (4, 5, 8):
                where = np.flatnonzero(tags[j] == tag)
                if len(where) < 18:
                    raise ValueError(f"Insufficient oral support for tissue {tag}")
                xyz = rest[j[where]]
                d, ix = cKDTree(xyz).query(xyz, 18)
                knn[where] = where[ix]
                distance[where] = d
            base = A.c.detach().cpu().numpy()[j]
            neighborhood = base[knn]
            median = np.median(neighborhood, 1)
            w = np.exp(-0.5 * (distance / 1.25) ** 2) / (
                1.0 + np.sum((neighborhood - median[:, None]) ** 2, 2) / 0.047
            )
            robust = (neighborhood * w[:, :, None]).sum(1) / w.sum(1)[:, None]
            anchor = (0.23 * base[keep] + 0.77 * robust[keep]).clip(0.0, 0.85)
            bind("anchor", anchor)
            bind("hue", (anchor / anchor[:, 0, None].clip(0.12)).clip(0.15, 1.0))
        j = j[keep]
        scope = scope[keep]
        if mucosa:
            bind("j", j, torch.long)
            bind("face", face[j], torch.long)
            bind("scope", scope)
            bind("wall", tags[j] == 8)
            bind("orient", (tags[j] == 4).astype("f") - (tags[j] == 5).astype("f"))
            bind("inside", _smooth((z[j] + 98.0) / 4.3))
        if reattach:
            # Signed strain directed toward the lumen, with a free central bite.
            sign = np.tanh((73.1 - y[j]) / 0.78)
            drift = np.maximum(0.0, sign * (rest[j, 1] - y[j]))
            extent = (
                scope
                * (tags[j] == 8)
                * _smooth((abs(sign) - 0.17) / 0.73)
                * _smooth((dx[j] - 4.5) / 7.5)
            )
            k = extent > 0.0
            bind("k", j[k], torch.long)
            bind("hinge", face[j[k]], torch.long)
            bind("extent", extent[k])
            bind("direction", sign[k])
            bind("limit", 0.66 + 0.40 * drift[k])
            bind("axis", [0.0, 1.0, 0.0])

    def forward(self, V, x, cov, o, c, support, gap):
        available = _ramp((gap - 9.0) / 10.0) * _ramp(support / 0.48)
        if self.mucosa:
            tri = V[self.face]
            N = normalize(
                torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1),
                dim=1,
                eps=0.001,
            )
            r = torch.linalg.vector_norm(x[self.j] - tri.mean(1), dim=1)
            turned = _ramp((N[:, 1] * self.orient + 0.06) / 0.71)
            internal = torch.maximum(
                self.wall, torch.maximum(self.inside, turned * 0.93)
            )
            rgb = c[self.j]
            R, G, B = rgb.unbind(1)
            gb = torch.maximum(G, B)
            cold = _ramp((gb - R + 0.01) / 0.076) * _ramp((gb - 0.03) / 0.16)
            highlight = _ramp((G - self.anchor[:, 1] - 0.074) / 0.23) * _ramp(
                (G - 0.28) / 0.27
            )
            pale = _ramp((0.19 + G - R) / 0.16) * _ramp((G - 0.27) / 0.31)
            dark = (
                _ramp((self.anchor[:, 0] - R - 0.09) / 0.29)
                * _ramp((0.31 - R) / 0.22)
                * _ramp((r - 1.20) / 1.34)
            )
            rebound = torch.maximum(highlight, torch.maximum(0.88 * pale, 0.28 * dark))
            shade = 1.0 - 0.18 * torch.maximum(turned, self.wall) * _ramp(
                (G - 0.38) / 0.24
            )
            target = self.anchor * shade[:, None] + 0.128 * torch.tanh(
                (rgb - self.anchor) / 0.22
            )
            weight = (self.orient >= 0.0) * self.scope * available * internal * rebound
            tone = rgb + (target - rgb) * weight[:, None]
            value = (
                0.60 * tone[:, 0] + 0.26 * tone[:, 1] + 0.14 * tone[:, 2]
            ).clamp_min(0.0)
            tint = self.hue * value[:, None]
            mix = cold * _ramp((gap - 4.0) / 10.0) * self.scope
            c = c.index_copy(0, self.j, tone + (tint - tone) * mix[:, None])
        if self.reattach:
            k = self.k
            free = x[k, 1] - V[self.hinge, 1].mean(1)
            v = self.direction * free - self.limit
            radius = torch.sqrt(v.square() + 0.064)
            active = self.extent * available * 0.90
            step = self.direction * active * 0.5 * (v + radius)
            # Carry most of the local derivative through the covariance. A safety
            # floor preserves thickness where the observed surface is undersampled.
            strain = 0.36 * active * self.direction.square() * (1.0 + v / radius)
            diag = 1.0 - strain[:, None] * self.axis
            x = x.index_copy(0, k, x[k] - step[:, None] * self.axis)
            cov = cov.index_copy(0, k, cov[k] * diag[:, :, None] * diag[:, None, :])
        return x, cov, o, c


class MucosaFinish(TensionFinish):
    """Disable both reattach and mucosa to reproduce TensionFinish."""

    def __init__(self, A, *assets, reattach=True, mucosa=True, **options):
        super().__init__(A, *assets, **options)
        self.inner = InnerFold(A, reattach, mucosa)

    def repair(self, n, V, x, cov, o, c):
        pose = torch.cat([V[self.lip].flatten(), V[n.arch].mean(0)])
        z = (pose - self.guide) @ self.basis
        dist = torch.linalg.vector_norm(self.support - z, dim=1).amin()
        support = _ramp((dist - 0.83) / 1.80)
        gap = V[self.contact.lower_rim, 1].mean() - V[self.contact.upper_rim, 1].mean()
        return self.inner(V, x, cov, o, c, support, gap)

    def forward(self, n, V, x, cov, o, c):
        return self.repair(n, V, *super().forward(n, V, x, cov, o, c))
