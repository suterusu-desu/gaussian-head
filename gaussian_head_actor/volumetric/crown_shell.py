"""Optional GNM v4 crown splats for a refined head with lower-face contact.

Use after net.field and before rasterization. The added primitives extend
the field, so callers supplying extra raster channels must pad those too.
Material parameters are actor-specific and are never downloaded implicitly.
"""

from copy import copy

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from torch import nn
from torch.nn.functional import normalize

from gaussian_head_actor.volumetric.oral import Cavity


def shell(r, key):
    f = r.F_np
    v = r.V_rest_np
    t = f[(r.G[key + "_teeth_and_gums"] & r.G["teeth"])[f].all(1)]
    edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    _, cc = connected_components(
        csr_matrix((np.ones(len(edges)), edges.T), shape=(len(v), len(v))), directed=False
    )
    _, p = np.unique(cc[t[:, 0]], return_inverse=True)
    if not len(p) or p.max() != 15:
        raise ValueError("Expected sixteen disconnected crowns per GNM dental arch")
    faces = v[t].astype("f")
    N = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    vec = np.zeros_like(v)
    for b in t.T:
        np.add.at(vec, b, N)
    vec = vec / np.maximum(1e-6, np.linalg.norm(vec, axis=1, keepdims=True))
    center = faces.mean(1)
    if (vec[t].mean(1)[center[:, 2] < -88, 2]).mean() > 0:
        vec = -vec
    # Four triangular elements per face. Preserve projected area under rotation.
    A, B, C = faces.transpose(1, 0, 2)
    D, E, F = (A + B) / 2, (B + C) / 2, (C + A) / 2
    tri = np.stack([np.stack(q, 1) for q in [(A, D, F), (B, E, D), (C, F, E), (E, F, D)]], axis=1).reshape(
        -1, 3, 3
    )
    means = tri.mean(1)
    S = tri - means[:, None]
    cov = (S.transpose(0, 2, 1) @ S) * 0.24 + np.eye(3) * 0.011
    normal = (np.array([[4, 1, 1], [1, 4, 1], [1, 1, 4], [2, 2, 2]])[None] @ vec[t] / 6).reshape(-1, 3)
    order = []
    for i in range(16):
        subset = means[np.repeat(p, 4) == i]
        order.append(subset.mean(0))
    centers = np.array(order)
    groups = np.repeat(p, 4)
    relative = means - centers[groups]
    return means, cov, normal, relative, groups + (0 if key == "upper" else 16)


def gingiva(r, key):
    f = r.F_np
    t = f[r.G[key + "_teeth_and_gums"][f].all(1) & ~r.G["teeth"][f].all(1)]
    v = r.V_rest_np[t].astype("f")
    a, b, c = v.transpose(1, 0, 2)
    d, e, f = (a + b) * 0.5, (a + c) * 0.5, (b + c) * 0.5
    tri = np.stack([np.stack(points, 1) for points in [(a, d, e), (b, d, f), (c, e, f), (d, e, f)]], 1).reshape(
        -1, 3, 3
    )
    p = tri.mean(1)
    x = tri - p[:, None]
    cov = x.transpose(0, 2, 1) @ x * 0.25 + 0.014 * np.eye(3)
    return p, cov


class CrownShell(nn.Module):
    """Sample the two dental arches once, then transport the lower arch rigidly."""

    def __init__(self, net):
        super().__init__()
        skin = getattr(net, "skin_map", None)
        contact = getattr(skin, "contact", None)
        if contact is None or contact.contact is None:
            raise ValueError("Crown shell requires a shared v2 head with GNM surface contact")
        self.cavity = Cavity(net.A)
        A = net.A
        self.ids = torch.where((A.part == 9) | (A.part == 10))[0]
        self.tongue = torch.where(A.part == 11)[0]
        self.tone = A.c[self.tongue]
        self.lo = torch.where(A.part == 10)[0]
        # The soft contact adjustment to buried roots must not rotate the mandible.
        self.lo = self.lo[~torch.isin(self.lo, contact.roots)]
        self.anchor = A.x[self.lo].clone()
        self.pivot = A.x.new_tensor([5.0, 73.0, -89.0])
        self.local = self.anchor - self.pivot
        self.inverse = torch.linalg.pinv(self.anchor - self.anchor.mean(0))
        self.enamel = A.x.new_tensor(A.r.G["teeth"][A.r.F_np[A.b[self.ids].cpu().numpy()]].mean(1)) > 0.25
        points = [shell(A.r, part) for part in ("upper", "lower")]
        self.X, self.cov, self.N, self.rel, groups = [A.x.new_tensor(np.concatenate(x)) for x in zip(*points)]
        self.N = normalize(self.N, dim=1)
        self.group = groups.long()
        gums = [gingiva(A.r, k) for k in ("upper", "lower")]
        self.gums, self.G = [A.x.new_tensor(np.concatenate(t)) for t in zip(*gums)]
        self.ng = len(gums[0][0])
        self.n = len(points[0][0])
        from scipy.spatial import cKDTree

        cloud = self.X.cpu().numpy()
        dist = np.zeros(len(cloud))
        group = groups.cpu().numpy()
        for tooth in range(32):
            idx = group == tooth
            other = (group // 16 == tooth // 16) & ~idx
            dist[idx] = cKDTree(cloud[other]).query(cloud[idx])[0]
        self.contact = torch.exp(-A.x.new_tensor(dist / 0.86).square())
        self.seam = (1 - self.N[:, 2].abs()).square()
        self.lower = (groups >= 16)[:, None].float()
        self.I = torch.eye(3, device=self.X.device)
        self.direction = A.x.new_tensor([[1.2, 2.0, 1.2], [1.1, 4.0, 1.4], [1.0, 3.2, 1.0]])
        self.delta = nn.Parameter(A.x.new_zeros(9))
        self.film = nn.Parameter(A.x.new_zeros((32, 3)))
        self.sigma = nn.Parameter(A.x.new_zeros((32, 3)))
        self.dye = nn.Parameter(A.x.new_zeros((2, 6)))
        self.albedo = A.x.new_tensor([[0.921, 0.874, 0.788], [0.86, 0.802, 0.70]])
        self.weights = A.x.new_tensor([0.18, 0.14, 0.14, 0.11, 0.10, 0.13])
        self.light = normalize(A.x.new_tensor([-0.18, -0.34, -1.0]), dim=0)
        self.roots = copy(contact)
        y = self.gums[:, 1]
        idx = torch.where(
            (torch.arange(len(y), device=y.device) >= self.ng) & (y > 72) & (self.gums[:, 2] < -60)
        )[0]
        self.roots.roots = idx + len(A.x) + len(self.X)
        self.roots.weight = ((y[idx] - 72) / 7).clamp(0, 1)

    def forward(self, field, vertices, W):
        f = self.cavity(vertices, *field)
        return self.roots.apply(vertices, self._composite(f, W))

    def _composite(self, f, W):
        x, S, o, c = f
        P = x[self.lo]
        M = (self.inverse @ (P - P.mean(0))).T
        a = normalize(M[:, 0], dim=0)
        b = normalize(torch.linalg.cross(a, M[:, 1]), dim=0)
        R = torch.stack((a, torch.linalg.cross(b, a), b), 1)
        movement = P.mean(0) - R @ self.local.mean(0) - self.pivot
        diff = movement[1]
        dp = self.delta.view(3, 3).tanh() * self.direction
        h = ((diff - 4) / 16).clamp(0, 1)
        h = h * h * (3 - 2 * h)
        top = dp[0]
        lo = torch.lerp(dp[1], dp[2], h)
        y = torch.maximum(lo[1], top[1] - diff + 0.18)
        lo = torch.stack([lo[0], y, lo[2]])

        n = self.n
        raw = self.X + 0.34 * self.sigma.tanh()[self.group]
        raw = raw + self.I[1] * ((1 - self.lower) * 0.56 - self.lower * 0.21)
        X = torch.cat([raw[:n] + top, (raw[n:] - self.pivot) @ R.T + self.pivot + movement + lo])
        S2 = torch.cat([self.cov[:n], R @ self.cov[n:] @ R.T])
        N = torch.cat([self.N[:n], self.N[n:] @ R.T])
        d = self.dye.tanh()[self.group // 16] * self.weights
        shine = (N @ self.light).clamp(0, 1)
        z = (self.X[:, 2] + 92.0).clamp_min(0) / 15.0
        v = self.rel[:, 1] * (1 - 2 * self.lower[:, 0])
        u = self.rel[:, 0].abs()
        loss = (0.23 + d[:, 0]) * (1 - shine) + (0.31 + d[:, 1]) * z + (0.035 + d[:, 2] * 0.23) * torch.relu(-v)
        loss = loss + (0.023 + d[:, 3] * 0.16) * torch.relu(u - 1)
        loss = loss + (0.055 + d[:, 4]) * h + d[:, 5]
        rgb = self.albedo[self.group // 16] * torch.exp(-loss[:, None]) + 0.11 * self.film.tanh()[self.group]
        # Light absorption between crowns, a narrow wet lobe, and lip shadow.
        inward = torch.relu((self.X[:, 2] + 87.0) / 15.0).clamp(max=1.0)
        rim = 0.28 * self.contact + 0.13 * self.seam + 0.30 * inward
        rgb = rgb * (1 - rim[:, None])
        vdir = normalize(-(W[:3, :3].T @ W[:3, 3]), dim=0)
        half = normalize(0.55 * self.light + 0.45 * vdir, dim=0)
        highlight = (N @ half).clamp(0, 1) ** 56
        glint = 0.14 * highlight * (1 - rim) / (1 + z)
        rgb = rgb + glint[:, None]
        depth = (-v - 1.25).clamp(0, 3)[:, None]
        rgb = rgb * (1 - depth * rgb.new_tensor([0.018, 0.035, 0.048]))
        gn = self.ng
        gpos = torch.cat(
            [
                self.gums[:gn] + top + self.I[1] * 0.56,
                (self.gums[gn:] - self.pivot) @ R.T + self.pivot + movement + lo - self.I[1] * 0.21,
            ]
        )
        gcov = torch.cat([self.G[:gn], R @ self.G[gn:] @ R.T])
        gc = rgb.new_tensor([[0.57, 0.284, 0.25]]) * torch.exp(-0.043 * torch.relu(gpos[:, 2:] + 91.0))
        gc = gc * (1.0 - 0.4 * h)
        X = torch.cat([X, gpos])
        S2 = torch.cat([S2, gcov])
        rgb = torch.cat([rgb, gc])
        o = o.index_copy(0, self.ids, o[self.ids] * (~self.enamel) * 0.50)
        # Reduce bright leakage from tongue and prevent incisor intersections.
        i = self.tongue
        v = c[i]
        g = ((v[:, 1:2] - 0.04) / 0.22).clamp(0, 1)
        shade = 0.18 + 0.65 * h
        tgt = (
            self.tone.clamp(0, 0.32) * 0.36 + v.new_tensor([0.21, 0.034, 0.046]) + 0.049 * v.clamp(0, 1)
        ) * shade
        v = v.clamp_min(0.002)
        c = c.index_copy(0, i, torch.lerp(v, tgt, 0.17 + 0.83 * g))
        t = x[i]
        bound = -82.0 + 0.020 * (t[:, 0] - 5).square()
        t = t + torch.relu(bound - t[:, 2])[:, None] * self.I[2]
        x = x.index_copy(0, i, t)
        return tuple(torch.cat(q, 0) for q in [(x, X), (S, S2), (o, X.new_full((len(X),), 0.95)), (c, rgb)])
