"""Contact between oral lining and the moving exterior of each cheek.

Follow the *observed skin splats* which the inner wall crosses. Local least
squares patches share a tangent between poses. Fit once in canonical space.
No color, camera, expression labels, visibility table or depth image needed.
"""

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn
from torch.nn.functional import normalize


def ramp(t):
    x = t.clamp(0.0, 1.0)
    return x.square() * (3.0 - 2.0 * x)


def patch(skin, x, spacing=1.62):
    cell = np.floor(x[skin] / spacing)
    _, j = np.unique(cell, axis=0, return_index=True)
    p = x[skin[j]]
    # Restrict chart size independently of local densification.
    d, i = cKDTree(x[skin]).query(p, 42)
    near = skin[i]
    w = np.exp(-0.5 * (d / 1.13) ** 2)
    w /= w.sum(1, keepdims=True)
    pos = (w[:, :, None] * x[near]).sum(1)
    r = x[near] - pos[:, None]
    S = np.einsum("ni,nij,nik->njk", w, r, r)
    ev, T = np.linalg.eigh(S)
    normal = T[:, :, 0]
    normal *= np.where(normal[:, 2:] > 0.0, -1.0, 1.0)
    good = (ev[:, 1] > 0.058) & (ev[:, 0] < 0.48 * ev[:, 1]) & (d[:, 20] < 3.8)
    good &= (normal[:, 2] < -0.26) & (normal[:, 0] * np.sign(pos[:, 0] - 5.0) > -0.3)
    a = T[:, :, 2]
    b = np.cross(normal, a)
    fit = np.stack((a, b), 1) @ np.linalg.pinv(S, hermitian=True, rcond=2.0e-5)
    coeff = np.concatenate(
        (w[:, None, :], (fit @ r.transpose(0, 2, 1)) * w[:, None, :]), 1
    )
    return pos[good], near[good], coeff[good]


class CheekContact(nn.Module):
    def __init__(self, A, debug=False, wide=False):
        super().__init__()
        self.debug = debug
        self.wide = wide
        x = A.x.detach().cpu().numpy()
        part = A.part.detach().cpu().numpy()
        rest = A.r.V_rest_np[A.r.F_np[A.b.detach().cpu().numpy()]].mean(1)
        X, Y, Z = x.T
        dx = np.abs(X - 5.0)
        aspect = 14.2 if wide else 21.5
        cand = np.flatnonzero(
            (part == 8)
            & (np.abs(rest[:, 0] - 5.0) >= aspect)
            & (dx > (14.0 if wide else 17.0))
            & (dx < 39.0)
            & (Y > 55.0)
            & (Y < 87.0)
            & (Z < -57.0)
        )
        exterior = np.flatnonzero(
            (part == 0)
            & (dx > 13.0)
            & (dx < 44.0)
            & (Y > 43.0)
            & (Y < 99.0)
            & (Z < -50.0)
        )
        if len(exterior) < 128 or not len(cand):
            raise ValueError(
                "Cheek contact requires exterior skin and lateral mouth supports"
            )
        loc, ids, coeff = patch(exterior, x)
        if len(loc) < 128:
            raise ValueError("Missing buccal surface")
        dist, assoc = cKDTree(loc).query(x[cand], 50)
        use = dist[:, 0] < 6.45
        cand = cand[use]
        dist = dist[use]
        assoc = assoc[use]
        pp, inv = np.unique(assoc, return_inverse=True)

        def buffer(k, v, t=torch.float32):
            self.register_buffer(
                k, torch.as_tensor(v, device=A.x.device, dtype=t), persistent=False
            )

        buffer("sample", ids[pp], torch.long)
        buffer("coeff", coeff[pp])
        buffer("near", inv.reshape(assoc.shape), torch.long)
        buffer("id", cand, torch.long)
        buffer("eye", np.eye(3))
        regular = np.clip((dx[cand] - 17.0) / 3.0, 0.0, 1.0) * (
            np.abs(rest[cand, 0] - 5.0) >= 21.5
        )
        spill = np.clip((dx[cand] - 14.5) / 2.7, 0.0, 1.0) if wide else regular
        buffer(
            "reach",
            np.clip((6.45 - dist[:, 0]) / 1.7, 0.0, 1.0) * np.maximum(spill, regular),
        )
        buffer("inside", 1.0 - regular)
        with torch.no_grad():
            depth, _axis = self.signed(A.x)
            buffer("rest", depth.detach())

    def signed(self, x):
        p = x[self.sample]
        origin = self.coeff[:, :1] @ p
        # Differentiate relative to the patch center to avoid loss of
        # precision under translation.
        d = self.coeff[:, 1:] @ (p - origin)
        direction = normalize(
            torch.linalg.cross(d[:, 0], d[:, 1], dim=1), dim=1, eps=0.05
        )
        n = direction[self.near]
        rel = x[self.id, None] - origin[:, 0][self.near]
        w = torch.softmax(-0.173 * rel.square().sum(2), dim=1)
        axis = normalize((w[:, :, None] * n).sum(1), dim=1, eps=0.12)
        offset = ((n * rel).sum(2) * w).sum(1)
        return offset, axis

    def forward(self, x, cov, o, c):
        j = self.id
        offset, n = self.signed(x)
        S = cov[j]
        sigma = (n[:, None] @ S @ n[:, :, None]).flatten().clamp_min(0.0025).sqrt()
        # Correct only a fresh intrusion into the dry skin. Smoothly
        # compress depth variance in the boundary layer. The two tangent
        # directions remain unaltered.
        outer = offset - self.rest
        active = self.reach * ramp((outer - 0.40) / 1.22) * ramp((offset + 2.0) / 1.32)
        if self.wide:
            # Inside the commissure an exposed surface is legitimate. Require
            # free motion into the outer cheek before limiting the inner band.
            gate = ramp(((x[j, 0] - 5.0).abs() - 24.8) / 4.6)
            active = active * (1.0 - self.inside * (1.0 - gate))
        violation = offset + 1.21 + 0.91 * sigma.clamp_max(1.85)
        radius = (violation.square() + 0.045).sqrt()
        slide = 0.5 * (violation + radius) * active
        excess = (slide - 3.10).clamp_min(0.0)
        shift = slide - excess + excess / (1.0 + excess / 0.86)
        shrink = 0.36 * active * (1.0 + violation / radius)
        J = self.eye - shrink[:, None, None] * n[:, :, None] * n[:, None, :]
        if self.debug:
            self.profile = (offset, n, sigma, shift, shrink)
        x = x.index_copy(0, j, x[j] - n * shift[:, None])
        cov = cov.index_copy(0, j, J @ S @ J.transpose(1, 2))
        return x, cov, o, c
