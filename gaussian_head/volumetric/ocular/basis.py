"""MIT. Fit an actor's angular ocular field from photographs of held poses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp
from scipy.spatial import cKDTree


def ramp(x):
    z = np.clip(x, 0.0, 1.0)
    return z * z * (3.0 - 2.0 * z)


@dataclass(frozen=True)
class Layout:
    ids: np.ndarray
    side: np.ndarray
    rest: np.ndarray
    role: np.ndarray
    envelope: np.ndarray

    @classmethod
    def actor(cls, net):
        layer = net.planes
        base = net.A
        n = len(base.globe)
        ids = np.r_[base.globe.cpu().numpy(), layer.ids.cpu().numpy()]
        side = np.r_[net.reflection.ids.cpu().numpy(), layer.side.cpu().numpy()].astype(np.int64)
        role = np.r_[np.zeros(n, dtype=int), 1 + layer.top.cpu().numpy().astype(int)]
        lock = np.r_[np.ones(n, dtype="f"), layer.env.cpu().numpy()]
        pos = base.x.detach().cpu().numpy()[ids]
        return cls(ids, side, pos, role, lock)

    def dictionary(self, step=0.67):
        """Sparse interpolation between neighboring control points within each anatomical part."""
        X = self.rest
        role = self.role + 3 * self.side
        if X.shape != (len(self.ids), 3) or not np.isfinite(X).all() or not np.isfinite(self.envelope).all():
            raise ValueError("Invalid carrier geometry")
        center = np.mean([np.median(X[(self.side == s) & (self.role == 0), 1]) for s in (0, 1)])
        envelope = self.envelope * ramp((16.0 - np.abs(X[:, 1] - center)) / 2.0)
        patch = np.zeros((len(X), 4), dtype="i")
        weight = np.zeros_like(patch, dtype="f")
        count = 0
        for field in np.unique(role):
            idx = np.flatnonzero((role == field) & (envelope > 0.001))
            if not len(idx):
                continue
            xyz = X[idx] / [step, step, step * 1.25]
            vox = np.floor(xyz).astype(int)
            unique, rev, c = np.unique(vox, axis=0, return_counts=True, return_inverse=True)
            n = len(unique)
            centers = np.zeros((n, 3))
            np.add.at(centers, rev.reshape(-1), xyz)
            centers /= c[:, None]
            k = min(4, n)
            dist, nearest = cKDTree(centers).query(xyz, k=np.arange(1, k + 1))
            r = np.exp(-0.5 * (dist / 0.55) ** 2)
            w = r / r.sum(1, keepdims=True)
            weight[idx, :k] = w * envelope[idx, None]
            patch[idx, :k] = nearest + count
            count += n
        if not count:
            raise ValueError("No active material support")
        matrix = sp.csr_matrix(
            (weight.ravel(), (np.repeat(np.arange(len(X)), 4), patch.ravel())), shape=(len(X), count)
        )
        matrix.eliminate_zeros()
        return matrix


@dataclass(frozen=True)
class Sweep:
    """A contiguous set of views of one held pose, with an explicit admission mask."""

    rgb: np.ndarray
    points: np.ndarray
    W: np.ndarray
    K: np.ndarray
    e: np.ndarray
    g: np.ndarray
    training: np.ndarray
    held: np.ndarray

    def samples(self, limit=28):
        n = len(self.W)
        t = np.asarray(self.training)
        held = np.asarray(self.held)
        if t.dtype != bool or held.dtype != bool or t.shape != (n,) or held.shape != (n,) or (t & held).any():
            raise ValueError("Require disjoint boolean training and validation masks")
        if (
            self.rgb.ndim != 4
            or self.rgb.dtype != np.uint8
            or self.rgb.shape[0] != n
            or self.rgb.shape[-1] != 3
        ):
            raise ValueError("Expected a native RGB frame stack")
        if self.points.shape != (n, 478, 2) or self.W.shape != (n, 4, 4) or self.K.shape != (n, 3, 3):
            raise ValueError("Mismatched camera and landmark rows")
        if self.e.ndim != 1 or self.g.shape not in ((2,), (2, 2)):
            raise ValueError("Each sweep needs one held expression and one gaze command")
        if any(not np.isfinite(q).all() for q in (self.e, self.g, self.W[t], self.K[t], self.points[t])):
            raise ValueError("Nonfinite admitted sample")
        if np.any(self.K[t, 0, 0] <= 0.0) or np.any(self.K[t, 1, 1] <= 0.0):
            raise ValueError("Expected positive sensor focal lengths")
        ids = np.flatnonzero(t)
        W = self.W[ids]
        origin = -np.einsum("nji,nj->ni", W[:, :3, :3], W[:, :3, 3])
        rays = origin / np.maximum(1e-6, np.linalg.norm(origin, axis=1, keepdims=True))
        if len(ids) < 6 or limit < 6:
            raise ValueError("Insufficient camera coverage")
        chosen = [int(rays[:, 2].argmin())]
        d = np.full(len(ids), np.inf)
        for _ in range(1, min(len(ids), limit)):
            d = np.minimum(d, np.linalg.norm(rays - rays[chosen[-1]], axis=1))
            if d.max() < 1e-4:
                break
            chosen.append(int(d.argmax()))
        if len(chosen) < 6 or np.linalg.norm(np.ptp(rays[chosen], axis=0)) < 0.35:
            raise ValueError("Insufficient angular baseline")
        return ids[chosen]


def visibility(x, cov, o, W, K, eps, pixels):
    """Sparse derivative of RGB with respect to each selected carrier's emitted radiance."""
    R = W[:3, :3]
    pc = x @ R.T + W[:3, 3]
    z = pc[:, 2]
    if not np.isfinite(pc).all() or np.any(z <= 1.0):
        raise ValueError("Camera intersects the modeled eyes")
    uv = (pc[:, :2] / z[:, None]) * K.diagonal()[:2] + K[:2, 2]
    J = np.broadcast_to(np.eye(2, 3, dtype="f"), (len(x), 2, 3)).copy()
    J[:, :, 2] = -pc[:, :2] / z[:, None]
    J = (J @ R) * K.diagonal()[:2][None, :, None] / z[:, None, None]
    spread = J @ cov @ J.swapaxes(1, 2) + np.eye(2, dtype="f") * eps
    det = spread[:, 0, 0] * spread[:, 1, 1] - spread[:, 0, 1] ** 2
    keep = (det > 0.0) & (o > 1.0 / 255.0) & (z < 5000.0)
    order = np.flatnonzero(keep)
    order = order[np.argsort(z[order], kind="stable")]
    radius = np.sqrt(
        np.maximum(0.0, 2.0 * np.log(np.maximum(o * 255.0, 1.0)))[:, None]
        * np.maximum(0.0, spread.diagonal(axis1=1, axis2=2))
    )
    lo = uv - radius
    hi = uv + radius
    inv = np.zeros_like(spread)
    inv[keep] = np.linalg.inv(spread[keep])
    tile = (pixels[:, 1] // 8) * 65536 + pixels[:, 0] // 16
    pix = pixels.astype("f") + 0.5
    ptr = []
    indices = []
    values = []
    for label in np.unique(tile):
        rows = np.flatnonzero(tile == label)
        q = pix[rows]
        active = ((lo <= q.max(0)) & (hi >= q.min(0))).all(1)
        col = order[active[order]]
        if not len(col):
            continue
        p = q[:, None, :] - uv[col]
        d = np.einsum("mni,nij,mnj->mn", p, inv[col], p)
        alpha = np.minimum(0.999, o[col] * np.exp(-0.5 * d))
        alpha[(alpha < 1.0 / 255.0) | (d < 0.0)] = 0.0
        after = np.cumprod(1.0 - alpha, axis=1)
        weight = alpha.copy()
        weight[:, 1:] *= after[:, :-1]
        weight[after < 1e-4] = 0.0
        i, j = np.nonzero(weight)
        ptr.append(rows[i])
        indices.append(col[j])
        values.append(weight[i, j])
    if not values:
        raise ValueError("No sampled eye rays")
    return sp.csr_matrix(
        (np.concatenate(values), (np.concatenate(ptr), np.concatenate(indices))), shape=(len(pix), len(x))
    )


class Regressor:
    def __init__(self, M, B):
        self.M = M
        self.N = M.T.tocsr()
        self.B = np.ascontiguousarray(B, "f")
        self.n = len(B)
        self.k = M.shape[1]

    def forward(self, x):
        y = self.M @ x.reshape(self.k, -1)
        return np.einsum("ijk,ij->ik", y.reshape(self.n, -1, 3), self.B)

    def adjoint(self, y):
        z = y[:, None, :] * self.B[:, :, None]
        return (self.N @ z.reshape(self.n, -1)).reshape(self.k, -1, 3)

    def solve(self, target, h, damping=0.077, iters=18):
        x = np.zeros((self.k, self.B.shape[1], 3), "f")
        res = target.copy()
        diag0 = self.N.multiply(self.N)
        for _ in range(2):
            w = h / np.sqrt(1.0 + np.mean(res**2, 1) / 0.095**2)
            diag = (diag0 @ (w[:, None] * self.B**2))[:, :, None] + damping
            r = self.adjoint(w[:, None] * res) - damping * x
            p = r / diag
            prod = float(np.sum(r * p))
            start = prod
            for _ in range(iters):
                if prod < max(1e-11, start * 1e-6):
                    break
                q = self.adjoint(w[:, None] * self.forward(p)) + damping * p
                alpha = prod / float(np.sum(p * q))
                x += alpha * p
                r -= alpha * q
                d = r / diag
                new = float(np.sum(r * d))
                p = d + p * (new / prod)
                prod = new
            res = target - self.forward(x)
        return x
