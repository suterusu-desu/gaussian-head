# SPDX-License-Identifier: MIT
"""Sign-invariant normal tensors from surface samples, fitted by a fixed mesh.

The field follows the text and equations of "Gaussian Surface Reconstruction
Guided by Projective Normal Fields" (arXiv 2612.24706). Each sample carries the
projector ``n n^T`` instead of ``n``, so a flipped normal is the same datum. The
relaxed field lives in ``{P >= 0, trace P = 1}`` and minimises a strongly convex
energy of a local covariance term, an anchor and three pairwise terms.

What the paper does with it is refine Gaussians. It does not fit a template,
and it gives no values for several constants. The following is therefore our
own design and not a claim of the paper: every default marked "ours", the
optional observed tensors, and all of :class:`Coupling`, which lets a mesh of
fixed topology follow the frozen field.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .surface import unit


def projector(normal):
    n = unit(np.asarray(normal, float))
    return n[:, :, None] * n[:, None, :]


def project_simplex(values):
    """Euclidean projection of each row on the unit simplex."""
    v = np.asarray(values, float)
    u = -np.sort(-v, axis=1)
    c = (np.cumsum(u, axis=1) - 1) / np.arange(1, v.shape[1] + 1)
    k = (u > c).sum(1) - 1
    return np.maximum(v - c[np.arange(len(v)), k][:, None], 0)


def project_tensor(p):
    """Nearest symmetric positive tensor of unit trace, in the Frobenius norm."""
    w, e = np.linalg.eigh(0.5 * (p + p.transpose(0, 2, 1)))
    return np.einsum("nik,nk,njk->nij", e, project_simplex(w), e)


@dataclass(frozen=True)
class Field:
    points: np.ndarray
    tensor: np.ndarray
    axis: np.ndarray
    confidence: np.ndarray  # eigengap, 0 for no preferred axis and 1 for a plane
    spacing: float
    iterations: int
    residual: float


def _neighbours(points, k):
    tree = cKDTree(points)
    dist, idx = tree.query(points, k=min(k + 1, len(points)))
    dist, idx = dist[:, 1:], idx[:, 1:]
    i = np.repeat(np.arange(len(points)), idx.shape[1])
    j = idx.ravel()
    ok = np.isfinite(dist.ravel()) & (j < len(points))
    return i[ok], j[ok], dist.ravel()[ok]


def solve(
    points,
    normals,
    *,
    weight=None,
    k=16,
    tau=0.05,
    gamma=0.05,
    rho=1.0,
    beta_smooth=1.0,
    beta_tangent=0.5,
    beta_normal=0.25,
    observed=None,
    observed_weight=None,
    tolerance=1e-4,
    iterations=200,
):
    """Projected accelerated gradient on the convex field energy.

    ``weight`` in 0..1 is the trust in a sample (opacity and the paper's
    visibility, depth and radius gates multiplied together). The number of
    neighbours, the stopping rule and the iteration limit are the paper's. The
    paper leaves ``tau``, ``gamma``, ``rho`` and the pair weights open; these
    values are ours. ``observed`` tensors enter as a second anchor (ours, in
    place of the paper's rendered image term).
    """
    x = np.asarray(points, float)
    if x.ndim != 2 or x.shape[1] != 3 or len(x) < 4 or not np.isfinite(x).all():
        raise ValueError("Expected at least four finite points")
    q = projector(normals)
    if q.shape != (len(x), 3, 3) or not np.isfinite(q).all():
        raise ValueError("Expected one finite normal per point")
    trust = np.ones(len(x)) if weight is None else np.asarray(weight, float)
    if trust.shape != (len(x),) or np.any(trust < 0) or not np.isfinite(trust).all():
        raise ValueError("Invalid sample trust")
    if (
        not (rho > 0 and tau > 0)
        or min(gamma, beta_smooth, beta_tangent, beta_normal) < 0
    ):
        raise ValueError("The field energy must be strongly convex")
    i, j, dist = _neighbours(x, k)
    if not len(i) or not np.median(dist) > 0:
        raise ValueError("Coincident points")
    s = float(np.median(dist))
    d = (x[j] - x[i]) / s
    count = np.maximum(np.bincount(i, minlength=len(x)), 1)
    outer = d[:, :, None] * d[:, None, :]
    cov = np.zeros((len(x), 3, 3))
    np.add.at(cov, i, outer)
    cov /= count[:, None, None]
    # Local plane: weight the directions in which the neighbourhood is thin.
    lam, vec = np.linalg.eigh(cov)
    e = np.exp(-(lam - lam[:, :1]) / tau)
    plane = np.einsum("nik,nk,njk->nij", vec, e / e.sum(1, keepdims=True), vec)
    eta = np.clip(trust, 0, 1)[:, None, None]
    anchor = eta * q + (1 - eta) * plane
    # Each unordered pair once.
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    _, once = np.unique(lo * len(x) + hi, return_index=True)
    i, j, d, dist = i[once], j[once], d[once], dist[once]
    n = unit(np.asarray(normals, float))
    w = np.exp(-0.5 * (d * d).sum(1)) * (n[i] * n[j]).sum(1) ** 2
    w *= np.sqrt(trust[i] * trust[j])
    r = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    rr = r[:, :, None] * r[:, None, :]
    extra = np.zeros(len(x)) if observed is None else np.asarray(observed_weight, float)
    extra = np.broadcast_to(extra, (len(x),)).astype(float)
    if observed is not None and (np.shape(observed) != q.shape or np.any(extra < 0)):
        raise ValueError("Invalid observed tensors")
    fixed = gamma * cov - rho * anchor
    if observed is not None:
        fixed = fixed - extra[:, None, None] * np.asarray(observed, float)
    degree = np.bincount(i, w, len(x)) + np.bincount(j, w, len(x))
    bound = (
        rho
        + extra.max()
        + 2 * (beta_smooth + beta_tangent + beta_normal) * degree.max()
    )
    step = 1 / bound

    def gradient(p):
        g = fixed + (rho + extra)[:, None, None] * p
        diff = p[i] - p[j]
        both = np.einsum("eab,ebc->eac", p[i] + p[j], rr)
        both = 0.5 * (both + both.transpose(0, 2, 1))
        along = np.einsum("eab,eab->e", diff, rr)[:, None, None] * rr
        a = w[:, None, None] * (beta_smooth * diff + beta_normal * along)
        b = w[:, None, None] * beta_tangent * both
        np.add.at(g, i, a + b)
        np.add.at(g, j, b - a)
        return g

    p = project_tensor(anchor)
    y, t = p, 1.0
    change = np.inf
    for done in range(1, iterations + 1):
        new = project_tensor(y - step * gradient(y))
        # Restart when momentum points uphill, which keeps the descent monotone.
        if ((y - new) * (new - p)).sum() > 0:
            t = 1.0
        tn = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        y = new + (t - 1) / tn * (new - p)
        change = float(np.linalg.norm(new - p) / (step * np.sqrt(9 * len(x))))
        p, t = new, tn
        if change <= tolerance:
            break
    lam, vec = np.linalg.eigh(p)
    return Field(x, p, vec[:, :, 2], lam[:, 2] - lam[:, 1], s, done, change)


def axis_loss(field, normals):
    """Confidence-weighted ``1 - n^T P n`` for one normal per field sample."""
    n = unit(np.asarray(normals, float))
    c = field.confidence
    if n.shape != field.points.shape or not c.sum() > 0:
        raise ValueError("Expected one normal per sample and a confident field")
    return float(
        (c * (1 - np.einsum("ni,nij,nj->n", n, field.tensor, n))).sum() / c.sum()
    )


class Coupling:
    """Let mesh vertices follow a frozen field (our design, see the module text).

    A vertex reads the samples around it. Their tensors, blended, give one axis
    and its confidence. The vertex is asked onto the local plane of the samples
    and its edges are asked to be orthogonal to the axis. Both are linear rows,
    so the solver of :mod:`gaussian_head.mesh.curve_fit` can take them.

    ``toward`` points from each sample to where it was seen from. A mesh side
    turned away from that direction never reads the sample: on a thin ear the
    projector alone cannot tell the two sheets apart.
    """

    def __init__(
        self,
        field,
        ids,
        edges,
        *,
        toward=None,
        reach=1.5,
        k=12,
        weight=1.0,
        axis_weight=0.5,
    ):
        self.field = field
        self.ids = np.asarray(ids, int)
        self.edges = np.asarray(edges, int).reshape(-1, 2)
        self.toward = None if toward is None else unit(np.asarray(toward, float))
        if not reach > 0 or k < 3 or min(weight, axis_weight) < 0:
            raise ValueError("Invalid coupling")
        self.reach, self.k = float(reach), int(k)
        self.weight, self.axis_weight = float(weight), float(axis_weight)
        self.tree = cKDTree(field.points)

    def read(self, vertices, normals):
        """Axis, goal height along it and trust, for each coupled vertex."""
        f = self.field
        x, n = vertices[self.ids], normals[self.ids]
        k = min(self.k, len(f.points))
        dist, idx = self.tree.query(x, k=k)
        width = max(f.spacing, 0.35 * self.reach)
        w = np.exp(-0.5 * (dist / width) ** 2) * (dist < 2.5 * self.reach)
        w *= f.confidence[idx]
        if self.toward is not None:
            w *= np.clip(np.einsum("vki,vi->vk", self.toward[idx], n) * 4, 0, 1)
        total = w.sum(1)
        safe = np.maximum(total, 1e-12)
        tensor = np.einsum("vk,vkij->vij", w, f.tensor[idx]) / safe[:, None, None]
        lam, vec = np.linalg.eigh(tensor)
        axis = vec[:, :, 2]
        mean = np.einsum("vk,vki->vi", w, f.points[idx]) / safe[:, None]
        height = (axis * mean).sum(1)
        gap = np.where(total > 1e-9, lam[:, 2] - lam[:, 1], 0)
        offset = height - (axis * x).sum(1)
        # A sample sheet beyond reach is some other fold, not this one.
        trust = (
            gap
            * np.clip(total / 2, 0, 1)
            / (1 + (offset / (0.5 * self.reach)) ** 2) ** 2
        )
        trust *= np.abs(offset) < self.reach
        trust *= np.clip(((axis * n).sum(1) ** 2 - 0.25) / 0.5, 0, 1)
        return axis, height, trust

    def __call__(self, vertices, normals):
        from .curve_fit import Rows

        axis, height, trust = self.read(vertices, normals)
        rows = Rows()
        keep = trust > 1e-3
        rows.add(self.ids[keep], axis[keep], height[keep], self.weight * trust[keep])
        if self.axis_weight > 0 and len(self.edges):
            where = np.full(len(vertices), -1)
            where[self.ids] = np.arange(len(self.ids))
            a, b = where[self.edges[:, 0]], where[self.edges[:, 1]]
            ok = (a >= 0) & (b >= 0)
            a, b, edges = a[ok], b[ok], self.edges[ok]
            sign = np.where((axis[a] * axis[b]).sum(1) < 0, -1.0, 1.0)[:, None]
            common = unit(axis[a] + sign * axis[b])
            t = np.sqrt(trust[a] * trust[b])
            length = np.linalg.norm(
                vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1
            )
            use = t > 1e-3
            rows.add(
                edges[use, 0],
                common[use],
                np.zeros(use.sum()),
                self.axis_weight
                * t[use]
                * (self.reach / np.maximum(length[use], 0.05)) ** 2
                * 0.01,
                minus=edges[use, 1],
            )
        return rows
