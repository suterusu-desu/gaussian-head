# SPDX-License-Identifier: MIT
"""Carry the socket lining and wet rim with a reshaped lid, in contact with the globe.

Port of Humanoit's ``dna/face-eyes.js`` (MIT, (c) 2026 Avetis Zakharyan and
Humanoit contributors). A patch keeps its local shape through a mean-value
Laplacian of its *offset*, follows matched points, and keeps the radial depth it
had over the eyeball at rest. Each Gauss-Newton pass also solves one shared
rigid step. The port solves the normal equations directly instead of twenty
Jacobi-preconditioned iterations, and takes its patches from GNM groups instead
of an archive.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags, eye, vstack
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from .projection import Rays
from .surface import unit


def mean_value_laplacian(points, tri):
    """Row-normalised mean-value weights over the root of the mixed Voronoi area."""
    p = np.asarray(points, float)
    t = np.asarray(tri, int)
    n = len(p)
    x = p[t]
    edge = np.roll(x, -1, axis=1) - x
    twice = np.linalg.norm(np.cross(edge[:, 0], edge[:, 1]), axis=1)
    good = twice > 1e-13
    t, edge, twice = t[good], edge[good], twice[good]
    length2 = (edge**2).sum(2)
    # The scalar product of the two edges that leave each corner.
    inner = -(edge * np.roll(edge, 1, axis=1)).sum(2)
    obtuse = inner <= 0
    any_obtuse = obtuse.any(1)
    voronoi = (
        length2 * np.roll(inner, 1, axis=1)
        + np.roll(length2, 1, axis=1) * np.roll(inner, -1, axis=1)
    ) / (8 * twice[:, None])
    share = np.where(
        any_obtuse[:, None], twice[:, None] * np.where(obtuse, 0.25, 0.125), voronoi
    )
    area = np.bincount(t.ravel(), share.ravel(), n)
    size = np.sqrt(length2)
    cosine = np.clip(inner / (size * np.roll(size, 1, axis=1)), -1 + 1e-12, 1)
    half = np.sqrt((1 - cosine) / (1 + cosine))
    i = np.concatenate((t.ravel(), t.ravel()))
    j = np.concatenate((np.roll(t, -1, axis=1).ravel(), np.roll(t, 1, axis=1).ravel()))
    w = np.concatenate(
        ((half / size).ravel(), (half / np.roll(size, 1, axis=1)).ravel())
    )
    weight = coo_matrix((w, (i, j)), shape=(n, n)).tocsr()
    total = np.asarray(weight.sum(1)).ravel()
    ok = (total > 0) & (area > 0)
    scale = np.where(ok, 1 / np.sqrt(np.where(ok, area, 1)), 0)
    return diags(scale) @ (
        eye(n) - diags(np.where(ok, 1 / np.where(ok, total, 1), 0)) @ weight
    )


class Globe:
    """First crossing of the ray from the eye centre through a point."""

    def __init__(self, vertices, tri, center=None):
        self.vertices = np.asarray(vertices, float)
        self.tri = np.asarray(tri, int)
        used = np.unique(self.tri)
        if len(used) < 4:
            raise ValueError("Expected an eyeball surface")
        self.center = (
            self.vertices[used].mean(0) if center is None else np.asarray(center, float)
        )
        self.rays = Rays(self.vertices, self.tri)
        a, b, c = self.vertices[self.tri].transpose(1, 0, 2)
        normal = unit(np.cross(b - a, c - a))
        outward = np.sign(((a + b + c) / 3 - self.center) @ np.eye(3) * normal).sum(1)
        self.normal = normal * np.where(outward < 0, -1.0, 1.0)[:, None]

    def __call__(self, points):
        """Signed radial gap, unit ray, surface normal and hit mask."""
        d = np.asarray(points, float) - self.center
        length = np.linalg.norm(d, axis=1)
        ray = d / np.maximum(length, 1e-12)[:, None]
        hit, _, reach = self.rays.cast(np.broadcast_to(self.center, ray.shape), ray)
        ok = (hit >= 0) & (length > 1e-7)
        gap = np.where(ok, length - np.where(ok, reach, 0), 0)
        return gap, ray, self.normal[np.maximum(hit, 0)], ok


class Contact:
    """Hold the rest depth over the globe as rows for :func:`curve_fit.fit`."""

    def __init__(self, globe, rest, ids, *, weight=20.0, falloff=1.2, offset=0.0):
        self.globe, self.ids = globe, np.asarray(ids, int)
        gap, _, _, ok = globe(rest[self.ids])
        if not ok.all():
            raise ValueError("The eyeball does not close behind the lid")
        self.depth = gap + offset
        self.weight = weight * np.exp(-((np.maximum(gap, 0) / falloff) ** 2))

    def __call__(self, vertices, normals):
        from .curve_fit import Rows

        x = vertices[self.ids]
        gap, ray, normal, ok = self.globe(x)
        # First order distance to the tangent plane under the point.
        error = (gap - self.depth) * (normal * ray).sum(1)
        rows = Rows()
        rows.add(
            self.ids[ok], normal[ok], ((normal * x).sum(1) - error)[ok], self.weight[ok]
        )
        return rows


def _rows(count, index, normal, error, weight, arm):
    """Weighted point-to-plane rows for local steps and one shared rigid step."""
    s = np.sqrt(weight)[:, None]
    m = np.arange(len(index))
    columns = (3 * index[:, None] + np.arange(3)).ravel()
    local = coo_matrix(
        ((s * normal).ravel(), (np.repeat(m, 3), columns)),
        shape=(len(index), 3 * count),
    )
    return local, np.hstack((s * normal, s * np.cross(arm, normal))), s[:, 0] * error


def seat(
    points,
    tri,
    match,
    target,
    globe,
    contact,
    *,
    rest_globe=None,
    locks=(),
    regularity=1.0,
    alignment=20.0,
    contact_weight=20.0,
    offset=0.0,
    passes=2,
):
    """Fit one lining patch. ``points`` is its rest shape.

    ``match`` lists patch vertices with wanted positions ``target``. ``contact``
    holds one weight per patch vertex, zero where the lining is free. The rest
    depth is read from ``rest_globe``, which may differ from the present globe.
    """
    rest = np.asarray(points, float)
    match = np.asarray(match, int)
    target = np.asarray(target, float)
    c = np.asarray(contact, float)
    n = len(rest)
    if target.shape != (len(match), 3) or not len(match) or c.shape != (n,):
        raise ValueError("Mismatched lining constraints")
    if (
        np.any(c < 0)
        or min(regularity, alignment) <= 0
        or contact_weight < 0
        or passes < 1
    ):
        raise ValueError("Invalid lining weights")
    ids = np.flatnonzero(c > 0)
    depth, _, _, ok = (rest_globe or globe)(rest[ids])
    if not ok.all():
        raise ValueError("The rest eyeball does not close behind the lining")
    depth = depth + offset
    lap = csr_matrix(mean_value_laplacian(rest, tri) * np.sqrt(regularity))
    zero = csr_matrix((n, 6))
    current, moved = rest.copy(), np.zeros_like(rest)
    for _ in range(passes):
        center = current.mean(0)
        blocks, rigid, errors = [], [], []
        for k in range(3):
            pick = coo_matrix(
                (np.ones(n), (np.arange(n), 3 * np.arange(n) + k)), shape=(n, 3 * n)
            )
            blocks.append(lap @ pick.tocsr())
            rigid.append(zero.toarray())
            errors.append(lap @ moved[:, k])
        for k in range(3):
            axis = np.broadcast_to(np.eye(3)[k], (len(match), 3))
            miss = current[match, k] - target[:, k]
            strength = np.full(len(match), alignment)
            a, b, e = _rows(n, match, axis, miss, strength, current[match] - center)
            blocks.append(a)
            rigid.append(b)
            errors.append(e)
        gap, ray, normal, hit = globe(current[ids])
        j = ids[hit]
        error = ((gap - depth) * (normal * ray).sum(1))[hit]
        a, b, e = _rows(
            n, j, normal[hit], error, contact_weight * c[j] ** 2, current[j] - center
        )
        blocks.append(a)
        rigid.append(b)
        errors.append(e)
        A = csr_matrix(vstack(blocks))
        B = np.vstack(rigid)
        e = np.concatenate(errors)
        H = (A.T @ A + 1e-5 * eye(3 * n)).tocsc()
        # Eliminate the six rigid unknowns through their Schur complement.
        C = A.T @ B
        y = spsolve(H, np.column_stack((A.T @ e, C)))
        S = B.T @ B + 1e-5 * np.eye(6) - C.T @ y[:, 1:]
        d = np.linalg.solve(S, -(B.T @ e) + C.T @ y[:, 0])
        local = (-y[:, 0] - y[:, 1:] @ d).reshape(-1, 3)
        R = Rotation.from_rotvec(d[3:]).as_matrix()
        current = (current - center + local) @ R.T + center + d[:3]
        moved = (moved + local) @ R.T
    result = current
    if len(locks):
        result = result.copy()
        result[np.asarray(locks, int)] = rest[np.asarray(locks, int)]
    return result


def separate(shell, edge, normal, shell_share=0.5, edge_share=0.5):
    """Part paired inner-corner points that crossed, each by its own share."""
    if min(shell_share, edge_share) < 0:
        raise ValueError("Invalid correction share")
    gap = np.minimum(((shell - edge) * normal).sum(1), 0)[:, None]
    return shell - gap * shell_share * normal, edge + gap * edge_share * normal
