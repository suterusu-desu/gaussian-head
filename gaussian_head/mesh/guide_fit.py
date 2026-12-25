# SPDX-License-Identifier: MIT
"""Robust, registered surface fitting on a fixed Catmull-Clark control mesh.

All geometry uses one right-handed millimetre frame. Observations reference
the original refined mesh. They are absolute targets, even on a later pass.
The returned delta is relative to the original cage. Preserve the original
and evaluate the result in every required view and pose before use.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, diags, eye, vstack
from scipy.sparse.linalg import LinearOperator, cg


def _incidence(nodes, degree):
    return csr_matrix(
        (
            np.ones(nodes.size),
            (np.repeat(np.arange(len(nodes)), nodes.shape[1]), nodes.ravel()),
        ),
        shape=(len(nodes), degree),
    )


def _step_matrix(step):
    """Sparse version of QuadSubdivision.apply including the boundary rule."""
    n = step.count
    faces = _incidence(step.q, n)
    edges = _incidence(step.edges, n)
    mid = edges * 0.5
    centroids = faces * 0.25
    incident = _incidence(step.edge_ids, len(step.edges))
    interior = (~step.boundary).astype(float)
    edge_rows = diags(1 - 0.5 * interior) @ mid
    edge_rows += diags(0.25 * interior) @ (incident.T @ centroids)
    d = step.degree.ravel()
    valence = step.valence.ravel()
    border = edges[step.boundary]
    boundary = np.asarray(border.sum(axis=0)).ravel()
    if np.any((boundary != 0) & (boundary != 2)):
        raise ValueError("Expected simple boundary loops")
    vertices = (
        diags(1 / (d * valence)) @ faces.T @ centroids
        + diags(2 / d**2) @ edges.T @ mid
        + diags((d - 3) / d)
    )
    # B.T @ B includes two copies of the central point on each boundary.
    vertices = diags((boundary == 0).astype(float)) @ vertices
    vertices += diags(0.25 * boundary) + 0.125 * (border.T @ border)
    return vstack((vertices, edge_rows, centroids), format="csr")


def stencil(refinement):
    """Return the linear map from control vertices to refined vertex IDs."""
    xyz = refinement.source.vertices
    matrix = eye(len(xyz), format="csr")
    for step in refinement.steps:
        matrix = _step_matrix(step) @ matrix
    if not np.allclose(matrix @ xyz, refinement.evaluate(xyz), rtol=0, atol=1e-7):
        raise ValueError("Subdivision order mismatch")
    return matrix


@dataclass(frozen=True)
class Planes:
    indices: np.ndarray
    rest_mm: np.ndarray
    target_mm: np.ndarray
    normal: np.ndarray
    confidence_area: np.ndarray

    def validate(self, reference):
        if not isinstance(self.indices, np.ndarray) or self.indices.ndim != 1:
            raise ValueError("Expected one-dimensional sample indices")
        n = len(self.indices)
        if (
            not n
            or self.indices.shape != (n,)
            or self.indices.dtype.kind not in "iu"
            or self.indices.min() < 0
            or self.indices.max() >= len(reference)
        ):
            raise ValueError("Invalid surface sample indices")
        for field in (self.rest_mm, self.target_mm, self.normal):
            if (
                not isinstance(field, np.ndarray)
                or field.shape != (n, 3)
                or field.dtype.kind not in "fiu"
                or not np.isfinite(field).all()
            ):
                raise ValueError("Invalid point or normal")
        if not np.allclose(reference[self.indices], self.rest_mm, rtol=0, atol=0.001):
            raise ValueError("Samples belong to a different bind or level")
        if not np.allclose(np.linalg.norm(self.normal, axis=1), 1, rtol=0, atol=0.001):
            raise ValueError("Expected unit surface normals")
        weight = self.confidence_area
        if (
            not isinstance(weight, np.ndarray)
            or weight.shape != (n,)
            or weight.dtype.kind not in "fiu"
            or not np.isfinite(weight).all()
            or np.any(weight <= 0)
        ):
            raise ValueError("Expected positive confidence-weighted areas")


def _regularizer(surface, width):
    """Metric membrane stiffness plus a screened thin-plate term on displacement."""
    p, q = surface.vertices, surface.quads
    a, b, c, d = p[q].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(c - a, d - b), axis=1) / 2
    mass = np.bincount(q.ravel(), weights=np.repeat(0.25 * area, 4), minlength=len(p))
    if np.any(mass <= 0) or not np.isfinite(mass).all():
        raise ValueError("Invalid control mesh area")
    u, v = q.ravel(), np.roll(q, -1, axis=1).ravel()
    length2 = np.sum((p[u] - p[v]) ** 2, axis=1)
    weights = np.repeat(area, 4) / np.maximum(2 * length2, 0.04)
    lap = csr_matrix((-weights, (u, v)), shape=(len(p),) * 2)
    lap = lap + lap.T
    lap += diags(-np.asarray(lap.sum(axis=1)).ravel())
    membrane = width**2 * lap
    plate = membrane.T @ diags(1 / mass) @ membrane
    return mass, (0.5 * membrane + 0.25 * plate).tocsr()


def fit_cage(
    refinement,
    observations,
    fixed,
    *,
    width_mm=2.5,
    anchor=0.06,
    scale_mm=1.0,
    iterations=4,
    reference_cage_mm=None,
):
    """Fit an IRLS point-to-plane field with exact constraints on cage rows.

    One confidence-weighted area per independent observation avoids multiplying
    votes from correlated depth estimators or oversampled regions. The unknown
    is a vector per free vertex so setbacks can follow a curved jaw or cranium.
    An optional corresponding identity cage regularizes *total* scan residual
    including any high-frequency noise already present in the measured bind.
    Anchors and data are always evaluated against the original registration.
    """
    surface = refinement.source
    p = surface.vertices
    fixed = np.asarray(fixed)
    anchor = np.broadcast_to(np.asarray(anchor, dtype=float), (len(p),))
    params = [width_mm, scale_mm, iterations]
    if (
        fixed.shape != (len(p),)
        or fixed.dtype != bool
        or fixed.all()
        or isinstance(iterations, bool)
        or not isinstance(iterations, int)
        or not np.isfinite(params).all()
        or min(params) <= 0
        or not np.isfinite(anchor).all()
        or anchor.min() <= 0
    ):
        raise ValueError("Invalid constraints or regularization")
    matrix = stencil(refinement)
    reference = matrix @ p
    observations = list(observations)
    if not observations:
        raise ValueError("Missing registered samples")
    for group in observations:
        group.validate(reference)
    free = np.flatnonzero(~fixed)
    ids = np.concatenate([g.indices for g in observations])
    rows = matrix[ids][:, free].tocsr()
    if not rows.nnz:
        raise ValueError("No observations on movable vertices")
    transpose = rows.T.tocsr()
    normal = np.vstack([g.normal for g in observations]).astype(float)
    target = np.vstack([g.target_mm for g in observations])
    weight = np.concatenate([g.confidence_area for g in observations])
    mass, smooth = _regularizer(surface, width_mm)
    reg = (diags(mass * anchor) + smooth).tocsr()[free][:, free]
    prior = np.zeros((len(free), 3))
    if reference_cage_mm is not None:
        template = np.asarray(reference_cage_mm, dtype=float)
        if template.shape != p.shape or not np.isfinite(template).all():
            raise ValueError("Invalid registered identity cage")
        prior = smooth[free] @ (template - p)
    squared = transpose.multiply(transpose)

    def project(x):
        return np.einsum("ij,ij->i", rows @ x.reshape(-1, 3), normal)

    def pull(values):
        return transpose @ (normal * values[:, None])

    goal = np.einsum("ij,ij->i", target - reference[ids], normal)
    x = np.zeros(len(free) * 3)
    for _ in range(iterations):
        weights = weight / np.hypot(1.0, (project(x) - goal) / scale_mm)

        def apply(v, weights=weights):
            return (reg @ v.reshape(-1, 3) + pull(weights * project(v))).ravel()

        shape = (x.size,) * 2
        diagonal = reg.diagonal()[:, None] + squared @ (weights[:, None] * normal**2)
        precondition = diags(1.0 / diagonal.ravel())
        x, status = cg(
            LinearOperator(shape, matvec=apply, dtype=float),
            (pull(weights * goal) + prior).ravel(),
            x0=x,
            M=precondition,
            rtol=1e-6,
            maxiter=1000,
        )
        if status != 0 or not np.isfinite(x).all():
            raise ValueError("Surface fit did not converge")
    delta = np.zeros(p.shape, dtype=float)
    delta[free] = x.reshape(-1, 3)
    return delta
