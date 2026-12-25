# SPDX-License-Identifier: MIT
"""Fit anatomical curves traced in calibrated views on a fixed control mesh.

A depth map alone cannot say which fold of a pinna a point belongs to. Named
curves can. Each curve is a chain of vertices on the refined surface and a
polyline traced in one or more photographs. The control mesh moves so that the
projected chain lies on its trace, slides freely along it, and otherwise keeps
the local shape of a sound reference (as rigid as possible). Outline traces are
matched to the silhouette of the current surface in that view.

Everything is in one right-handed millimetre frame. Traces use pixel centres
at +0.5, as :mod:`gaussian_head.mesh.projection`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags, eye, kron, vstack
from scipy.sparse.linalg import factorized

from .projection import project
from .surface import normals, unit


@dataclass(frozen=True)
class Trace:
    """One polyline in one view. ``chain`` names a mesh curve, or None for outline."""

    W: np.ndarray
    K: np.ndarray
    xy: np.ndarray
    chain: str | None = None
    weight: float = 1.0
    sigma_px: float = 1.0
    view: str | None = None

    def __post_init__(self):
        xy = np.asarray(self.xy, float)
        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or not np.isfinite(xy).all():
            raise ValueError("Expected a polyline of at least two finite pixels")
        if not np.isfinite(self.weight) or self.weight < 0 or not self.sigma_px > 0:
            raise ValueError("Invalid trace weight")
        if np.any(np.linalg.norm(np.diff(xy, axis=0), axis=1) <= 0):
            raise ValueError("Repeated polyline vertex")
        object.__setattr__(self, "xy", xy)


@dataclass
class Rows:
    """Scalar residual rows ``normal . x = goal`` on refined vertices.

    With ``minus`` a row acts on the difference of two vertices instead.
    """

    ids: list = field(default_factory=list)
    normal: list = field(default_factory=list)
    goal: list = field(default_factory=list)
    weight: list = field(default_factory=list)
    minus: list = field(default_factory=list)

    def add(self, ids, normal, goal, weight, minus=None):
        self.ids.append(np.asarray(ids, int))
        self.normal.append(np.asarray(normal, float).reshape(-1, 3))
        self.goal.append(np.asarray(goal, float))
        self.weight.append(np.asarray(weight, float))
        self.minus.append(
            np.full(len(self.ids[-1]), -1) if minus is None else np.asarray(minus, int)
        )

    def stack(self):
        if not self.ids:
            empty = np.zeros(0, int)
            return empty, np.zeros((0, 3)), np.zeros(0), np.zeros(0), empty
        return tuple(
            np.concatenate(v)
            for v in (self.ids, self.normal, self.goal, self.weight, self.minus)
        )


def densify(xy, step=0.5):
    """Resample a polyline at a roughly even spacing. Keeps both ends."""
    xy = np.asarray(xy, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    t = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / step)) + 1))
    return np.column_stack([np.interp(t, s, c) for c in xy.T])


def smooth_polyline(xy, step=0.5, sigma_px=1.2):
    """Round the corners of a hand trace. The ends stay where they were read."""
    from scipy.ndimage import gaussian_filter1d

    q = densify(xy, step)
    if len(q) < 5:
        return q
    pad = (
        2 * q[[0]] - q[1 : min(len(q), 24)][::-1],
        2 * q[[-1]] - q[-min(len(q), 24) : -1][::-1],
    )
    k = len(pad[0])
    r = gaussian_filter1d(np.vstack((pad[0], q, pad[1])), sigma_px / step, axis=0)
    return r[k : k + len(q)]


def nearest(points, line):
    """Closest points on a polyline: position, unit normal, arc fraction, interior."""
    a, b = line[:-1], line[1:]
    d = b - a
    length = np.linalg.norm(d, axis=1)
    t = np.einsum("pqi,qi->pq", points[:, None] - a[None], d) / length**2
    foot = a[None] + np.clip(t, 0, 1)[..., None] * d[None]
    dist = np.linalg.norm(points[:, None] - foot, axis=2)
    k = dist.argmin(1)
    r = np.arange(len(points))
    tangent = d[k] / length[k, None]
    arc = np.r_[0, np.cumsum(length)]
    frac = (arc[k] + np.clip(t[r, k], 0, 1) * length[k]) / arc[-1]
    beyond = ((k == 0) & (t[r, k] < 0)) | ((k == len(d) - 1) & (t[r, k] > 1))
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    return foot[r, k], normal, frac, ~beyond


def image_row(points, W, K, direction, goal_px):
    """Linearise ``direction . projection(point) = goal`` in millimetres at depth."""
    xy, z, _ = project(points, W, K)
    f = 0.5 * (K[0, 0] + K[1, 1])
    dx = (K[0, 0] * W[0, :3] + (K[0, 2] - xy[:, :1]) * W[2, :3]) / f
    dy = (K[1, 1] * W[1, :3] + (K[1, 2] - xy[:, 1:]) * W[2, :3]) / f
    row = direction[:, :1] * dx + direction[:, 1:] * dy
    error = (direction * (goal_px - xy)).sum(1) * z / f
    return row, (row * points).sum(1) + error, error


def silhouette(points, tri, normal, W, K, allowed):
    """Vertices of edges that turn from facing to averted in this view."""
    _, _, toward = project(points, W, K)
    facing = (normal * toward).sum(1) > 0
    f = facing[tri]
    crossing = tri[f.any(1) & ~f.all(1)]
    ids = np.unique(crossing)
    return ids[allowed[ids]]


def graph(quads, count, extra=None):
    """Undirected neighbour pairs of the control mesh, plus optional struts."""
    pairs = np.vstack([quads[:, [i, (i + 1) % 4]] for i in range(4)])
    # Quad diagonals resist shear, which edges alone leave free.
    pairs = np.vstack((pairs, quads[:, [0, 2]], quads[:, [1, 3]]))
    if extra is not None and len(extra):
        pairs = np.vstack((pairs, np.asarray(extra, int)))
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    if pairs.min() < 0 or pairs.max() >= count:
        raise ValueError("Invalid neighbour graph")
    return pairs


def struts(points, normal, ids, reach=9.0, opposing=-0.15):
    """Pair the two sheets of a thin part so that fitting one carries the other."""
    from scipy.spatial import cKDTree

    ids = np.asarray(ids)
    tree = cKDTree(points[ids])
    pairs = []
    for i in ids:
        near = ids[tree.query_ball_point(points[i], reach)]
        d = points[near] - points[i]
        length = np.linalg.norm(d, axis=1)
        behind = (d @ normal[i]) < -0.55 * np.maximum(length, 1e-9)
        ok = behind & ((normal[near] @ normal[i]) < opposing)
        if ok.any():
            j = near[ok][length[ok].argmin()]
            pairs.append((i, j))
    return np.asarray(pairs, int).reshape(-1, 2)


def rotations(edges, i, j, moved, weight, count):
    """Best local rotation per vertex between reference edges and current ones."""
    outer = weight[:, None, None] * np.einsum("ei,ej->eij", moved, edges)
    s = np.zeros((count, 3, 3))
    np.add.at(s, i, outer)
    np.add.at(s, j, outer)
    # A tiny isotropic term keeps an isolated or flat star well posed.
    s += 1e-9 * np.eye(3)
    u, _, v = np.linalg.svd(s)
    flip = np.linalg.det(u @ v)
    u[:, :, 2] *= flip[:, None]
    return u @ v


def fit(
    matrix,
    tri,
    reference,
    start,
    free,
    pairs,
    chains,
    traces,
    *,
    stiffness=1.0,
    pair_weight=None,
    bend=0.0,
    hold=None,
    hold_weight=None,
    outline=None,
    observations=None,
    iterations=30,
    early=8,
    reach_px=14.0,
    step_mm=2.5,
    drift_px=0.0,
    offset=None,
):
    """Return the control positions and a residual report.

    Views named in ``Trace.view`` may carry one image offset each, at most
    ``drift_px`` long and pulled to zero, for a camera path registered slightly
    off the others. It is estimated from the residuals and never moves the mesh.

    ``matrix`` maps control vertices to the refined surface, to which a constant
    ``offset`` may be added (relief kept from an earlier fit). ``reference`` holds
    the local shape to preserve and ``start`` the initial positions; they may
    differ, for example a sound template and a collapsed earlier fit. During the
    first ``early`` rounds a chain is matched by arc length, later only the
    distance across the trace counts. ``observations(points, normals)`` may add
    further :class:`Rows`, for example measured depth.
    """
    matrix = csr_matrix(matrix)
    q = np.asarray(start, float).copy()
    ref = np.asarray(reference, float)
    free = np.asarray(free)
    relief = (
        np.zeros((matrix.shape[0], 3)) if offset is None else np.asarray(offset, float)
    )
    if relief.shape != (matrix.shape[0], 3):
        raise ValueError("Mismatched relief")
    n = len(q)
    if q.shape != (n, 3) or ref.shape != q.shape or matrix.shape[1] != n:
        raise ValueError("Mismatched control mesh")
    if free.dtype != bool or free.shape != (n,) or not free.any():
        raise ValueError("Expected a mask of movable control vertices")
    if not np.isfinite(q).all() or not np.isfinite(ref).all():
        raise ValueError("Invalid control positions")
    if not stiffness > 0 or iterations < 1 or not step_mm > 0:
        raise ValueError("Invalid solver settings")
    for t in traces:
        if t.chain is not None and t.chain not in chains:
            raise ValueError(f"No mesh chain for trace {t.chain}")
    use = free[pairs].any(1)
    i, j = pairs[use].T
    edge = ref[i] - ref[j]
    w = np.ones(len(i)) if pair_weight is None else np.asarray(pair_weight, float)[use]
    w = stiffness * w
    F = np.flatnonzero(free)
    column = np.full(n, -1)
    column[F] = np.arange(len(F))
    count = len(i)
    e = np.arange(count)
    grad = coo_matrix(
        (np.r_[np.ones(count), -np.ones(count)], (np.r_[e, e], np.r_[i, j])),
        shape=(count, n),
    ).tocsr()
    shape_matrix = grad.T @ diags(w) @ grad
    if bend > 0:
        degree = np.maximum(np.asarray(abs(grad).sum(0)).ravel(), 1)
        lap = diags(1 / degree) @ (grad.T @ grad)
        shape_matrix = shape_matrix + bend * (lap.T @ lap)
        bend_rhs = bend * (lap.T @ (lap @ ref))
    else:
        bend_rhs = np.zeros_like(q)
    hw = (
        np.zeros(n)
        if hold_weight is None
        else np.broadcast_to(hold_weight, (n,)).astype(float)
    )
    target = q.copy() if hold is None else np.asarray(hold, float)
    base = (shape_matrix + diags(hw + 1e-6)).tocsr()
    chains = {k: np.asarray(v, int) for k, v in chains.items()}
    lines = [smooth_polyline(t.xy) for t in traces]
    drift = {t.view: np.zeros(2) for t in traces if t.view is not None}
    history = []
    for it in range(iterations):
        p = matrix @ q + relief
        nm = normals(p, tri)
        rows = Rows()
        stats = {}
        votes = {k: [] for k in drift}
        for t, line in zip(traces, lines, strict=True):
            line = line + drift.get(t.view, 0.0)
            if t.chain is None:
                if outline is None:
                    raise ValueError("Outline traces need an outline mask")
                vote = _outline_rows(
                    rows, stats, p, tri, nm, t, line, outline, reach_px
                )
            else:
                vote = _chain_rows(
                    rows, stats, p, chains[t.chain], t, line, it < early, reach_px
                )
            if t.view is not None and vote is not None:
                votes[t.view].append((t.weight, *vote))
        if drift_px > 0:
            for k, items in votes.items():
                drift[k] = _drift(items, drift[k], drift_px)
        if observations is not None:
            extra = observations(p, nm)
            for k in range(len(extra.ids)):
                rows.add(
                    extra.ids[k],
                    extra.normal[k],
                    extra.goal[k],
                    extra.weight[k],
                    extra.minus[k],
                )
        ids, normal, goal, weight, minus = rows.stack()
        sel = matrix[ids]
        if np.any(minus >= 0):
            sel = sel - diags((minus >= 0).astype(float)) @ matrix[np.maximum(minus, 0)]
        A = vstack(
            [csr_matrix((0, 3 * len(F)))]
            + (
                [
                    coo_matrix(
                        _expand(sel, normal, column, len(F)),
                        shape=(len(ids), 3 * len(F)),
                    )
                ]
                if len(ids)
                else []
            )
        ).tocsr()
        rot = rotations(edge, i, j, q[i] - q[j], w, n)
        mean = 0.5 * (rot[i] + rot[j])
        rhs = grad.T @ (w[:, None] * np.einsum("eij,ej->ei", mean, edge))
        rhs += np.einsum("nij,nj->ni", rot, bend_rhs) + hw[:, None] * target + 1e-6 * q
        fixed = np.where(free[:, None], 0.0, q)
        rhs = (rhs - base @ fixed)[F]
        known = np.zeros(0)
        if len(ids):
            shift = relief[ids] - np.where(
                minus[:, None] >= 0, relief[np.maximum(minus, 0)], 0
            )
            known = np.einsum("ij,ij->i", sel @ fixed + shift, normal)
        H = kron(base[F][:, F], eye(3), format="csr") + A.T @ diags(weight) @ A
        solve = factorized(H.tocsc())
        x = solve(rhs.ravel() + A.T @ (weight * (goal - known))).reshape(-1, 3)
        move = x - q[F]
        size = np.linalg.norm(move, axis=1)
        move *= np.minimum(1, step_mm / np.maximum(size, 1e-12))[:, None]
        q[F] += move
        history.append(float(np.abs(size).max()))
        if it >= early and history[-1] < 2e-3:
            break
    return q, {
        "traces": stats,
        "largest_step_mm": history,
        "drift_px": {k: v.tolist() for k, v in drift.items()},
    }


def _drift(items, current, limit):
    """Ridge estimate of one image offset from distances across the traces."""
    H, g = np.zeros((2, 2)), np.zeros(2)
    total = 0.0
    for weight, normal, error in items:
        share = weight / len(error) * _robust(error, 3.0)
        H += (share[:, None] * normal).T @ normal
        g += (share * error) @ normal
        total += share.sum()
    if total <= 0:
        return current
    # The prior counts as much as a tenth of the evidence.
    H += 0.1 * total * np.eye(2)
    offset = current + np.linalg.solve(H, g - 0.1 * total * current)
    return offset * min(1.0, limit / max(np.linalg.norm(offset), 1e-12))


def _expand(sel, normal, column, width):
    sel = sel.tocoo()
    c = column[sel.col]
    ok = c >= 0
    r, c, v = sel.row[ok], c[ok], sel.data[ok]
    return (
        np.concatenate([v * normal[r, k] for k in range(3)]),
        (np.tile(r, 3), np.concatenate([3 * c + k for k in range(3)])),
    )


def _robust(error, scale):
    return 1 / (1 + (error / scale) ** 2)


def _chain_rows(rows, stats, p, chain, trace, line, early, reach):
    W, K = np.asarray(trace.W, float), np.asarray(trace.K, float)
    xy, z, _ = project(p[chain], W, K)
    mm = z / (0.5 * (K[0, 0] + K[1, 1]))
    share = trace.weight / len(chain)
    foot, normal, _, inside = nearest(xy, line)
    dist = np.linalg.norm(xy - foot, axis=1)
    key = (trace.chain, len(stats))
    good = inside & (dist < reach)
    if early:
        # Arc length along both curves. The ends of a trace are anatomical.
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[chain], axis=0), axis=1))]
        t = np.linspace(0, 1, len(line))
        goal = np.column_stack([np.interp(s / s[-1], t, c) for c in line.T])
        for axis in np.eye(2):
            d = np.broadcast_to(axis, xy.shape)
            r, g, _ = image_row(p[chain], W, K, d, goal)
            rows.add(chain, r, g, np.full(len(chain), 40 * share))
    elif good.any():
        ids = chain[good]
        r, g, err = image_row(p[ids], W, K, normal[good], foot[good])
        scale = 1.6 * trace.sigma_px * mm[good]
        rows.add(ids, r, g, 100 * share * _robust(err, scale))
    stats[key] = {
        "used": int(good.sum()),
        "of": len(chain),
        "median_px": float(np.median(dist[good])) if good.any() else None,
        "p90_px": float(np.percentile(dist[good], 90)) if good.any() else None,
    }
    if early or not good.any():
        return None
    return normal[good], ((xy - foot)[good] * normal[good]).sum(1)


def _outline_rows(rows, stats, p, tri, nm, trace, line, allowed, reach):
    W, K = np.asarray(trace.W, float), np.asarray(trace.K, float)
    ids = silhouette(p, tri, nm, W, K, allowed)
    key = ("outline", len(stats))
    if not len(ids):
        stats[key] = {"used": 0, "of": len(line), "median_px": None, "p90_px": None}
        return None
    xy, _, _ = project(p[ids], W, K)
    # The surface normal of a silhouette point lies in the image plane.
    out = nm[ids] @ W[:3, :3].T
    out = unit(out[:, :2])
    tangent = unit(np.gradient(line, axis=0))
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    chosen, feet, dirs = [], [], []
    for c, t, m in zip(line, tangent, normal, strict=True):
        d = xy - c
        along, across = d @ t, d @ m
        side = out @ m
        near = (abs(along) < 1.1) & (abs(across) < reach) & (abs(side) > 0.6)
        if not near.any():
            continue
        k = np.flatnonzero(near)
        # The outermost layer in the direction the surface itself faces.
        sign = np.sign(np.median(side[k]))
        k = k[np.sign(side[k]) == sign]
        k = k[np.argmax(across[k] * sign)]
        chosen.append(k)
        feet.append(c)
        dirs.append(m)
    if not chosen:
        stats[key] = {"used": 0, "of": len(line), "median_px": None, "p90_px": None}
        return None
    k = np.asarray(chosen)
    d, m = np.asarray(feet), np.asarray(dirs)
    r, g, err = image_row(p[ids[k]], W, K, m, d)
    px = np.abs(((xy[k] - d) * m).sum(1))
    scale = 2.5 * trace.sigma_px * np.median(np.abs(err) / np.maximum(px, 1e-9))
    rows.add(
        ids[k], r, g, 100 * trace.weight / len(line) * _robust(err, max(scale, 1e-6))
    )
    stats[key] = {
        "used": len(k),
        "of": len(line),
        "median_px": float(np.median(px)),
        "p90_px": float(np.percentile(px, 90)),
    }
    return m, ((xy[k] - d) * m).sum(1)


def chain_path(quads, vertices, waypoints):
    """Shortest edge path on the refined mesh through named control vertices."""
    from scipy.sparse.csgraph import dijkstra

    a = quads.ravel()
    b = np.roll(quads, -1, axis=1).ravel()
    length = np.linalg.norm(vertices[a] - vertices[b], axis=1)
    g = csr_matrix((np.maximum(length, 1e-9), (a, b)), shape=(len(vertices),) * 2)
    g = g.maximum(g.T)
    path = [int(waypoints[0])]
    for s, e in pairwise(waypoints):
        dist, back = dijkstra(g, indices=int(s), return_predecessors=True, limit=80.0)
        if not np.isfinite(dist[int(e)]):
            raise ValueError("Waypoints lie on separate parts")
        leg = [int(e)]
        while leg[-1] != s:
            leg.append(int(back[leg[-1]]))
        path.extend(leg[::-1][1:])
    return np.asarray(path)


def contact_pairs(matrix, vertices, tri, reference, limit=4000):
    """Control pairs whose sheets cross on the refined surface.

    Each crossing names the control vertices that lead its two faces. Added to
    the graph as struts they keep the spacing of the sound reference there. The
    pair closest in the reference is used, so a strut stays short.
    """
    from ._support.untangle import find_self_intersections

    report = find_self_intersections(vertices, tri, witness_limit=limit)
    faces = np.asarray(report["witness_pairs"], int).reshape(-1, 2)
    if not len(faces):
        return np.zeros((0, 2), int), 0
    matrix = csr_matrix(matrix)
    lead = np.asarray(matrix.argmax(1)).ravel()
    pairs = []
    for a, b in faces:
        u, v = np.unique(lead[tri[a]]), np.unique(lead[tri[b]])
        d = np.linalg.norm(reference[u][:, None] - reference[v][None], axis=2)
        d[u[:, None] == v[None]] = np.inf
        for k in np.argsort(d, axis=None)[:3]:
            i, j = np.unravel_index(k, d.shape)
            if np.isfinite(d[i, j]):
                pairs.append((min(u[i], v[j]), max(u[i], v[j])))
    return np.unique(np.asarray(pairs, int).reshape(-1, 2), axis=0), report["count"]
