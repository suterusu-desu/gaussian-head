"""Calibrated pinhole geometry and conservative fitting of observed neutral surfaces."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree


def project(xyz, W, K):
    """Project world-space points into one or more registered views."""
    local = np.asarray(xyz) @ np.swapaxes(W[..., :3, :3], -1, -2) + W[..., None, :3, 3]
    image = local @ np.swapaxes(K, -1, -2)
    return image[..., :2] / np.maximum(image[..., 2:], 1e-7)


def align_similarity(src, target, weights=None):
    """Return the proper scaled rotation and translation in target = src @ R + t."""
    x, y = np.asarray(src, dtype=float), np.asarray(target, dtype=float)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
    if (x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or w.shape != (len(x),)
            or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(w).all()
            or np.any(w < 0) or (w > 0).sum() < 3):
        raise ValueError("Need finite, corresponding 3D anchors with nonnegative weights")
    w = w / w.sum()
    a, b = w @ x, w @ y
    x, y = x - a, y - b
    u, s, vh = np.linalg.svd((x * w[:, None]).T @ y)
    if s[1] <= max(s[0] * 1e-8, 1e-12):
        raise ValueError("Collinear anchors cannot constrain head rotation")
    sign = np.array([1, 1, np.sign(np.linalg.det(u @ vh))])
    scale = (s @ sign) / (w @ np.sum(x * x, axis=1))
    matrix = ((u * sign) @ vh) * scale
    return matrix, b - a @ matrix


def triangulate(xy, weights, W, K, iterations=6):
    """Robust multi-ray intersection, with pixel-space reweighting for detector outliers."""
    W, K = np.asarray(W, dtype=float), np.asarray(K, dtype=float)
    xy = np.asarray(xy, dtype=float)
    w0 = np.asarray(weights, dtype=float)
    if (xy.shape != (*w0.shape, 2) or w0.ndim != 2 or len(W) != len(xy)
            or W.shape[1:] != (4, 4) or K.shape != (len(W), 3, 3)
            or (w0 < 0).any() or not np.isfinite(w0).all()):
        raise ValueError("Expected registered pixel tracks and nonnegative view weights")
    w0 = np.where(np.isfinite(xy).all(-1), w0, 0.0)
    xy = np.where(w0[..., None] > 0, xy, 0.0)
    origin = -(W[:, :3, 3:4].transpose(0, 2, 1) @ W[:, :3, :3])[:, 0]
    uv = np.concatenate([xy, np.ones((*w0.shape, 1))], -1)
    rays = uv @ np.linalg.inv(K).transpose(0, 2, 1) @ W[:, :3, :3]
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    planes = np.eye(3) - rays[..., :, None] * rays[..., None, :]
    rhs = (planes @ origin[:, None, :, None])[..., 0]
    w = w0
    for step in range(iterations + 1):
        H = np.einsum("nl,nlij->lij", w, planes)
        b = np.einsum("nl,nli->li", w, rhs)
        X = np.linalg.solve(H + 1e-12 * np.eye(3), b[..., None])[..., 0]
        if step == iterations:
            break
        error = np.linalg.norm(project(X, W, K) - xy, axis=-1)
        w = w0 / (1.0 + (error / max(3.5, 16 * 0.63**step)) ** 2)
    eig = np.linalg.eigvalsh(H)
    stable = (eig[:, 0] > 0.001 * eig[:, 2]) & ((w > 0).sum(0) >= 3)
    confidence = np.where(stable, w.sum(0), 0.0)
    if np.count_nonzero(confidence) < 3:
        raise ValueError("Need at least three separated cameras observing common facial landmarks")
    return X, confidence


def _smooth(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def normals(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    area = np.cross(b - a, c - a)
    n = np.zeros_like(vertices, dtype=float)
    for corner in faces.T:
        np.add.at(n, corner, area)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


def mesh_graph(v, faces):
    pairs = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    a, b = np.unique(np.sort(pairs, axis=1), axis=0).T
    lengths = np.linalg.norm(v[a] - v[b], axis=1)
    graph = sparse.csr_matrix((lengths, (a, b)), shape=(len(v), len(v)))
    return graph + graph.T


def _sample_rgb(frame, uv):
    h, w = frame.shape[:2]
    x, y = np.rint(uv).astype(np.int64).T
    valid = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    rgb = np.zeros((len(uv), 3), float)
    rgb[valid] = frame[y[valid], x[valid], :3]
    return rgb, valid


def register_surface(v, faces, groups, landmark_ids, cloud, W, K, frames=None, views=None):
    """Fit a confidence-weighted normal displacement while preserving lip and lid contacts.

    All units are millimetres. Only observed short-range surface samples drive
    the correction. Unseen regions retain the articulated template.
    """
    graph = mesh_graph(v, faces)
    exterior = groups["skin_exterior"]

    def distance(mask):
        if not np.any(mask):
            return np.full(len(v), np.inf)
        return sparse.csgraph.dijkstra(graph, directed=False, indices=np.flatnonzero(mask), min_only=True)

    protected = groups["upper_lip"] | groups["lower_lip"] | groups["eye_sockets"]
    mobility = _smooth(distance(protected) / 8.0) * exterior
    n = normals(v, faces)
    lift = np.zeros(len(v))
    if len(cloud):
        d, idx = cKDTree(cloud).query(v, k=list(range(1, min(16, len(cloud)) + 1)), workers=2)
        along = np.einsum("nki,ni->nk", cloud[idx] - v[:, None], n)
        w = np.exp(-d**2 / 18.0) * _smooth((5 - np.abs(along)) / 3)
        target = (w * along).sum(1) / np.maximum(w.sum(1), 1e-3)
        strength = _smooth(w.sum(1) / 3.0) * mobility
        adj = graph.copy()
        adj.data[:] = 1
        L = sparse.eye(len(v)) - sparse.diags(1 / np.maximum(adj.sum(1).A1, 1)) @ adj
        H = sparse.diags(strength + 0.18 + 1.5 * (1 - mobility)) + 13.0 * (L.T @ L)
        lift = sparse.linalg.spsolve(H.tocsc(), strength * target).clip(-2.4, 2.4)
        # Reject foldovers by line search, preserving the local support of the displacement.
        tri = faces[exterior[faces].all(1)]

        def area(p):
            a, b, c = p[tri].transpose(1, 0, 2)
            return np.cross(b - a, c - a)

        initial = area(v)
        for _ in range(10):
            flip = (initial * area(v + lift[:, None] * n)).sum(1) < 0
            if not flip.any():
                break
            lift[np.unique(tri[flip])] *= 0.5
        if np.any((initial * area(v + lift[:, None] * n)).sum(1) < 0):
            raise ValueError("Neutral surface adjustment would invert a skin triangle")

    shell = v + lift[:, None] * n
    jaw = distance(np.isin(np.arange(len(v)), np.unique(landmark_ids[2:15])))
    core = [mask for name, mask in groups.items() if name.endswith("_region")
            and "temple" not in name and "parotid" not in name]
    center = np.logical_or.reduce(core) if core else exterior
    patch = np.maximum(_smooth((16 - distance(center)) / 15), _smooth((26 - jaw) / 15))
    bridge = _smooth((distance(distance(patch > .82) > 21) - 10) / 10)
    patch = np.maximum(patch, bridge) * (1 - _smooth((13 - distance(groups["ears"])) / 12)) * exterior
    if frames is not None and views is not None and len(views):
        total, count = np.zeros(len(v)), np.zeros(len(v))
        # Compare fringe colour with the visible mid-face of this capture to avoid
        # a hard brightness threshold or assumptions about the actor's complexion.
        cheek = groups.get("left_cheek_region", center) | groups.get("right_cheek_region", center)
        for j in views:
            rgb, valid = _sample_rgb(frames[j], project(shell, W[j], K[j]))
            visibility = valid * _smooth((-n @ W[j, 2, :3] - 0.35) / 0.5)
            measured = cheek & (visibility > 0.3)
            if measured.sum() < 8:
                continue
            reference = np.median(rgb[measured], axis=0)
            similar = 1.0 - _smooth((np.linalg.norm(rgb - reference, axis=1) /
                                     max(np.linalg.norm(reference), 40) - 0.33) / 0.4)
            total += visibility * similar
            count += visibility
        reliability = np.divide(total, count, out=np.ones(len(v)), where=count > 0.1)
        upper = _smooth((-shell[:, 1] - 11) / 21)
        periphery = _smooth((distance(groups.get("hockey_mask", center)) - 1) / 15)
        fringe = upper + periphery * _smooth((58 - shell[:, 1]) / 24)
        patch *= 1 - np.minimum(1, fringe) * (1 - _smooth((reliability - .11) / .7))
    return shell, patch, lift
