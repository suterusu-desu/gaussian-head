"""Solve paired full-resolution color and slope residuals on moving skin Gaussians."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg

Y = np.array([0.299, 0.587, 0.114], dtype="f")
RADIUS = 0.82
NEUTRAL_LIMIT = 0.0035
MOVING_LIMIT = 0.004


def pack(idx, alpha, d, count, region):
    """Omit only entries every downstream operator discards.

    Cervical motion uses the full ray. Its weaker contributions must remain
    available even though the skin material solve alone could drop them.
    """
    dynamic = d is not None
    if dynamic:
        is_cheek = np.repeat(np.repeat(region, 2), count)
        keep = alpha >= is_cheek * np.float32(MOVING_LIMIT)
    else:
        keep = alpha >= NEUTRAL_LIMIT
    ptr = np.r_[0, np.cumsum(count, dtype="i")]
    offset = np.r_[0, np.cumsum(keep, dtype="i")][ptr]
    data = {
        "region": region,
        "count": np.diff(offset).astype("u2"),
        "idx": idx[keep].astype("i4"),
        "alpha": alpha[keep],
    }
    if dynamic:
        data["d"] = d[keep].astype("f2")
    return data


def operator(path, zone, limit):
    """Thin a packed trace while preserving ray order and both samples of every pair."""
    with np.load(path, allow_pickle=False) as z:
        use = np.repeat(z["region"] == zone, 2)
        d = z["count"].astype("i")
        a = z["alpha"]
        ids = z["idx"]
        if len(d) != len(use) or d.sum() != len(ids):
            raise ValueError("Incomplete skin trace")
        flag = np.repeat(use, d) & (a >= limit)
        indptr = np.r_[0, np.cumsum(d, dtype="i")]
        ct = np.r_[0, np.cumsum(flag, dtype="i")][indptr]
        counts = np.diff(ct)[use]
        dist = z["d"][flag].astype("f") if "d" in z else None
        return ids[flag], a[flag], counts, (z["truth"][use] - z["signal"][use]) * 255.0, dist


def _matrix(a, ids, n, width):
    ptr = np.r_[0, np.cumsum(n, dtype="i")]
    return csr_matrix((a, ids, ptr), shape=(len(n), width), dtype="f")


def system(ref, zone, paths, base=None):
    """Collect one zone at a time. The moving solve subtracts neutral response first."""
    diag = ref["support"][:, zone].clip(0.0, 1.0)
    diag *= np.clip(ref["opacity"].reshape(-1) * 12.0, 0.18, 1.0)
    arrays = [[] for _ in range(4)]
    limit = NEUTRAL_LIMIT if base is None else MOVING_LIMIT
    for path in paths:
        ids, a, n, b, d = operator(path, zone, limit)
        if len(n) == 0:
            continue
        if base is not None:
            mu = RADIUS**2 / (d * d + RADIUS**2)
            b -= _matrix(a * mu, ids, n, len(diag)) @ base
            a *= 1.0 - mu
        a *= diag[ids]
        for terms, q in zip(arrays, (ids, a, n, b), strict=True):
            terms.append(q)
    if not arrays[0]:
        raise ValueError("No visible paired observations for skin zone " + str(zone))
    # Release chunks once each column is assembled. A full capture can have
    # tens of millions of contributing Gaussian/ray intersections.
    ids, a, n, b = [np.concatenate(arrays.pop(0)) for _ in range(4)]
    matrix = _matrix(a, ids, n, len(diag))
    matrix.eliminate_zeros()
    if not matrix.nnz:
        raise ValueError("No visible skin contributions")
    return matrix, b, diag


def weighted(y, scale, grad):
    body = (1.0 + (y / scale) ** 2) ** (-0.5)
    slope = y[::2] - y[1::2]
    wb = grad * (1.0 + (slope / (scale * 0.5)) ** 2) ** (-0.5)

    def apply(u):
        v = body * u
        term = wb * (u[::2] - u[1::2])
        v[::2] += term
        v[1::2] -= term
        return v

    return apply


def solve(data, scale=5.0, grad=1.4, ridge=0.12, rel=0.018, loops=25, color=False):
    A, t, diag = data
    y = t @ Y
    weight = weighted(y, scale, grad)
    coverage = A.T @ np.ones(len(y), "f")
    penalty = ridge + rel * coverage * 0.10
    d = np.bincount(A.indices, A.data * A.data, minlength=len(diag)).astype("f")
    inv = 1.0 / (d * (1.0 + 0.6 * grad) + penalty)
    n = len(diag)
    B = LinearOperator((n, n), matvec=lambda p: A.T @ weight(A @ p) + penalty * p, dtype="f")
    D = LinearOperator((n, n), matvec=lambda p: p * inv, dtype="f")

    def pcg(v):
        rhs = A.T @ weight(v)
        x, status = cg(B, rhs, M=D, rtol=0.0007, maxiter=loops)
        if status < 0 or not np.isfinite(x).all():
            raise ValueError("Unstable skin recovery solve")
        return x

    x = pcg(y)
    x = 34.0 * np.tanh(x / 34.0)
    out = np.tile(x[:, None], (1, 3))
    if color:
        # Two low-amplitude opponent channels; leave Y signal invariant.
        for j in [0, 2]:
            v = pcg(t[:, j] - y)
            delta = 11.0 * np.tanh(v / 11.0)
            out[:, j] += delta
            out[:, 1] -= delta * (Y[j] / Y[1])
    return out * diag[:, None]


def _infer(ref, zone, neutral, moving):
    root = solve(system(ref, zone, neutral), scale=5.0, grad=1.6, ridge=0.06, loops=24, color=True)
    y = (root @ Y)[:, None]
    root = (1.12 if zone == 0 else 1.02) * y + 0.65 * (root - y)
    shift = solve(
        system(ref, zone, moving, root), scale=5.0, grad=2.4, ridge=0.39 if zone == 0 else 0.64, loops=20
    )
    return root, shift * (0.68 if zone == 0 else 0.47)


def fit(ref, neutral, moving):
    n0, m0 = _infer(ref, 0, neutral, moving)
    n1, m1 = _infer(ref, 1, neutral, moving)
    # Continuous partition at the small overlap between mandible and neck.
    w = ref["support"]
    p = w / np.maximum(w.sum(1, keepdims=True), 1.0e-8)
    root = n0 * p[:, :1] + n1 * p[:, 1:]
    shift = m0 * p[:, :1] + m1 * p[:, 1:]
    sel = np.maximum(abs(root).max(1), abs(shift).max(1)) > 0.15
    if not sel.any():
        raise ValueError("No repeatable skin signal in the training captures")
    return {
        "ids": ref["ids"][sel],
        "center": ref["x"][sel],
        "anchor": root[sel] / 255.0,
        "move": shift[sel] / 255.0,
        "radius": np.float32(RADIUS),
    }
