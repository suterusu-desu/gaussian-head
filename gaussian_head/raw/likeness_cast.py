"""Predict the moving cervical residual from sampled jaw and shoulder displacement."""

from __future__ import annotations

import numpy as np
import torch
from scipy.sparse import csr_matrix, vstack
from scipy.sparse.linalg import LinearOperator, cg
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .likeness_fit import Y, operator, weighted


def points(net):
    """Spread 42 samples across exterior jaw skin and nine along the dental arch."""
    V = net.A.r.V_rest
    skin = torch.as_tensor(net.A.r.G["skin_exterior"], device=V.device)
    x, y, z = V.T
    choices = torch.where(skin & (y > 54.0) & (y < 106.0) & (-z > 33.0) & ((x - 5.0).abs() < 56.0))[0]
    if len(choices) < 42 or len(net.arch) < 9:
        raise ValueError("Insufficient anatomical support for cervical calibration")
    keys = [choices[z[choices].argmin()]]
    d = V.new_full((len(choices),), 1.0e9)
    for _ in range(41):
        d = torch.minimum(d, ((V[choices] - V[keys[-1]]) ** 2).sum(1))
        keys.append(choices[d.argmax()])
    return torch.cat([torch.stack(keys), net.arch[:: max(1, len(net.arch) // 9)][:9]])


def atlas(ref, zone=0, spacing=3.0):

    x = ref["x"]
    w = ref["support"][:, zone].clip(0.0, 1.0)
    w *= np.clip(ref["opacity"].reshape(-1) * 16.0, 0.2, 1.0)
    k = spacing * np.unique(np.round(x[w > 0.04] / spacing), axis=0)
    if len(k) < 8:
        raise ValueError("Insufficient neck coverage")
    d, near = cKDTree(k).query(x, k=8, workers=2)
    r = d / (spacing * 0.61)
    g = np.exp(-0.5 * r * r)
    g *= w[:, None] / g.sum(1, keepdims=True).clip(1.0e-4)
    A = csr_matrix((g.astype("f").ravel(), near.ravel(), np.arange(0, g.size + 1, 8)), shape=(len(x), len(k)))
    A.eliminate_zeros()
    return A


def as_vectors(ref, f):
    key = np.searchsorted(ref["ids"], f["ids"])
    if (key >= len(ref["ids"])).any() or not np.array_equal(ref["ids"][key], f["ids"]):
        raise ValueError("Recovery IDs outside optical support")
    mat = np.zeros((len(ref["x"]), 2), "f")
    mat[key, 0] = f["anchor"] @ Y * 255.0
    mat[key, 1] = f["move"] @ Y * 255.0
    return mat


def _assembly(ref, material, paths):
    base = as_vectors(ref, material)
    radius = material["radius"]
    gate = atlas(ref)
    nd = gate.shape[1]
    rows = []
    images = []
    label = []
    for j, path in enumerate(paths):
        ids, alpha, n, b, d = operator(path, 0, 0.0)
        if not len(n):
            continue
        if (n == 0).any():
            raise ValueError("Empty cervical compositing ray")
        ptr = np.r_[0, np.cumsum(n, dtype="i")]
        mu = radius**2 / (radius**2 + d * d)
        pred = alpha * (mu * base[ids, 0] + (1.0 - mu) * base[ids, 1])
        x = b @ Y - np.add.reduceat(pred, ptr[:-1])
        B = csr_matrix((alpha, ids, ptr), shape=(len(n), len(ref["x"]))) @ gate
        B.data[B.data < 0.001] = 0.0
        B.eliminate_zeros()
        rows.append(B)
        images.append(j)
        label.append(x)
    if not rows:
        raise ValueError("No moving neck observations")
    blocks = [
        csr_matrix((B.data, B.indices + j * nd, B.indptr), shape=(B.shape[0], len(rows) * nd))
        for j, B in enumerate(rows)
    ]
    return gate, vstack(blocks, format="csr"), np.concatenate(label), np.array(images)


def pose(jawkey, rest, jaw, torso):
    dv = 2.3 * len(jawkey) ** 0.5
    unit = np.array([13.0, 12.0, 11.0, 12.0, 12.0, 12.0], "f") * 0.28
    feat = np.column_stack([jaw.reshape(len(jaw), -1) / dv, torso / unit]).astype("f")
    # A Gaussian kernel in physical pose space with neutral projected out.
    _, _, vt = np.linalg.svd(feat - feat.mean(0), full_matrices=False)
    U = vt[:20]
    latent = feat @ U.T
    close = np.sum(latent**2, axis=1)
    picks = []
    for _ in range(min(84, len(latent))):
        s = close.argmax()
        if close[s] < 0.01:
            break
        picks.append(s)
        close = np.minimum(close, np.sum((latent - latent[s]) ** 2, axis=1))
    if not picks:
        raise ValueError("No measurable jaw or torso displacement")
    gp = latent[picks]

    def kernel(a, b):
        return np.exp(-0.5 * cdist(a, b, "sqeuclidean")) - np.exp(
            -0.5 * ((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :])
        )

    val, Uo = np.linalg.eigh(kernel(gp, gp))
    s = val > 1.0e-5
    W = Uo[:, s] / val[s] ** 0.5
    L = kernel(latent, gp) @ W
    amplitude = 1.0 - np.exp(-2.0 * np.sum(latent**2, axis=1))
    L *= amplitude[:, None]
    _, _, basis = np.linalg.svd(L, full_matrices=False)
    proj = basis[:80].T
    extra = {
        "jawkey": jawkey,
        "rest": rest,
        "unit": unit,
        "dv": np.float32(dv),
        "U": U,
        "gp": gp,
        "M": (W @ proj).astype("f"),
    }
    return (L @ proj).astype("f"), extra


def _solve(A, y, H, k):
    n = len(H)

    def fwd(x):
        return A @ (H @ x.reshape(-1, k)).ravel()

    def bwd(t):
        return (H.T @ ((A.T @ t).reshape(n, k))).ravel()

    wt = weighted(y, 6.0, 2.0)
    w = wt(np.ones(len(y), "f"))
    diagonal = np.asarray(A.power(2).T @ w).reshape(n, k)
    cover = np.asarray(A.T @ w).reshape(n, k).sum(0)
    reg = 0.42 * (1.0 + 0.001 * cover)
    inv = 1.0 / ((H * H).T @ diagonal * 1.72 + reg)

    def system(x):
        return bwd(wt(fwd(x))) + (x.reshape(-1, k) * reg).ravel()

    rhs = bwd(wt(y))
    lhs = LinearOperator((len(rhs),) * 2, matvec=system, dtype="f")
    pre = LinearOperator(lhs.shape, matvec=lambda x: x * inv.ravel(), dtype="f")
    x, status = cg(lhs, rhs, M=pre, rtol=0.0003, maxiter=32)
    if status < 0 or not np.isfinite(x).all():
        raise ValueError("Unstable neck cast solve")
    return x.reshape(-1, k)


def fit(ref, material, moving, jawkey, rest, jaw, torso):
    gate, A, y, images = _assembly(ref, material, moving)
    H, extra = pose(jawkey, rest, jaw[images], torso[images])
    mode = _solve(A, y, H, gate.shape[1])
    mask = gate.sum(axis=1).A1 > 0.002
    B = gate[mask].tocoo()
    near = np.zeros((int(mask.sum()), 8), "i")
    wt = np.zeros_like(near, dtype="f")
    idx = np.arange(len(B.data)) - np.repeat(gate[mask].indptr[:-1], np.bincount(B.row))
    near[B.row, idx] = B.col
    wt[B.row, idx] = B.data
    if not np.allclose((wt * mode[0][near]).sum(1), (gate @ mode[0])[mask], atol=2.0e-5):
        raise ValueError("Cervical atlas packing failed")
    return dict(**extra, mode=mode, near=near, weight=wt, ids=ref["ids"][mask], gain=np.float32(0.65))
