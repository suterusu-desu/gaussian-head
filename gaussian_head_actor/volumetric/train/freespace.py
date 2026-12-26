"""GNM head surface attachment + delegation of generic free-space 3DGS to `gaussian_capture.freespace`."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import sys as _sys
import types as _types

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import gaussian_capture.freespace as _gc_freespace
from gaussian_capture.freespace import (
    FeatureLoss,
    PLAIN,
    PhotographicBacking,
    Refinement,
    ViewGate,
    _draw_freespace,
    _mesh_frames,
    _unit,
    ensure_gsplat,
    make_optimizer,
    random_backdrop,
    snap_to_triangles,
    train_freespace_3dgs,
    upgrade_freespace_sh3,
    usable_points,
)


def attach_to_gnm_mesh(
    x: np.ndarray,
    V: np.ndarray,
    F_idx: np.ndarray,
    vertex_groups: dict[str, np.ndarray],
    workers: int = 5,
) -> dict[str, np.ndarray]:
    """Attach free-space 3D Gaussians one-to-one to the GNM mesh with eye/lip cross-seam isolation."""
    N = len(x)
    surf = (
        vertex_groups["skin_exterior"][F_idx].all(1)
        | vertex_groups["eye_sockets"][F_idx].all(1)
        | vertex_groups["eye_exteriors"][F_idx].all(1)
    )
    tri = V[F_idx]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=-1)
    valid = np.flatnonzero(surf & (area > 0.001))
    tree = cKDTree(tri[valid].mean(1))

    def closest(pts: np.ndarray):
        candidates = valid[tree.query(pts, 24)[1]]
        distances, bary = snap_to_triangles(pts, V, F_idx, candidates)
        j = np.argsort(distances, axis=1)[:, :4]
        n = np.arange(len(pts))[:, None]
        return candidates[n, j], bary[n, j], distances[n, j]

    with ThreadPoolExecutor(workers) as pool:
        sets = list(pool.map(closest, np.array_split(x, min(120, max(1, N)))))
    face, bary, d = [np.concatenate(k) for k in zip(*sets)]
    f = F_idx[face]
    base = (V[f] * bary[:, :, :, None]).sum(2)
    R = _mesh_frames(tri)
    offset = x[:, None] - base
    local = np.einsum("nkji,nkj->nki", R[face], offset)
    error = np.linalg.norm((base + np.einsum("nkij,nkj->nki", R[face], local)) - x[:, None], axis=-1)
    eye = vertex_groups["eye_exteriors"][f].all(2)
    upper = vertex_groups["upper_lip"][f].any(2)
    lower = vertex_groups["lower_lip"][f].any(2)
    same = (eye == eye[:, :1]) & ~(upper & lower[:, :1]) & ~(lower & upper[:, :1])
    same[:, 0] = True
    weight = same * np.exp(-0.5 * (d**2 - d[:, :1] ** 2) / 3.6**2)
    weight = (weight / weight.sum(1, keepdims=True)).astype(np.float32)
    assert np.isfinite(local).all() and error.max() < 0.001 and (bary > -0.0001).all()
    return dict(
        ids=np.arange(N, dtype=np.int32),
        face=face,
        bary=bary.astype(np.float32),
        local=local.astype(np.float32),
        weight=weight,
        distance=d[:, 0].astype(np.float32),
        eye=eye[:, 0],
    )


def skin_volume_mask(x: np.ndarray) -> np.ndarray:
    """Anatomical skin interior mask excluding posterior hair mass and ears."""
    a, y, z = x.T
    h = np.abs(a - 4.0)
    return (
        ((z < -32) & (y > -53) & (h < 71))
        | ((y > 32) & (z < -15) & (h < 73))
        | ((y > 59) & (z < 22) & (h < 71))
        | ((y > 95) & (z < 40) & (h < 90))
    )


def _cervical_share(weights, triangles, face, bary):
    """Share of optical depth represented by the photographed neck volume.

    The lower rim of the GNM template can extend well beyond the captured
    bust. Skinning weight follows this subject's jaw and lateral neck. Use
    the same continuous coordinate on the chart and the projected free field.
    """
    w = (weights[triangles[face]] * bary).sum(axis=1)
    t = ((w - 0.42) / 0.28).clip(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _share_opacity(opacity, share):
    """Factor transmittance so overlapping copies do not double extinction."""
    t = -np.expm1(share * np.log1p(-np.minimum(opacity, 1.0 - 1.e-7)))
    return np.where(share >= 1.0, opacity, t).astype(opacity.dtype)


def separate_hair_ears_and_resample_skin(
    static_cloud: dict[str, np.ndarray],
    F_idx: np.ndarray,
    vertex_groups: dict[str, np.ndarray],
    eye_rim_verts: np.ndarray,
    lip_rim_verts: np.ndarray,
    neutral_W: np.ndarray,
    neutral_K: np.ndarray,
    neutral_images: np.ndarray,
    seed: int = 1001,
    *,
    neck_weights: np.ndarray | None = None,
    skin_observations: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Preserve free volumetric hair wisps and ears while fitting & resampling smooth skin surfels."""
    rng = np.random.default_rng(seed)
    fp = lambda arr: np.asarray(arr, dtype=np.float32)

    def smooth(v: np.ndarray) -> np.ndarray:
        t = v.clip(0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    x, q, s, o, c, H, kd, f, w, v = [
        static_cloud[i].copy() for i in ("x", "q", "s", "o", "c", "H", "kind", "face", "bary", "rest")
    ]
    n_v = len(v)
    i_idx, j_idx = F_idx.flatten(), F_idx[:, [1, 2, 0]].flatten()
    A_sp = coo_matrix((np.ones(len(i_idx)), (i_idx, j_idx)), shape=(n_v, n_v)).tocsr()
    A_sp = (A_sp + A_sp.T).sign()
    A_sp = diags(1.0 / np.maximum(1.0, A_sp.sum(1).A1)) @ A_sp

    def normals(verts: np.ndarray):
        a, b, cv = verts[F_idx].transpose(1, 0, 2)
        cr = np.cross(b - a, cv - a)
        norm = np.linalg.norm(cr, axis=1)
        acc = np.zeros_like(verts)
        for col in F_idx.T:
            np.add.at(acc, col, cr)
        return _unit(acc), norm / 2.0

    def blend(verts: np.ndarray, fi: np.ndarray, bw: np.ndarray) -> np.ndarray:
        return (verts[F_idx[fi]] * bw[:, :, None]).sum(1)

    def quat_from_norm(norm: np.ndarray) -> np.ndarray:
        ax = _unit(np.cross([0.0, 1.0, 0.001], norm))
        ay = np.cross(norm, ax)
        return Rotation.from_matrix(np.stack([ax, ay, norm], -1)).as_quat()[:, [3, 0, 1, 2]].astype(np.float32)

    ext = vertex_groups["skin_exterior"]
    de = cKDTree(v[eye_rim_verts]).query(v)[0]
    dl = cKDTree(v[lip_rim_verts]).query(v)[0]
    n, _ = normals(v)
    h = np.abs(x[:, 0] - 4.0)
    z = x[:, 2]
    y = x[:, 1]
    ear = vertex_groups["ears"][F_idx[f]].any(1)

    root = blend(v, f, w)
    normal = _unit(blend(n, f, w))
    signed = ((x - root) * normal).sum(1)
    hair = ((y < -19) | ((h > 51) & (y < 50)) | ((h > 53) & (z > -16)) | (z > 2)) & (
        ((signed > 5.5) & (c[:, 0] < 0.44)) | ((c[:, 0] < 0.125) & (signed > 1.8))
    )
    keep = (kd == 0) & (~skin_volume_mask(x) | hair | ear)

    reliable = (kd == 0) & (~keep) & (np.abs(signed) < 7.0) & (c[:, 0] > 0.235) & (c[:, 0] > c[:, 2] + 0.02)

    def accumulate(arr: np.ndarray) -> np.ndarray:
        return np.bincount(F_idx[f[reliable]].ravel(), (arr[reliable, None] * w[reliable]).ravel(), minlength=n_v)

    disp = np.zeros(n_v)
    for _ in range(4):
        residual = signed - (disp[F_idx[f]] * w).sum(1)
        weight = (0.1 + o) ** 0.7 / (1.0 + (residual / 2.0) ** 2)
        num, den = accumulate(signed * weight), accumulate(weight)
        for _ in range(4):
            num, den = A_sp @ num, A_sp @ den
        disp = num / (den + 0.052)
    disp = disp.clip(-3.6, 4.0) * smooth((de - 2.0) / 7.0) * smooth((dl - 2.0) / 7.0) * ext
    if skin_observations is not None:
        from ...raw.surface_transfer import supported_displacement

        shift = supported_displacement(v, F_idx, vertex_groups, n, disp, skin_observations)
    else:
        shift = n * disp[:, None]
    v = fp(v + shift)

    n, area = normals(v)
    center = v[F_idx].mean(1)
    eye_d = de[F_idx].mean(1)
    lip_d = dl[F_idx].mean(1)
    active = ext[F_idx].all(1) & (~vertex_groups["ears"][F_idx].any(1)) & skin_volume_mask(center)
    density = np.where((center[:, 2] < -50) & (center[:, 1] > -32), 4.8, 1.58)
    density *= np.where((eye_d < 4.8) | (lip_d < 5.7), 0.24, 1.0)
    counts = (area * density * active + rng.random(len(F_idx))).astype(int)
    ids = np.repeat(np.arange(len(F_idx)), counts)
    off = np.arange(len(ids)) - np.repeat(counts.cumsum() - counts, counts)
    u = np.sqrt((off + 0.5) / counts[ids])
    vv = (off * 0.61803398875 + rng.random(len(counts))[ids]) % 1.0
    bary = fp(np.stack([1.0 - u, u * (1.0 - vv), u * vv], 1))

    p = blend(v, ids, bary)
    N_n = _unit(blend(n, ids, bary))
    radii = 0.94 / np.sqrt(density[ids])
    radii = np.where((eye_d[ids] < 5.7) | (lip_d[ids] < 6.7), 0.30, radii)
    size = np.stack([radii, radii, np.full_like(radii, 0.078)], 1).astype(np.float32)

    col = np.zeros_like(p)
    sumw = np.zeros((len(p), 1))
    res = neutral_images.shape[1]
    view_ids = [j for j in (0, 41, 53, 66, 77, 91, 177, 192, 204, 216, 227, 350) if j < len(neutral_W)]
    for j in view_ids:
        Wj, Kj = neutral_W[j], neutral_K[j]
        pc = p @ Wj[:3, :3].T + Wj[:3, 3]
        uv = (pc @ Kj.T)[:, :2] / np.maximum(pc[:, 2:3], 1.0)
        a_im = neutral_images[j][uv[:, 1].round().astype(int).clip(0, res - 1), uv[:, 0].round().astype(int).clip(0, res - 1)] / 255.0
        facing = (N_n @ (-Wj[2, :3])).clip(0.0, 1.0)
        wt = (facing**6 + 0.002) * np.where((a_im[:, 0] - a_im[:, 2] > 0.044) & (a_im[:, 0] > 0.26), 1.0, 0.03)
        wt *= np.where((j == 0) & (np.abs(p[:, 0] - 4.0) < 46.0), 3.0, 1.0)
        col += a_im * wt[:, None]
        sumw += wt[:, None]
    col = (col / np.maximum(sumw, 1e-8)).astype(np.float32)
    bad = (col[:, 0] < 0.235) & (p[:, 1] > 36) & (p[:, 2] > -70)
    col[bad] = [0.56, 0.36, 0.29]
    op = np.where((eye_d[ids] < 5.2) | (lip_d[ids] < 6.2), 0.098, 0.81).astype(np.float32)

    a_idx = np.where(np.isin(kd, [1, 2]))[0]
    if len(a_idx):
        anchor = blend(v, f[a_idx], w[a_idx])
        m_n = _unit(blend(n, f[a_idx], w[a_idx]))
        diff = x[a_idx] - anchor
        depth = (diff * m_n).sum(1, keepdims=True)
        shift = diff - depth * m_n
        shift *= np.minimum(1.0, 0.38 / np.maximum(1e-5, np.linalg.norm(shift, axis=1, keepdims=True)))
        x[a_idx] = anchor + shift + m_n * np.clip(depth, -0.18, 0.18)
        q[a_idx] = quat_from_norm(m_n)
        s[a_idx, :2] = s[a_idx, :2].clip(0.14, 0.56)
        s[a_idx, 2] = 0.065

    for material in (1, 2, 5, 6, 7, 8):
        ii = np.flatnonzero(kd == material)
        if not len(ii):
            continue
        k_nn = min(24, len(ii))
        dist, near = cKDTree(x[ii]).query(x[ii], k_nn)
        if k_nn == 1:
            dist, near = dist[:, None], near[:, None]
        ww = np.exp(-0.5 * (dist / np.maximum(0.25, dist[:, -1:] * 0.57)) ** 2)
        ww /= ww.sum(1, keepdims=True)
        base = (c[ii[near]] * ww[:, :, None]).sum(1)
        if material in (1, 2):
            reference = col[cKDTree(p).query(x[ii])[1]]
            base = base * 0.68 + 0.32 * reference
            if material == 1:
                base = 0.62 * base + 0.38 * np.array([0.665, 0.452, 0.376])
                o[ii] = np.clip(0.4 * o[ii] + 0.415, 0.3, 0.80)
            else:
                o[ii] = np.clip(0.68 * o[ii] + 0.22, 0.2, 0.72)
            s[ii, :2] = s[ii, :2].clip(0.214, 0.50)
        c[ii] = (0.09 * c[ii] + 0.91 * base).clip(0.005, 0.965)
        H[ii] *= 0.15 if material in (1, 2, 5) else 0.37

    if neck_weights is not None:
        weights = np.asarray(neck_weights, dtype=np.float32)
        if (weights.shape != (n_v,) or not np.isfinite(weights).all() or
                weights.min() < -1.e-4 or weights.max() > 1.0001):
            raise ValueError("Expected one finite neck weight per GNM vertex")
        # Keep the original anisotropic Gaussians with their measured SH,
        # including the underside. Never grow opaque template skin below it.
        free = _cervical_share(weights, F_idx, f, w)
        extra = (kd == 0) & ~keep & (free > 0)
        o[extra] = _share_opacity(o[extra], free[extra])
        keep |= extra & (o > 1.e-4)
        chart = 1.0 - _cervical_share(weights, F_idx, ids, bary)
        op = _share_opacity(op, chart)
        live = op > 1.e-4
        p, N_n, size, op, col, ids, bary = (v[live] for v in (p, N_n, size, op, col, ids, bary))

    src = np.r_[a_idx, np.flatnonzero((kd >= 3) & (kd <= 8)), np.flatnonzero(keep)]
    tag = np.r_[np.zeros(len(p), "i4"), kd[src]]
    arrays = {"x": x, "q": q, "s": s, "o": o, "c": c, "H": H, "bary": w}
    output = {
        k: fp(np.concatenate([value, arrays[k][src]]))
        for k, value in zip(
            ("x", "q", "s", "o", "c", "H", "bary"),
            (p, quat_from_norm(N_n), size, op, col, np.zeros((len(p), 15, 3), "f4"), bary),
        )
    }
    output.update(
        face=np.r_[ids, f[src]].astype("i4"),
        kind=tag,
        rest=v,
        count=np.int64(len(p) + len(src) - int(keep.sum())),
        skin=np.int64(len(p) + len(a_idx)),
    )
    if "pca" in static_cloud:
        output["pca"] = static_cloud["pca"]
    return output


class _FreespaceModule(_types.ModuleType):
    def __getattr__(self, name):
        return getattr(_gc_freespace, name)

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if hasattr(_gc_freespace, name):
            setattr(_gc_freespace, name, value)

    def __delattr__(self, name):
        super().__delattr__(name)
        if hasattr(_gc_freespace, name):
            delattr(_gc_freespace, name)


_sys.modules[__name__].__class__ = _FreespaceModule
