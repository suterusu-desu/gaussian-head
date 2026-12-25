# SPDX-License-Identifier: MIT
"""Neutral GNM v4 head fitter from calibrated cameras, landmarks, splat surface, and silhouettes.

Fits GNM identity/expression + 7-DOF similarity directly to multi-view 2D landmarks,
thinned 3DGS skin surface points, bare-skin profile contours, and hair-silhouette
skull headroom, followed by Laplacian-regularized normal skin refinement.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro

from .surface import normals


def project_points(
    points: np.ndarray, extrinsic: np.ndarray, intrinsic: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points to image pixels (uv) and camera-space coordinates."""
    cam = points @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    uv = cam[..., :2] / cam[..., 2:] * np.array([intrinsic[0, 0], intrinsic[1, 1]]) + intrinsic[:2, 2]
    return uv, cam


def triangulate_landmarks(
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    view_indices: Sequence[int],
    xy: np.ndarray,
    sigma: np.ndarray,
) -> np.ndarray:
    """Weighted multi-view linear ray triangulation for (V, L, 2) landmarks."""
    w_all = np.asarray(extrinsics, dtype=np.float64)
    k_all = np.asarray(intrinsics, dtype=np.float64)
    idx = np.asarray(view_indices, dtype=np.int64)
    xy_arr = np.asarray(xy, dtype=np.float64)
    sig_arr = np.asarray(sigma, dtype=np.float64)
    n_views, n_lm = xy_arr.shape[:2]
    if len(idx) != n_views or sig_arr.shape != (n_views, n_lm):
        raise ValueError("Inconsistent landmark view/coordinate/sigma shapes")

    out = np.zeros((n_lm, 3), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for j in range(n_lm):
        a_mat = np.zeros((3, 3), dtype=np.float64)
        rhs = np.zeros(3, dtype=np.float64)
        for v in range(n_views):
            w = w_all[idx[v]]
            k = k_all[idx[v]]
            origin = -w[:3, :3].T @ w[:3, 3]
            d = (
                np.array(
                    [
                        (xy_arr[v, j, 0] - k[0, 2]) / k[0, 0],
                        (xy_arr[v, j, 1] - k[1, 2]) / k[1, 1],
                        1.0,
                    ],
                    dtype=np.float64,
                )
                @ w[:3, :3]
            )
            d /= np.linalg.norm(d)
            m_mat = (eye3 - np.outer(d, d)) / (1.0 + sig_arr[v, j] ** 2)
            a_mat += m_mat
            rhs += m_mat @ origin
        out[j] = np.linalg.solve(a_mat, rhs)
    return out


def fit_similarity(
    src: np.ndarray, dst: np.ndarray, mask: np.ndarray | None = None
) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit proper Umeyama similarity (scale, R, t) such that scale * src @ R.T + t ~= dst."""
    p = np.asarray(src, dtype=np.float64)
    q = np.asarray(dst, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        p = p[m]
        q = q[m]
    if len(p) < 3 or p.shape != q.shape:
        raise ValueError("Need at least 3 corresponding 3D points for similarity fit")
    a = p - p.mean(axis=0)
    b = q - q.mean(axis=0)
    denom = float((a * a).sum())
    if denom <= 1e-12:
        raise ValueError("Degenerate source points for similarity fit")
    u, s, vt = np.linalg.svd(a.T @ b)
    det_sign = float(np.sign(np.linalg.det(vt.T @ u.T))) or 1.0
    d_mat = np.diag([1.0, 1.0, det_sign])
    rot = vt.T @ d_mat @ u.T
    scale = float((s * np.diag(d_mat)).sum() / denom)
    trans = q.mean(axis=0) - scale * (rot @ p.mean(axis=0))
    return scale, rot, trans


def thin_skin_cloud(
    points: np.ndarray,
    normals_arr: np.ndarray,
    *,
    subsample: int = 200000,
    query_count: int = 45000,
    k: int = 40,
    radius: float = 2.4,
    sigma: float = 1.2,
    min_normal_dot: float = 0.6,
    min_neighbors: int = 12,
    seed: int = 0,
    workers: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Thin and locally normal-project a noisy skin surface point cloud."""
    p = np.asarray(points, dtype=np.float64)
    n = np.asarray(normals_arr, dtype=np.float64)
    if p.shape != n.shape or p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("Expected matching (N, 3) points and normals")
    rng = np.random.default_rng(seed)
    n_sub = min(int(subsample), len(p))
    if n_sub < len(p):
        idx = rng.choice(len(p), n_sub, replace=False)
        p, n = p[idx], n[idx]
    tree = cKDTree(p)
    n_query = min(int(query_count), len(p))
    sel = rng.choice(len(p), n_query, replace=False) if n_query < len(p) else np.arange(len(p))
    k_eff = min(int(k), len(p))
    dist, nbr = tree.query(p[sel], k_eff, distance_upper_bound=radius, workers=workers)
    if dist.ndim == 1:
        dist, nbr = dist[:, None], nbr[:, None]
    ok = nbr < len(p)
    jj = np.clip(nbr, 0, len(p) - 1)
    w = (ok * np.exp(-((np.where(ok, dist, 9.0 * sigma) / sigma) ** 2)))[..., None]
    nn = (n[jj] * w).sum(axis=1)
    nn /= np.linalg.norm(nn, axis=1, keepdims=True).clip(1e-9)
    same = ((n[jj] * nn[:, None, :]).sum(axis=2) > min_normal_dot)[..., None] * w
    offset = ((p[jj] - p[sel][:, None, :]) * nn[:, None, :]).sum(axis=2) * same[..., 0]
    mean_off = offset.sum(axis=1) / same[..., 0].sum(axis=1).clip(1e-9)
    good = ok.sum(axis=1) > min(min_neighbors, k_eff - 1)
    return p[sel][good] + nn[good] * mean_off[good, None], nn[good]


def extract_skin_silhouettes(
    rgb_frames: np.ndarray,
    mattes: np.ndarray,
    view_indices: Sequence[int],
    *,
    bg_patch: int = 30,
    diff_thresh: int = 26,
    matte_thresh: int = 150,
) -> list[np.ndarray]:
    """Build foreground binary silhouettes (head + hair) for skull headroom checks."""
    out: list[np.ndarray] = []
    k_open = np.ones((5, 5), dtype=np.uint8)
    k_close = np.ones((7, 7), dtype=np.uint8)
    for i in view_indices:
        img = np.asarray(rgb_frames[i]).astype(np.int32)
        bg = np.median(img[:bg_patch, :bg_patch], axis=(0, 1))
        mt = np.asarray(mattes[i])
        mask = ((np.abs(img - bg).max(axis=2) > diff_thresh) & (mt > -1)) | (mt > matte_thresh)
        opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k_open)
        out.append(cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k_close))
    return out


def extract_profile_outlines(
    rgb_frames: np.ndarray,
    mattes: np.ndarray,
    extrinsics: np.ndarray,
    view_indices: Sequence[int],
    *,
    min_yaw: float = 28.0,
    max_yaw: float = 112.0,
    bg_patch: int = 30,
    diff_scale: float = 60.0,
    matte_max: int = 20,
    min_pixels: int = 25,
) -> list[tuple[int, cKDTree, np.ndarray, np.ndarray]]:
    """Extract bare-skin profile outline pixels and outward 2D normals against the backdrop."""
    w_all = np.asarray(extrinsics, dtype=np.float64)
    yaw = np.degrees(np.arctan2(w_all[:, 2, 0], w_all[:, 2, 2]))
    k_dil = np.ones((9, 9), dtype=np.uint8)
    outlines: list[tuple[int, cKDTree, np.ndarray, np.ndarray]] = []
    for i in view_indices:
        if abs(yaw[i]) < min_yaw or abs(yaw[i]) > max_yaw:
            continue
        img = np.asarray(rgb_frames[i], dtype=np.float32)
        bg = np.median(img[:bg_patch, :bg_patch], axis=(0, 1))
        soft = cv2.GaussianBlur((np.abs(img - bg).max(axis=2) / diff_scale).clip(0.0, 1.0), (0, 0), 1.0)
        hair = cv2.dilate(np.asarray(mattes[i], dtype=np.uint8), k_dil)
        gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1)
        contours, _ = cv2.findContours((soft > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        pts = np.concatenate(contours, axis=0)[:, 0]
        nrm = -np.stack((gx[pts[:, 1], pts[:, 0]], gy[pts[:, 1], pts[:, 0]]), axis=1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-6)
        keep = hair[pts[:, 1], pts[:, 0]] < matte_max
        if int(keep.sum()) > min_pixels:
            px = pts[keep].astype(np.float64) + 0.5
            outlines.append((int(i), cKDTree(px), px, nrm[keep].astype(np.float64)))
    return outlines


def compute_headroom(
    points: np.ndarray,
    normals_arr: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    view_indices: Sequence[int],
    silhouettes: Sequence[np.ndarray],
    *,
    max_mm: float = 70.0,
    step_mm: float = 2.0,
    max_outside_views: int = 1,
) -> np.ndarray:
    """Measure outward distance in mm from each vertex before exiting photographed silhouettes."""
    if not silhouettes:
        return np.zeros(len(points), dtype=np.float64)
    h_px, w_px = silhouettes[0].shape[:2]

    def inside(x_pts: np.ndarray) -> np.ndarray:
        outside = np.zeros(len(x_pts), dtype=np.int32)
        for v_idx, sil in zip(view_indices, silhouettes, strict=True):
            q = np.round(project_points(x_pts, extrinsics[v_idx], intrinsics[v_idx])[0] - 0.5).astype(
                np.int64
            )
            in_bounds = (q[:, 0] >= 0) & (q[:, 0] < w_px) & (q[:, 1] >= 0) & (q[:, 1] < h_px)
            hit = np.where(
                in_bounds,
                sil[np.clip(q[:, 1], 0, h_px - 1), np.clip(q[:, 0], 0, w_px - 1)] > 0,
                True,
            )
            outside += (~hit).astype(np.int32)
        return outside <= max_outside_views

    dist = np.zeros(len(points), dtype=np.float64)
    live = np.ones(len(points), dtype=bool)
    steps = np.arange(0.0, max_mm, step_mm)
    for s in steps:
        active = np.flatnonzero(live)
        if not len(active):
            break
        still_in = active[inside(points[active] + normals_arr[active] * s)]
        live[:] = False
        live[still_in] = True
        dist[still_in] = s + 0.5 * step_mm
    return dist


def solve_laplacian_normal_correction(
    vertices: np.ndarray,
    triangles: np.ndarray,
    skin_mask: np.ndarray,
    skin_points: np.ndarray,
    skin_normals: np.ndarray,
    *,
    exclude_mask: np.ndarray | None = None,
    lower_weight_mask: np.ndarray | None = None,
    fixed_mask: np.ndarray | None = None,
    outlines: Sequence[tuple[int, cKDTree, np.ndarray, np.ndarray]] | None = None,
    extrinsics: np.ndarray | None = None,
    intrinsics: np.ndarray | None = None,
    residual_weight: float = 0.25,
    laplacian_weight: float = 18.0,
    ridge: float = 4e-3,
    max_dist: float = 5.0,
    min_normal_dot: float = 0.6,
    max_lateral: float = 2.5,
    clip_mm: float = 4.0,
    outline_clip_mm: float = 5.0,
    workers: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve a smooth Laplacian-regularized normal skin displacement field."""
    x = np.asarray(vertices, dtype=np.float64)
    tri = np.asarray(triangles, dtype=np.int32)
    skin = np.asarray(skin_mask, dtype=bool)
    c_pts = np.asarray(skin_points, dtype=np.float64)
    c_nrm = np.asarray(skin_normals, dtype=np.float64)
    n_verts = len(x)
    nrm = normals(x, tri)

    tree = cKDTree(c_pts)
    k_q = min(3, len(c_pts))
    dist, nbr = tree.query(x, k_q, workers=workers)
    if dist.ndim == 1:
        dist, nbr = dist[:, None], nbr[:, None]
    rr = ((c_pts[nbr] - x[:, None, :]) * nrm[:, None, :]).sum(axis=2).mean(axis=1)
    ok = skin & (dist[:, 0] < max_dist) & ((nrm * c_nrm[nbr[:, 0]]).sum(axis=1) > min_normal_dot)
    if exclude_mask is not None:
        ok &= ~np.asarray(exclude_mask, dtype=bool)
    diff0 = c_pts[nbr[:, 0]] - x
    lat = np.linalg.norm(diff0 - nrm * (diff0 * nrm).sum(axis=1, keepdims=True), axis=1)
    ok &= lat < max_lateral

    edges = np.unique(
        np.sort(np.concatenate((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]), axis=0), axis=1),
        axis=0,
    )
    adj = sp.coo_matrix(
        (np.ones(len(edges) * 2, dtype=np.float64), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
        shape=(n_verts, n_verts),
    ).tocsr()
    deg = np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1.0)
    lap = sp.diags(1.0 / deg) @ adj - sp.eye(n_verts, format="csr")

    scale_w = (
        np.where(np.asarray(lower_weight_mask, dtype=bool), 0.25, 1.0)
        if lower_weight_mask is not None
        else np.ones(n_verts, dtype=np.float64)
    )
    wd = ok.astype(np.float64) * scale_w * residual_weight
    tg = np.where(ok, np.clip(rr, -clip_mm, clip_mm), 0.0)
    wd_sum = wd.copy()
    tg_sum = wd * tg

    if outlines and extrinsics is not None and intrinsics is not None:
        for view_i, ctree, cp, cn in outlines:
            w_m = extrinsics[view_i]
            k_m = intrinsics[view_i]
            dv = x + w_m[:3, :3].T @ w_m[:3, 3]
            dv /= np.linalg.norm(dv, axis=1, keepdims=True).clip(1e-12)
            rim = np.flatnonzero(skin & (np.abs((nrm * dv).sum(axis=1)) < 0.12))
            if not len(rim):
                continue
            pp, cc = project_points(x[rim], w_m, k_m)
            n2 = nrm[rim] @ w_m[:3, :3].T
            n2 = n2[:, :2] / np.linalg.norm(n2[:, :2], axis=1, keepdims=True).clip(1e-12)
            d_out, j_out = ctree.query(pp)
            mm_delta = (((cp[j_out] - pp) * cn[j_out]).sum(axis=1)) * cc[:, 2] / k_m[0, 0]
            ok_out = (d_out < 9.0) & ((n2 * cn[j_out]).sum(axis=1) > 0.8)
            np.add.at(wd_sum, rim[ok_out], 1.0)
            np.add.at(tg_sum, rim[ok_out], np.clip(mm_delta[ok_out], -outline_clip_mm, outline_clip_mm))

    target = tg_sum / np.maximum(wd_sum, 1e-9)
    if fixed_mask is not None:
        fix = np.asarray(fixed_mask, dtype=bool)
        wd_sum[fix] = 1e4
        target[fix] = 0.0

    lhs = (sp.diags(wd_sum) + laplacian_weight * (lap.T @ lap) + ridge * sp.eye(n_verts)).tocsc()
    offset = spl.spsolve(lhs, wd_sum * target)
    return x + offset[:, None] * nrm, offset


def fit_gnm_head_from_capture(
    template_mm: np.ndarray,
    triangles: np.ndarray,
    groups: Mapping[str, np.ndarray],
    identity_basis_mm: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    landmark_indices: np.ndarray,
    landmark_views: np.ndarray,
    landmark_xy: np.ndarray,
    landmark_sigma: np.ndarray,
    skin_points: np.ndarray,
    skin_normals: np.ndarray,
    *,
    expression_basis_mm: np.ndarray | None = None,
    outlines: Sequence[tuple[int, cKDTree, np.ndarray, np.ndarray]] | None = None,
    headroom_views: Sequence[int] | None = None,
    headroom_silhouettes: Sequence[np.ndarray] | None = None,
    iters: int = 16,
    landmark_weight: float = 0.12,
    outline_weight: float = 6.0,
    surface_weight: float = 0.35,
    identity_prior: float = 6.0,
    expression_prior: float = 100.0,
    apply_skin_correction: bool = True,
    residual_weight: float = 0.25,
    laplacian_weight: float = 18.0,
    workers: int = -1,
) -> dict[str, np.ndarray | float]:
    """Fit a neutral GNM head mesh directly to calibrated multi-view landmarks and splat skin."""
    t_mm = np.asarray(template_mm, dtype=np.float64)
    tri = np.asarray(triangles, dtype=np.int32)
    id_basis = np.asarray(identity_basis_mm, dtype=np.float64)
    w_all = np.asarray(extrinsics, dtype=np.float64)
    k_all = np.asarray(intrinsics, dtype=np.float64)
    lm = np.asarray(landmark_indices, dtype=np.int64)
    idx = np.asarray(landmark_views, dtype=np.int64)
    xy = np.asarray(landmark_xy, dtype=np.float64)
    sg = np.asarray(landmark_sigma, dtype=np.float64)
    c_pts = np.asarray(skin_points, dtype=np.float64)
    c_nrm = np.asarray(skin_normals, dtype=np.float64)

    n_verts = len(t_mm)
    n_id = len(id_basis)
    n_lm = len(lm)

    def _grp(name: str, default: bool = False) -> np.ndarray:
        if name in groups:
            return np.asarray(groups[name], dtype=bool)
        return np.full(n_verts, default, dtype=bool)

    skin = _grp("skin_exterior", default=True)
    skin_all = _grp("skin", default=True)
    ears = _grp("ears", default=False)
    lips = _grp("upper_lip", default=False) | _grp("lower_lip", default=False)
    orb = _grp("left_orbital_region", default=False) | _grp("right_orbital_region", default=False)
    oral = _grp("teeth", default=False) | _grp("tongue", default=False)

    triangulated = triangulate_landmarks(w_all, k_all, idx, xy, sg)
    face_lm = ~(ears | oral)[lm]
    if int(face_lm.sum()) < 3:
        face_lm = np.ones(n_lm, dtype=bool)
    s0, r0, t0 = fit_similarity(t_mm[lm], triangulated, mask=face_lm)

    if expression_basis_mm is not None and len(expression_basis_mm) > 0:
        expr_basis = np.asarray(expression_basis_mm, dtype=np.float64)
        n_expr = len(expr_basis)
        basis = np.concatenate((id_basis, expr_basis), axis=0)
        priors = np.concatenate(
            (np.full(n_id, identity_prior), np.full(n_expr, expression_prior))
        )
    else:
        n_expr = 0
        basis = id_basis
        priors = np.full(n_id, identity_prior)

    n_basis = len(basis)
    n_dim = n_basis + 7
    z = np.zeros(n_basis, dtype=np.float64)
    q = np.zeros(7, dtype=np.float64)
    wl = np.ones(n_lm, dtype=np.float64)
    wl[ears[lm]] = 0.35
    wl[oral[lm]] = 0.0

    ct_tree = cKDTree(c_pts)
    samp = np.flatnonzero(skin)

    def place(z_vec: np.ndarray, q_vec: np.ndarray) -> np.ndarray:
        a_m = s0 * np.exp(q_vec[0]) * Ro.from_rotvec(q_vec[1:4]).as_matrix() @ r0
        return (t_mm + np.tensordot(z_vec, basis, axes=1)) @ a_m.T + t0 + q_vec[4:7]

    for it in range(iters):
        x_cur = place(z, q)
        n_cur = normals(x_cur, tri)
        a_mat = s0 * np.exp(q[0]) * Ro.from_rotvec(q[1:4]).as_matrix() @ r0
        bz = np.einsum("ab,kvb->kva", a_mat, basis)
        h_mat = np.zeros((n_dim, n_dim), dtype=np.float64)
        rhs = np.zeros(n_dim, dtype=np.float64)

        z_rel = x_cur - t0 - q[4:7]
        dq_jac = np.zeros((n_verts, 3, 7), dtype=np.float64)
        dq_jac[:, :, 0] = z_rel
        dq_jac[:, 0, 2] = z_rel[:, 2]
        dq_jac[:, 0, 3] = -z_rel[:, 1]
        dq_jac[:, 1, 1] = -z_rel[:, 2]
        dq_jac[:, 1, 3] = z_rel[:, 0]
        dq_jac[:, 2, 1] = z_rel[:, 1]
        dq_jac[:, 2, 2] = -z_rel[:, 0]
        dq_jac[:, 0, 4] = dq_jac[:, 1, 5] = dq_jac[:, 2, 6] = 1.0

        # 1. Multi-view 2D landmarks
        for v_i in range(len(idx)):
            w_m = w_all[idx[v_i]]
            k_m = k_all[idx[v_i]]
            pp, cc = project_points(x_cur[lm], w_m, k_m)
            rr = pp - xy[v_i]
            cam_pos = -w_m[:3, :3].T @ w_m[:3, 3]
            visible = (n_cur[lm] * (cam_pos - x_cur[lm])).sum(axis=1) > 0.0
            j_proj = np.zeros((n_lm, 2, 3), dtype=np.float64)
            j_proj[:, 0, 0] = k_m[0, 0] / cc[:, 2]
            j_proj[:, 1, 1] = k_m[1, 1] / cc[:, 2]
            j_proj[:, 0, 2] = -k_m[0, 0] * cc[:, 0] / (cc[:, 2] ** 2)
            j_proj[:, 1, 2] = -k_m[1, 1] * cc[:, 1] / (cc[:, 2] ** 2)
            j_proj = j_proj @ w_m[:3, :3]
            s2 = 1.2**2 + sg[v_i] ** 2
            ww = wl * visible / s2 / (1.0 + (rr * rr).sum(axis=1) / s2 / 6.0) * landmark_weight
            f_mat = np.concatenate(
                (
                    np.einsum("vac,kvc->vak", j_proj, bz[:, lm]),
                    np.einsum("vac,vcq->vaq", j_proj, dq_jac[lm]),
                ),
                axis=2,
            ).reshape(-1, n_dim)
            w2 = np.repeat(ww, 2)
            h_mat += (f_mat * w2[:, None]).T @ f_mat
            rhs += (f_mat * w2[:, None]).T @ rr.ravel()

        # 2. Fused splat skin surface point-to-plane constraint
        if len(samp) > 0 and len(c_pts) > 0 and surface_weight > 0.0:
            dist, nbr = ct_tree.query(x_cur[samp], workers=workers)
            nj = c_nrm[nbr]
            rr = ((x_cur[samp] - c_pts[nbr]) * nj).sum(axis=1)
            ok = (dist < (14.0 if it < 4 else 6.0)) & ((n_cur[samp] * nj).sum(axis=1) > 0.65)
            ww = (
                ok.astype(np.float64)
                * surface_weight
                / (1.0 + (rr / 1.2) ** 2)
                * np.where(orb[samp] | lips[samp], 0.5, 1.0)
            )
            f_mat = np.concatenate(
                (
                    np.einsum("vc,kvc->vk", nj, bz[:, samp]),
                    np.einsum("vc,vcq->vq", nj, dq_jac[samp]),
                ),
                axis=1,
            )
            h_mat += (f_mat * ww[:, None]).T @ f_mat
            rhs += (f_mat * ww[:, None]).T @ rr

        # 3. Bare-skin profile outlines
        if it >= 1 and outlines and outline_weight > 0.0:
            for view_i, ctree, cp, cn in outlines:
                w_m = w_all[view_i]
                k_m = k_all[view_i]
                dv = x_cur[samp] + w_m[:3, :3].T @ w_m[:3, 3]
                dv /= np.linalg.norm(dv, axis=1, keepdims=True).clip(1e-12)
                rim = samp[np.abs((n_cur[samp] * dv).sum(axis=1)) < 0.12]
                if not len(rim):
                    continue
                pp, cc = project_points(x_cur[rim], w_m, k_m)
                n2 = n_cur[rim] @ w_m[:3, :3].T
                n2 = n2[:, :2] / np.linalg.norm(n2[:, :2], axis=1, keepdims=True).clip(1e-12)
                d_out, j_out = ctree.query(pp)
                rr = ((pp - cp[j_out]) * cn[j_out]).sum(axis=1)
                ok_out = (d_out < (22.0 if it < 6 else 12.0)) & ((n2 * cn[j_out]).sum(axis=1) > 0.8)
                if not np.any(ok_out):
                    continue
                rim, rr, cc, nj = rim[ok_out], rr[ok_out], cc[ok_out], cn[j_out][ok_out]
                j_proj = np.zeros((len(rim), 2, 3), dtype=np.float64)
                j_proj[:, 0, 0] = k_m[0, 0] / cc[:, 2]
                j_proj[:, 1, 1] = k_m[1, 1] / cc[:, 2]
                j_proj[:, 0, 2] = -k_m[0, 0] * cc[:, 0] / (cc[:, 2] ** 2)
                j_proj[:, 1, 2] = -k_m[1, 1] * cc[:, 1] / (cc[:, 2] ** 2)
                j_1d = np.einsum("va,vab->vb", nj, j_proj @ w_m[:3, :3])
                f_mat = np.concatenate(
                    (
                        np.einsum("vc,kvc->vk", j_1d, bz[:, rim]),
                        np.einsum("vc,vcq->vq", j_1d, dq_jac[rim]),
                    ),
                    axis=1,
                )
                ww = outline_weight / (1.0 + (rr / (5.0 if it < 8 else 2.0)) ** 2)
                h_mat += (f_mat * ww[:, None]).T @ f_mat
                rhs += (f_mat * ww[:, None]).T @ rr

        # 4. Unseen-skull hair-silhouette headroom constraint
        if it >= 2 and headroom_views and headroom_silhouettes:
            seen = ct_tree.query(x_cur)[0] < 9.0
            cr = np.flatnonzero(skin & ~ears & ~seen & (x_cur[:, 1] < 25.0) & (x_cur[:, 2] > -45.0))
            if len(cr):
                up = -n_cur[cr][:, 1]
                bk = n_cur[cr][:, 2]
                sd = np.abs(n_cur[cr][:, 0])
                hr = compute_headroom(
                    x_cur[cr], n_cur[cr], w_all, k_all, headroom_views, headroom_silhouettes
                )
                want = (
                    16.5 * up.clip(0.0) ** 2 + 28.5 * bk.clip(0.0) ** 2 + 13.0 * sd**2
                ) / (up.clip(0.0) ** 2 + bk.clip(0.0) ** 2 + sd**2).clip(0.2)
                wt = np.where((up > 0.85) | (bk > 0.85), 0.05, 0.012) * np.where(
                    x_cur[cr][:, 1] > 5.0, 0.3, 1.0
                )
                rr = want - hr
                f_mat = np.concatenate(
                    (
                        np.einsum("vc,kvc->vk", n_cur[cr], bz[:, cr]),
                        np.einsum("vc,vcq->vq", n_cur[cr], dq_jac[cr]),
                    ),
                    axis=1,
                )
                h_mat += (f_mat * wt[:, None]).T @ f_mat
                rhs += (f_mat * wt[:, None]).T @ rr

        h_mat[np.arange(n_basis), np.arange(n_basis)] += priors
        rhs[:n_basis] += priors * z
        h_mat[np.arange(n_basis, n_dim), np.arange(n_basis, n_dim)] += 1e-6

        step = np.linalg.solve(h_mat, -rhs)
        z += step[:n_basis]
        dq = step[n_basis:]
        q[0] += dq[0]
        q[1:4] = (Ro.from_rotvec(dq[1:4]) * Ro.from_rotvec(q[1:4])).as_rotvec()
        q[4:] += dq[4:]

    x_gnm = place(z, q)
    if apply_skin_correction:
        v_final, residual = solve_laplacian_normal_correction(
            x_gnm,
            tri,
            skin,
            c_pts,
            c_nrm,
            exclude_mask=ears,
            lower_weight_mask=orb | lips,
            fixed_mask=~skin_all,
            outlines=outlines,
            extrinsics=w_all,
            intrinsics=k_all,
            residual_weight=residual_weight,
            laplacian_weight=laplacian_weight,
            workers=workers,
        )
    else:
        v_final = x_gnm.copy()
        residual = np.zeros(n_verts, dtype=np.float64)

    return {
        "v": v_final,
        "t": tri,
        "gnm": x_gnm,
        "identity": z[:n_id],
        "expression": z[n_id:] if n_expr > 0 else np.empty(0, dtype=np.float64),
        "q": q,
        "s0": float(s0),
        "R0": r0,
        "t0": t0,
        "residual": residual,
    }


def load_gnm_model_arrays(
    model_path: Path | str, *, expression_limit: int = 350
) -> dict[str, object]:
    """Load template, triangles, groups, and identity/expression bases (in mm) from a GNM npz."""
    with np.load(model_path, allow_pickle=False) as g_npz:
        template_mm = g_npz["template_vertex_positions"].astype(np.float64) * 1000.0
        triangles = g_npz["triangles"].astype(np.int32)
        groups = {
            str(name): vals > 0.5
            for name, vals in zip(g_npz["vertex_group_names"], g_npz["vertex_groups"])
        }
        id_basis_mm = g_npz["vertex_identity_basis"].astype(np.float64) * 1000.0
        expr_basis_mm = g_npz["expression_basis"][:expression_limit].astype(np.float64) * 1000.0
    return {
        "template_mm": template_mm,
        "triangles": triangles,
        "groups": groups,
        "identity_basis_mm": id_basis_mm,
        "expression_basis_mm": expr_basis_mm,
    }
