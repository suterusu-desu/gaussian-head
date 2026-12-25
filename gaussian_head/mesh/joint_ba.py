# SPDX-License-Identifier: MIT
"""Joint single-head bundle adjustment, upright recalibration, and MLS splat carry-over.

Jointly optimizes rigid head feature tracks, camera poses, per-camera focal lengths,
and optional GNM identity + similarity placement so facial geometry constrains the
depth-focal ambiguity of long-lens turntable captures.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro
from scipy.spatial.transform import Slerp


def _skew(v: np.ndarray) -> np.ndarray:
    z = np.zeros(len(v), dtype=v.dtype)
    return np.stack(
        (
            np.stack((z, -v[:, 2], v[:, 1]), axis=1),
            np.stack((v[:, 2], z, -v[:, 0]), axis=1),
            np.stack((-v[:, 1], v[:, 0], z), axis=1),
        ),
        axis=1,
    )


def _project(q: np.ndarray, f: np.ndarray, pp: np.ndarray) -> np.ndarray:
    return f[:, None] * q[:, :2] / q[:, 2:] + pp[None, :]


def _dproject(q: np.ndarray, f: np.ndarray) -> np.ndarray:
    jac = np.zeros((len(q), 2, 3), dtype=np.float64)
    inv_z = 1.0 / q[:, 2]
    inv_z2 = inv_z * inv_z
    jac[:, 0, 0] = f * inv_z
    jac[:, 1, 1] = f * inv_z
    jac[:, 0, 2] = -f * q[:, 0] * inv_z2
    jac[:, 1, 2] = -f * q[:, 1] * inv_z2
    return jac


def align_cameras_similarity(
    extrinsics_ref: np.ndarray,
    extrinsics_raw: np.ndarray,
    points_raw: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, float, np.ndarray]:
    """Align raw camera poses (and optional 3D tracks) to reference capture millimetres."""
    w_ref = np.asarray(extrinsics_ref, dtype=np.float64)
    w_raw = np.asarray(extrinsics_raw, dtype=np.float64)
    n_cams = len(w_raw)
    if len(w_ref) < n_cams or n_cams < 3:
        raise ValueError("Expected at least 3 cameras and len(extrinsics_ref) >= len(extrinsics_raw)")

    c_ref = -np.einsum("nba,nb->na", w_ref[:n_cams, :3, :3], w_ref[:n_cams, :3, 3])
    c_raw = -np.einsum("nba,nb->na", w_raw[:, :3, :3], w_raw[:, :3, 3])
    a = c_raw - c_raw.mean(axis=0)
    b = c_ref - c_ref.mean(axis=0)
    denom = float((a * a).sum())
    if denom <= 1e-12:
        raise ValueError("Degenerate raw camera centers for similarity alignment")
    u, s, vt = np.linalg.svd(a.T @ b)
    det_sign = float(np.sign(np.linalg.det(vt.T @ u.T))) or 1.0
    d_mat = np.diag([1.0, 1.0, det_sign])
    rot_q = vt.T @ d_mat @ u.T
    scale = float((s * np.diag(d_mat)).sum() / denom)
    trans = c_ref.mean(axis=0) - scale * (rot_q @ c_raw.mean(axis=0))

    rot_aligned = np.einsum("nab,cb->nac", w_raw[:, :3, :3], rot_q)
    t_aligned = scale * w_raw[:, :3, 3] - np.einsum("nab,b->na", rot_aligned, trans)
    x_aligned = None
    if points_raw is not None:
        x_aligned = scale * (np.asarray(points_raw, dtype=np.float64) @ rot_q.T) + trans
    return rot_aligned, t_aligned, x_aligned, rot_q, scale, trans


def joint_head_bundle_adjustment(
    rotations: np.ndarray,
    translations: np.ndarray,
    points_3d: np.ndarray,
    focal_lengths: np.ndarray,
    cam_ids: np.ndarray,
    obs_view: np.ndarray,
    obs_point: np.ndarray,
    obs_xy: np.ndarray,
    principal_point: Sequence[float] = (360.0, 360.0),
    *,
    landmark_views: np.ndarray | None = None,
    landmark_xy: np.ndarray | None = None,
    landmark_sigma: np.ndarray | None = None,
    template_landmarks: np.ndarray | None = None,
    identity_basis_landmarks: np.ndarray | None = None,
    initial_A: np.ndarray | None = None,
    initial_g0: np.ndarray | None = None,
    initial_z: np.ndarray | None = None,
    iters: int = 30,
    min_track_len: int = 3,
    face_weight: float = 1.0,
    focal_prior_sigma: float = 0.35,
    identity_prior_weight: float = 3.0,
    landmark_floor_sigma: float = 0.6,
    coarse_iters: int = 9,
    track_huber: tuple[float, float] = (4.0, 1.5),
    landmark_huber: tuple[float, float] = (12.0, 3.0),
    init_lambda: float = 1e-3,
    warm_start: bool = False,
) -> dict[str, np.ndarray | float]:
    """Run Levenberg-Marquardt Schur-complement BA over rigid tracks and optional GNM landmarks."""
    rot = np.asarray(rotations, dtype=np.float64).copy()
    trans = np.asarray(translations, dtype=np.float64).copy()
    pts = np.asarray(points_3d, dtype=np.float64).copy()
    focal_init = np.asarray(focal_lengths, dtype=np.float64).ravel()
    lf0 = np.log(focal_init)
    lf = lf0.copy()
    cams = np.asarray(cam_ids, dtype=np.int64).ravel()
    pp = np.asarray(principal_point, dtype=np.float64).ravel()
    if pp.shape != (2,):
        raise ValueError("principal_point must be a 2-element sequence (cx, cy)")

    n_views = len(rot)
    n_cams = len(focal_init)
    if rot.shape != (n_views, 3, 3) or trans.shape != (n_views, 3):
        raise ValueError("Invalid rotation or translation array shape")
    if cams.shape != (n_views,) or cams.min() < 0 or cams.max() >= n_cams:
        raise ValueError("cam_ids must index into focal_lengths for every view")

    o_raw = np.asarray(obs_view, dtype=np.int64).ravel()
    p_raw = np.asarray(obs_point, dtype=np.int64).ravel()
    xy_raw = np.asarray(obs_xy, dtype=np.float64)

    track_counts = np.bincount(p_raw, minlength=len(pts))
    keep_mask = track_counts >= min_track_len
    if not np.any(keep_mask):
        raise ValueError("No tracks satisfy min_track_len")
    remap = np.cumsum(keep_mask) - 1
    obs_keep = keep_mask[p_raw]
    o = o_raw[obs_keep]
    p = remap[p_raw[obs_keep]]
    xy = xy_raw[obs_keep]
    pts = pts[keep_mask]
    n_pts = len(pts)

    use_face = landmark_views is not None and len(landmark_views) > 0
    if use_face:
        if (
            landmark_xy is None
            or landmark_sigma is None
            or template_landmarks is None
            or identity_basis_landmarks is None
            or initial_A is None
            or initial_g0 is None
        ):
            raise ValueError(
                "Face-coupled BA requires landmark_xy, landmark_sigma, template_landmarks, "
                "identity_basis_landmarks, initial_A, and initial_g0"
            )
        li = np.asarray(landmark_views, dtype=np.int64).ravel()
        lx = np.asarray(landmark_xy, dtype=np.float64)
        ls = np.asarray(landmark_sigma, dtype=np.float64)
        p0 = np.asarray(template_landmarks, dtype=np.float64)
        bm = np.asarray(identity_basis_landmarks, dtype=np.float64)
        mat_a = np.asarray(initial_A, dtype=np.float64).copy()
        vec_g0 = np.asarray(initial_g0, dtype=np.float64).copy()
        n_id = bm.shape[0]
        n_lm = p0.shape[0]
        if bm.shape != (n_id, n_lm, 3) or lx.shape != (len(li), n_lm, 2) or ls.shape != (len(li), n_lm):
            raise ValueError("Inconsistent landmark / identity basis dimensions")
        z_vec = (
            np.zeros(n_id, dtype=np.float64)
            if initial_z is None
            else np.asarray(initial_z, dtype=np.float64).copy()
        )
        face_dim = n_id + 7
    else:
        li = np.empty(0, dtype=np.int64)
        lx = np.empty((0, 0, 2), dtype=np.float64)
        ls = np.empty((0, 0), dtype=np.float64)
        p0 = np.empty((0, 3), dtype=np.float64)
        bm = np.empty((0, 0, 3), dtype=np.float64)
        mat_a = np.eye(3, dtype=np.float64) if initial_A is None else np.asarray(initial_A, dtype=np.float64).copy()
        vec_g0 = np.zeros(3, dtype=np.float64) if initial_g0 is None else np.asarray(initial_g0, dtype=np.float64).copy()
        n_id = 0
        n_lm = 0
        z_vec = np.empty(0, dtype=np.float64)
        face_dim = 0

    dim = 6 * n_views + n_cams + face_dim
    ix = np.arange(n_views)[:, None] * 6 + np.arange(6)[None, :]
    cmi = 6 * n_views + cams
    obs_cam = cams[o]
    focal_prior_inv_var = 0.5 / (focal_prior_sigma**2)

    def eval_cost(r_m, t_m, x_m, lf_m, a_m, g0_m, z_m, ks, kf):
        q = np.einsum("nab,nb->na", r_m[o], x_m[p]) + t_m[o]
        res = _project(q, np.exp(lf_m)[obs_cam], pp) - xy
        err_sq = (res * res).sum(axis=1)
        total = (ks * ks) * np.log1p(err_sq / (ks * ks)).sum()
        lm_err = np.empty(0, dtype=np.float64)
        if use_face:
            verts = (p0 + np.tensordot(z_m, bm, axes=1)) @ a_m.T + g0_m
            qq = np.einsum("vab,nb->vna", r_m[li], verts) + t_m[li][:, None, :]
            rl = (
                np.exp(lf_m)[cams[li]][:, None, None] * qq[..., :2] / qq[..., 2:]
                + pp[None, None, :]
                - lx
            )
            s2 = landmark_floor_sigma**2 + ls**2
            el_norm = (rl * rl).sum(axis=2) / s2
            total += (
                face_weight * (kf * kf) * np.log1p(el_norm / (kf * kf)).sum()
                + identity_prior_weight * (z_m * z_m).sum()
            )
            lm_err = np.sqrt((rl * rl).sum(axis=2))
        total += focal_prior_inv_var * ((lf_m - lf0) ** 2).sum()
        return float(total), np.sqrt(err_sq), lm_err

    lam = float(init_lambda)
    pt_cols = (p[:, None, None] * 3 + np.arange(3)[None, None, :]).repeat(7, axis=1).ravel()
    obs_rows = np.repeat(np.concatenate((ix[o], (6 * n_views + obs_cam)[:, None]), axis=1), 3, axis=1).ravel()

    for it in range(iters):
        fine = warm_start or (it >= coarse_iters)
        ks = track_huber[1] if fine else track_huber[0]
        kf = landmark_huber[1] if fine else landmark_huber[0]
        f_cur = np.exp(lf)
        c0, _, _ = eval_cost(rot, trans, pts, lf, mat_a, vec_g0, z_vec, ks, kf)

        rx = np.einsum("nab,nb->na", rot[o], pts[p])
        q = rx + trans[o]
        ff = f_cur[obs_cam]
        jac = _dproject(q, ff)
        res = _project(q, ff, pp) - xy
        w = 1.0 / (1.0 + (res * res).sum(axis=1) / (ks * ks))
        jc = np.concatenate((-jac @ _skew(rx), jac), axis=2)
        jf = (res + xy - pp[None, :])[..., None]
        jp = jac @ rot[o]

        h_mat = np.zeros((dim, dim), dtype=np.float64)
        rhs = np.zeros(dim, dtype=np.float64)
        hh = np.einsum("n,nki,nkj->nij", w, jc, jc)
        hb = np.einsum("n,nki,nk->ni", w, jc, res)
        cc = np.zeros((n_views, 6, 6), dtype=np.float64)
        np.add.at(cc, o, hh)
        cb = np.zeros((n_views, 6), dtype=np.float64)
        np.add.at(cb, o, hb)
        h_mat[ix[:, :, None], ix[:, None, :]] += cc
        rhs[ix] += cb

        cf = np.zeros((n_views, 6), dtype=np.float64)
        np.add.at(cf, o, np.einsum("n,nki,nkj->ni", w, jc, jf))
        h_mat[ix, cmi[:, None]] += cf
        h_mat[cmi[:, None], ix] += cf

        for k in range(n_cams):
            sel = obs_cam == k
            if np.any(sel):
                h_mat[6 * n_views + k, 6 * n_views + k] += (
                    w[sel, None] * (jf[sel, :, 0] ** 2)
                ).sum()
                rhs[6 * n_views + k] += (w[sel, None] * jf[sel, :, 0] * res[sel]).sum()
            h_mat[6 * n_views + k, 6 * n_views + k] += focal_prior_inv_var
            rhs[6 * n_views + k] += (lf[k] - lf0[k]) * focal_prior_inv_var

        pp_blk = np.zeros((n_pts, 3, 3), dtype=np.float64)
        np.add.at(pp_blk, p, np.einsum("n,nki,nkj->nij", w, jp, jp))
        pb_vec = np.zeros((n_pts, 3), dtype=np.float64)
        np.add.at(pb_vec, p, np.einsum("n,nki,nk->ni", w, jp, res))
        pp_blk[:, range(3), range(3)] *= 1.0 + lam
        pp_blk[:, range(3), range(3)] += 1e-6
        pi_blk = np.linalg.inv(pp_blk)

        e_blk = np.concatenate(
            (
                np.einsum("n,nki,nkj->nij", w, jc, jp),
                np.einsum("n,nki,nkj->nij", w, jf, jp),
            ),
            axis=1,
        )
        e_sparse = sp.csr_matrix((e_blk.ravel(), (obs_rows, pt_cols)), shape=(dim, 3 * n_pts))
        p_inv = sp.bsr_matrix(
            (pi_blk, np.arange(n_pts), np.arange(n_pts + 1)),
            shape=(3 * n_pts, 3 * n_pts),
        ).tocsr()

        if use_face:
            v_local = p0 + np.tensordot(z_vec, bm, axes=1)
            av = v_local @ mat_a.T
            verts = av + vec_g0
            jv = np.concatenate(
                (
                    np.einsum("ab,knb->nak", mat_a, bm),
                    av[:, :, None],
                    -_skew(av),
                    np.tile(np.eye(3, dtype=np.float64), (n_lm, 1, 1)),
                ),
                axis=2,
            )
            face_offset = 6 * n_views + n_cams
            face_idx = np.arange(face_offset, dim)
            for v_idx in range(len(li)):
                i = li[v_idx]
                rv = verts @ rot[i].T
                q_lm = rv + trans[i]
                f_lm = np.full(n_lm, f_cur[cams[i]], dtype=np.float64)
                j_lm = _dproject(q_lm, f_lm)
                r_lm = _project(q_lm, f_lm, pp) - lx[v_idx]
                s2 = landmark_floor_sigma**2 + ls[v_idx] ** 2
                w_lm = (
                    face_weight
                    / s2
                    / (1.0 + (r_lm * r_lm).sum(axis=1) / s2 / (kf * kf))
                )
                full = np.concatenate(
                    (
                        -j_lm @ _skew(rv),
                        j_lm,
                        (r_lm + lx[v_idx] - pp[None, :])[..., None],
                        j_lm @ rot[i] @ jv,
                    ),
                    axis=2,
                ).reshape(2 * n_lm, -1)
                w2 = np.repeat(w_lm, 2)
                ids = np.concatenate((ix[i], [6 * n_views + cams[i]], face_idx))
                weighted = full * w2[:, None]
                h_mat[np.ix_(ids, ids)] += weighted.T @ full
                rhs[ids] += weighted.T @ r_lm.ravel()
            if n_id > 0:
                zi = np.arange(face_offset, face_offset + n_id)
                h_mat[zi, zi] += identity_prior_weight
                rhs[zi] += identity_prior_weight * z_vec

        ep = e_sparse @ p_inv
        schur = h_mat - np.asarray((ep @ e_sparse.T).todense())
        rhs_s = rhs - ep @ pb_vec.ravel()
        dg = np.arange(dim)
        schur[dg, dg] += lam * h_mat[dg, dg] + 1e-6

        try:
            dx = -np.linalg.solve(schur, rhs_s)
        except np.linalg.LinAlgError:
            lam *= 8.0
            continue

        dp = -(p_inv @ (pb_vec.ravel() + e_sparse.T @ dx)).reshape(-1, 3)
        pose_step = dx[: 6 * n_views].reshape(n_views, 6)
        r_new = Ro.from_rotvec(pose_step[:, :3]).as_matrix() @ rot
        t_new = trans + pose_step[:, 3:]
        lf_new = lf + dx[6 * n_views : 6 * n_views + n_cams]
        a_new, g0_new, z_new = mat_a, vec_g0, z_vec
        if use_face:
            y_step = dx[6 * n_views + n_cams :]
            z_new = z_vec + y_step[:n_id]
            a_new = (
                np.exp(y_step[n_id])
                * Ro.from_rotvec(y_step[n_id + 1 : n_id + 4]).as_matrix()
                @ mat_a
            )
            g0_new = vec_g0 + y_step[n_id + 4 : n_id + 7]

        c1, _, _ = eval_cost(r_new, t_new, pts + dp, lf_new, a_new, g0_new, z_new, ks, kf)
        if c1 < c0:
            rot, trans, pts, lf, mat_a, vec_g0, z_vec = (
                r_new,
                t_new,
                pts + dp,
                lf_new,
                a_new,
                g0_new,
                z_new,
            )
            lam = max(lam / 4.0, 1e-7)
        else:
            lam *= 8.0

    final_cost, track_err, landmark_err = eval_cost(
        rot, trans, pts, lf, mat_a, vec_g0, z_vec, track_huber[1], landmark_huber[1]
    )
    return {
        "R": rot,
        "t": trans,
        "X": pts,
        "f": np.exp(lf),
        "cam": cams,
        "A": mat_a,
        "g0": vec_g0,
        "z": z_vec,
        "o": o,
        "p": p,
        "xy": xy,
        "err": track_err,
        "landmark_err": landmark_err,
        "keep_mask": keep_mask,
        "cost": final_cost,
    }


def recalibrate_upright_frame(
    rotations: np.ndarray,
    translations: np.ndarray,
    points_3d: np.ndarray,
    focal_lengths: np.ndarray,
    cam_ids: np.ndarray,
    mat_A: np.ndarray,
    vec_g0: np.ndarray,
    identity: np.ndarray,
    level_indices: Sequence[int],
    *,
    principal_point: Sequence[float] = (360.0, 360.0),
    reference_points: np.ndarray | None = None,
    obs_point: np.ndarray | None = None,
    track_err: np.ndarray | None = None,
    max_track_err: float = 1.2,
    min_inlier_fraction: float = 0.6,
    ref_bounds_center: Sequence[float] | None = None,
    ref_bounds_half: Sequence[float] | None = None,
    old_W: np.ndarray | None = None,
    train_keys: np.ndarray | None = None,
    held_keys: np.ndarray | None = None,
    held_indices: Sequence[int] | None = None,
) -> dict[str, np.ndarray | float]:
    """Place BA cameras and GNM head in an upright gravity-aligned capture frame."""
    rot = np.asarray(rotations, dtype=np.float64)
    trans = np.asarray(translations, dtype=np.float64)
    pts = np.asarray(points_3d, dtype=np.float64)
    focals = np.asarray(focal_lengths, dtype=np.float64).ravel()
    cams = np.asarray(cam_ids, dtype=np.int64).ravel()
    a_mat = np.asarray(mat_A, dtype=np.float64)
    g0 = np.asarray(vec_g0, dtype=np.float64)
    pp = np.asarray(principal_point, dtype=np.float64).ravel()

    n_solved = len(rot)
    centers = -np.einsum("nba,nb->na", rot, trans)
    gs = float(np.cbrt(np.linalg.det(a_mat)))
    af = a_mat / gs

    lev = np.asarray(level_indices, dtype=np.int64)
    if len(lev) < 3:
        raise ValueError("Need at least 3 level-orbit views to determine gravity plane")
    c_lev = centers[lev] - centers[lev].mean(axis=0)
    axis_n = np.linalg.svd(c_lev)[2][2]
    axis_n = axis_n * (np.sign(axis_n @ (af @ np.array([0.0, -1.0, 0.0]))) or 1.0)
    fwd = af @ np.array([0.0, 0.0, -1.0])
    fwd = fwd - axis_n * (fwd @ axis_n)
    fwd /= np.linalg.norm(fwd)
    frame_q = np.stack((np.cross(axis_n, fwd), axis_n, fwd), axis=0)
    orbit_rms = float(np.sqrt(np.mean((c_lev @ axis_n) ** 2)))

    y_pts = pts @ frame_q.T
    scale = 1.0
    offset = np.zeros(3, dtype=np.float64)
    inlier_mask = np.ones(len(pts), dtype=bool)
    if reference_points is not None:
        x_ref = np.asarray(reference_points, dtype=np.float64)
        if x_ref.shape != pts.shape:
            raise ValueError("reference_points must match points_3d shape")
        if obs_point is not None and track_err is not None:
            ok = np.asarray(track_err) < max_track_err
            counts = np.maximum(np.bincount(obs_point, minlength=len(pts)), 1)
            inlier_mask &= (
                np.bincount(obs_point, weights=ok, minlength=len(pts)) / counts
                > min_inlier_fraction
            )
        if ref_bounds_center is not None and ref_bounds_half is not None:
            ctr = np.asarray(ref_bounds_center, dtype=np.float64)
            hlf = np.asarray(ref_bounds_half, dtype=np.float64)
            inlier_mask &= (np.abs(x_ref - ctr) < hlf).all(axis=1)
        if int(inlier_mask.sum()) < 2:
            raise ValueError("Not enough inlier points for height scale calibration")
        slope, intercept = np.polyfit(y_pts[inlier_mask, 1], x_ref[inlier_mask, 1], 1)
        scale = float(slope)
        offset = np.array([0.0, float(intercept), 0.0], dtype=np.float64)
        y_scaled = scale * y_pts + offset
        offset[[0, 2]] = np.median(x_ref[inlier_mask] - y_scaled[inlier_mask], axis=0)[
            [0, 2]
        ]

    x_new = scale * y_pts + offset

    n_held = 0 if held_keys is None else len(held_keys)
    n_total = n_solved + n_held
    w_out = np.tile(np.eye(4, dtype=np.float64), (n_total, 1, 1))
    k_out = np.tile(np.eye(3, dtype=np.float64), (n_total, 1, 1))
    k_out[:, 0, 2] = pp[0]
    k_out[:, 1, 2] = pp[1]

    for i in range(n_solved):
        r_i = rot[i] @ frame_q.T
        w_out[i, :3, :3] = r_i
        w_out[i, :3, 3] = scale * trans[i] - r_i @ offset
        f_i = focals[cams[i]]
        k_out[i, 0, 0] = k_out[i, 1, 1] = f_i

    if n_held > 0:
        if old_W is None or train_keys is None:
            raise ValueError("Held-out camera transfer requires old_W and train_keys")
        w_old = np.asarray(old_W, dtype=np.float64)
        t_keys = np.asarray(train_keys, dtype=np.float64)
        h_keys = np.asarray(held_keys, dtype=np.float64)
        h_rows = (
            np.arange(n_solved, n_total, dtype=np.int64)
            if held_indices is None
            else np.asarray(held_indices, dtype=np.int64)
        )
        for j, (hk, row) in enumerate(zip(h_keys, h_rows, strict=True)):
            below = np.flatnonzero(t_keys < hk)
            above = np.flatnonzero(t_keys > hk)
            if not len(below) or not len(above):
                raise ValueError(f"Held-out key {hk} is not bracketed by train_keys")
            lo = int(below[np.argmax(t_keys[below])])
            hi = int(above[np.argmin(t_keys[above])])
            alpha = float((hk - t_keys[lo]) / (t_keys[hi] - t_keys[lo]))

            def _interp(mats):
                r_mid = Slerp([0.0, 1.0], Ro.from_matrix(mats[[lo, hi], :3, :3]))(
                    alpha
                ).as_matrix()
                c_lo = -mats[lo, :3, :3].T @ mats[lo, :3, 3]
                c_hi = -mats[hi, :3, :3].T @ mats[hi, :3, 3]
                return r_mid, (1.0 - alpha) * c_lo + alpha * c_hi

            r_o, c_o = _interp(w_old)
            r_n, c_n = _interp(w_out)
            rel_r = w_old[row, :3, :3] @ r_o.T
            c_old_row = -w_old[row, :3, :3].T @ w_old[row, :3, 3]
            rel_c = r_o @ (c_old_row - c_o)
            r_new = rel_r @ r_n
            c_new = c_n + r_n.T @ rel_c
            out_row = n_solved + j
            w_out[out_row, :3, :3] = r_new
            w_out[out_row, :3, 3] = -r_new @ c_new
            k_out[out_row] = k_out[lo]

    return {
        "W": w_out,
        "K": k_out,
        "gnm_rotation": frame_q @ af,
        "gnm_scale": scale * gs,
        "gnm_shift": scale * (frame_q @ g0) + offset,
        "identity": np.asarray(identity, dtype=np.float64),
        "X_aligned": x_new,
        "inlier_mask": inlier_mask,
        "frame_Q": frame_q,
        "height_scale": scale,
        "origin_offset": offset,
        "orbit_plane_rms": orbit_rms,
    }


def warp_points_mls(
    points: np.ndarray,
    src_anchors: np.ndarray,
    dst_anchors: np.ndarray,
    *,
    k: int = 96,
    bandwidth: float = 16.0,
    iters: int = 3,
    reg: float = 6.0,
    huber: float = 1.5,
    batch_size: int = 60000,
    workers: int = -1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IRLS moving-least-squares local-affine warp returning (warped_pts, jacobians, err)."""
    x = np.asarray(points, dtype=np.float64)
    p_src = np.asarray(src_anchors, dtype=np.float64)
    p_dst = np.asarray(dst_anchors, dtype=np.float64)
    if len(p_src) < 4 or p_src.shape != p_dst.shape:
        raise ValueError("Need at least 4 matching (N, 3) anchor pairs")

    k_eff = min(int(k), len(p_src))
    k_bw = max(0, k_eff // 3)
    p_centered = p_src - p_src.mean(axis=0)
    j0 = np.linalg.lstsq(p_centered, p_dst - p_dst.mean(axis=0), rcond=None)[0].T
    tree = cKDTree(p_src)
    eye3 = np.eye(3, dtype=np.float64)

    warped = np.empty_like(x)
    jacs = np.empty((len(x), 3, 3), dtype=np.float64)
    errs = np.empty(len(x), dtype=np.float64)

    for start in range(0, len(x), batch_size):
        chunk = x[start : start + batch_size]
        dd, idx = tree.query(chunk, k_eff, workers=workers)
        if dd.ndim == 1:
            dd = dd[:, None]
            idx = idx[:, None]
        w = np.exp(-((dd / np.maximum(bandwidth, dd[:, [k_bw]])) ** 2)) + 1e-9
        bw = np.ones_like(w)
        jac = np.broadcast_to(j0, (len(chunk), 3, 3)).copy()
        err = np.zeros_like(w)
        pc = np.zeros((len(chunk), 3), dtype=np.float64)
        nc = np.zeros((len(chunk), 3), dtype=np.float64)
        for _ in range(iters):
            ww = w * bw
            ww /= ww.sum(axis=1, keepdims=True)
            pc = np.einsum("nk,nkc->nc", ww, p_src[idx])
            nc = np.einsum("nk,nkc->nc", ww, p_dst[idx])
            dp = p_src[idx] - pc[:, None, :]
            dn = p_dst[idx] - nc[:, None, :]
            m_mat = np.einsum("nk,nka,nkb->nab", ww, dp, dp) + eye3 * reg
            v_mat = np.einsum("nk,nka,nkb->nab", ww, dn, dp) + j0 * reg
            jac = v_mat @ np.linalg.inv(m_mat)
            err = np.linalg.norm(dn - np.einsum("nab,nkb->nka", jac, dp), axis=2)
            bw = 1.0 / (1.0 + (err / huber) ** 2)
        warped[start : start + batch_size] = nc + np.einsum("nab,nb->na", jac, chunk - pc)
        jacs[start : start + batch_size] = jac
        errs[start : start + batch_size] = (err * ww).sum(axis=1)

    return warped, jacs, errs


def warp_splat_cloud(
    centers: np.ndarray,
    quats_wxyz: np.ndarray,
    scales: np.ndarray,
    src_anchors: np.ndarray,
    dst_anchors: np.ndarray,
    **mls_kwargs,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Carry 3D Gaussian centers, wxyz rotations, and scales across a recalibration warp."""
    x = np.asarray(centers, dtype=np.float64)
    q = np.asarray(quats_wxyz, dtype=np.float64)
    s = np.asarray(scales, dtype=np.float64)
    x_new, jac, _ = warp_points_mls(x, src_anchors, dst_anchors, **mls_kwargs)
    rot_m = Ro.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    u, sv, _ = np.linalg.svd(jac @ (rot_m * s[:, None, :]), full_matrices=False)
    det_sign = np.where(np.linalg.det(u) < 0.0, -1.0, 1.0)
    u[:, :, -1] *= det_sign[:, None]
    q_new = Ro.from_matrix(u).as_quat()[:, [3, 0, 1, 2]]
    return x_new.astype(np.float32), q_new.astype(np.float32), sv.astype(np.float32)
