"""Tests for joint head bundle adjustment, upright recalibration, MLS warp, and head fit."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as Ro

from gaussian_head.mesh.head_fit import (
    compute_headroom,
    extract_profile_outlines,
    extract_skin_silhouettes,
    fit_gnm_head_from_capture,
    fit_similarity,
    project_points,
    solve_laplacian_normal_correction,
    thin_skin_cloud,
    triangulate_landmarks,
)
from gaussian_head.mesh.joint_ba import (
    align_cameras_similarity,
    joint_head_bundle_adjustment,
    recalibrate_upright_frame,
    warp_points_mls,
    warp_splat_cloud,
)


def _orbit_cameras(n_level: int = 12, n_high: int = 4, radius: float = 900.0):
    """Build synthetic level + high orbit world-to-camera extrinsics looking at origin."""
    ws = []
    cam_ids = []
    # Level orbit in XZ plane (turntable axis = +Y down).
    for yaw in np.linspace(0.0, 2.0 * np.pi, n_level, endpoint=False):
        pos = np.array([radius * np.sin(yaw), 0.0, -radius * np.cos(yaw)], dtype=np.float64)
        fwd = -pos / np.linalg.norm(pos)
        down = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(down, fwd)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        rot = np.vstack((right, down, fwd))
        w = np.eye(4, dtype=np.float64)
        w[:3, :3] = rot
        w[:3, 3] = -rot @ pos
        ws.append(w)
        cam_ids.append(0)
    # High orbit elevated by -250 mm along +Y down (i.e. above the head).
    for yaw in np.linspace(0.3, 2.0 * np.pi + 0.3, n_high, endpoint=False):
        pos = np.array([radius * 0.85 * np.sin(yaw), -250.0, -radius * 0.85 * np.cos(yaw)])
        fwd = -pos / np.linalg.norm(pos)
        down = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(down, fwd)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        rot = np.vstack((right, down, fwd))
        w = np.eye(4, dtype=np.float64)
        w[:3, :3] = rot
        w[:3, 3] = -rot @ pos
        ws.append(w)
        cam_ids.append(1)
    return np.asarray(ws, dtype=np.float64), np.asarray(cam_ids, dtype=np.int64)


def _uv_sphere(n_lat: int = 10, n_lon: int = 16, radius: float = 95.0):
    verts = [[0.0, -radius, 0.0]]
    for i in range(1, n_lat):
        theta = np.pi * i / n_lat
        for j in range(n_lon):
            phi = 2.0 * np.pi * j / n_lon
            verts.append(
                [
                    radius * np.sin(theta) * np.cos(phi),
                    -radius * np.cos(theta),
                    radius * np.sin(theta) * np.sin(phi),
                ]
            )
    verts.append([0.0, radius, 0.0])
    v = np.asarray(verts, dtype=np.float64)
    tris = []
    for j in range(n_lon):
        tris.append([0, 1 + j, 1 + (j + 1) % n_lon])
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            tris.append([r0 + j, r1 + jn, r0 + jn])
            tris.append([r0 + j, r1 + j, r1 + jn])
    south = len(v) - 1
    last = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        tris.append([south, last + (j + 1) % n_lon, last + j])
    return v, np.asarray(tris, dtype=np.int32)


def test_align_cameras_similarity_exact_recovery():
    w_ref, _ = _orbit_cameras(8, 2)
    rng = np.random.default_rng(1)
    q_true = Ro.from_euler("xyz", [18.0, -35.0, 22.0], degrees=True).as_matrix()
    s_true = 2.5
    t_true = np.array([15.0, -40.0, 25.0])
    # Construct raw cameras in transformed reconstruction space.
    w_raw = np.tile(np.eye(4), (len(w_ref), 1, 1))
    w_raw[:, :3, :3] = w_ref[:, :3, :3] @ q_true
    w_raw[:, :3, 3] = (w_ref[:, :3, 3] + np.einsum("nab,b->na", w_ref[:, :3, :3], t_true)) / s_true
    x_true = rng.normal(scale=70.0, size=(30, 3))
    x_raw = (x_true - t_true) @ q_true / s_true

    r_al, t_al, x_al, _, sc, _ = align_cameras_similarity(w_ref, w_raw, x_raw)
    assert np.isclose(sc, s_true, rtol=1e-5)
    assert np.allclose(r_al, w_ref[:, :3, :3], atol=1e-5)
    assert np.allclose(t_al, w_ref[:, :3, 3], atol=1e-4)
    assert np.allclose(x_al, x_true, atol=1e-4)


def test_joint_head_ba_recovers_poses_focal_and_identity():
    rng = np.random.default_rng(123)
    w_true, cam_ids = _orbit_cameras(10, 4, radius=950.0)
    n_views = len(w_true)
    f_true = np.array([1450.0, 1380.0], dtype=np.float64)
    pp = np.array([360.0, 360.0], dtype=np.float64)

    # Rigid 3D track points around a head volume.
    x_true = rng.uniform([-85.0, -110.0, -85.0], [85.0, 110.0, 85.0], size=(60, 3))
    obs_v, obs_p, obs_xy = [], [], []
    for vi in range(n_views):
        k_m = np.array([[f_true[cam_ids[vi]], 0.0, pp[0]], [0.0, f_true[cam_ids[vi]], pp[1]], [0.0, 0.0, 1.0]])
        uv, cam_xyz = project_points(x_true, w_true[vi], k_m)
        for pi in range(len(x_true)):
            if cam_xyz[pi, 2] > 100.0:
                obs_v.append(vi)
                obs_p.append(pi)
                obs_xy.append(uv[pi])
    obs_v = np.asarray(obs_v, dtype=np.int64)
    obs_p = np.asarray(obs_p, dtype=np.int64)
    obs_xy = np.asarray(obs_xy, dtype=np.float64)

    # Synthetic 4-mode GNM identity basis on 24 facial landmarks.
    n_lm, n_id = 24, 4
    template_lm = rng.uniform([-60.0, -70.0, -90.0], [60.0, 70.0, -20.0], size=(n_lm, 3))
    id_basis = rng.normal(scale=4.0, size=(n_id, n_lm, 3))
    z_true = np.array([0.8, -0.6, 0.5, -0.4], dtype=np.float64)
    a_true = 1.02 * Ro.from_euler("xyz", [2.0, -3.0, 1.5], degrees=True).as_matrix()
    g0_true = np.array([3.0, -2.0, 4.0], dtype=np.float64)
    v_true = (template_lm + np.tensordot(z_true, id_basis, axes=1)) @ a_true.T + g0_true

    lm_views = np.array([0, 1, 2, 8, 9, 10, 11], dtype=np.int64)
    lm_xy = np.zeros((len(lm_views), n_lm, 2), dtype=np.float64)
    lm_sigma = np.full((len(lm_views), n_lm), 0.5, dtype=np.float64)
    for vi_idx, vi in enumerate(lm_views):
        k_m = np.array([[f_true[cam_ids[vi]], 0.0, pp[0]], [0.0, f_true[cam_ids[vi]], pp[1]], [0.0, 0.0, 1.0]])
        lm_xy[vi_idx], _ = project_points(v_true, w_true[vi], k_m)

    # Perturb initial camera poses, points, focal lengths, and GNM placement.
    r_init = Ro.from_rotvec(rng.normal(scale=0.015, size=(n_views, 3))).as_matrix() @ w_true[:, :3, :3]
    t_init = w_true[:, :3, 3] + rng.normal(scale=4.0, size=(n_views, 3))
    x_init = x_true + rng.normal(scale=3.0, size=x_true.shape)
    f_init = f_true * np.array([0.96, 1.04])
    a_init = np.eye(3, dtype=np.float64)
    g0_init = np.zeros(3, dtype=np.float64)

    res = joint_head_bundle_adjustment(
        r_init,
        t_init,
        x_init,
        f_init,
        cam_ids,
        obs_v,
        obs_p,
        obs_xy,
        principal_point=pp,
        landmark_views=lm_views,
        landmark_xy=lm_xy,
        landmark_sigma=lm_sigma,
        template_landmarks=template_lm,
        identity_basis_landmarks=id_basis,
        initial_A=a_init,
        initial_g0=g0_init,
        iters=25,
        identity_prior_weight=0.05,
        focal_prior_sigma=0.5,
    )
    assert np.median(res["err"]) < 0.05
    assert np.median(res["landmark_err"]) < 0.15
    assert np.allclose(res["f"], f_true, rtol=0.03)
    assert np.linalg.norm(res["z"] - z_true) < 0.25


def test_recalibrate_upright_frame_and_warp_splat_cloud():
    w_upright, cam_ids = _orbit_cameras(12, 4, radius=900.0)
    tilt = Ro.from_euler("xz", [14.0, -9.0], degrees=True).as_matrix()
    # Tilt the solved world frame relative to true gravity.
    r_tilted = w_upright[:, :3, :3] @ tilt.T
    t_tilted = w_upright[:, :3, 3].copy()
    rng = np.random.default_rng(9)
    x_upright = rng.uniform([-80.0, -100.0, -80.0], [80.0, 100.0, 80.0], size=(200, 3))
    x_tilted = x_upright @ tilt.T
    # In upright capture coords, GNM nose points along -Z and +Y is down, so A = tilt * diag([1, -1, 1])?
    # Check recalibrate convention: axis_n aligns with Af @ [0, -1, 0] (+Y down -> Af @ [0, -1, 0] = [0, 1, 0]),
    # and forward aligns with Af @ [0, 0, -1] (+Z -> Af @ [0, 0, -1] = [0, 0, 1]).
    af_upright = np.diag([1.0, -1.0, -1.0])
    a_tilted = tilt @ af_upright

    out = recalibrate_upright_frame(
        r_tilted,
        t_tilted,
        x_tilted,
        np.array([1400.0, 1400.0]),
        cam_ids,
        a_tilted,
        np.zeros(3),
        np.zeros(4),
        level_indices=np.arange(12),
        reference_points=x_upright,
    )
    assert out["orbit_plane_rms"] < 1e-6
    assert np.isclose(out["height_scale"], 1.0, atol=1e-4)
    # Level camera centers after recalibration must lie on a constant-Y horizontal plane.
    w_cal = out["W"][:12]
    c_cal = -np.einsum("nba,nb->na", w_cal[:, :3, :3], w_cal[:, :3, 3])
    assert np.std(c_cal[:, 1]) < 1e-4

    # Verify MLS warp recovers an exact known similarity transform on points and splats.
    src = rng.uniform(-100.0, 100.0, size=(300, 3))
    rot_w = Ro.from_euler("xyz", [12.0, -18.0, 7.0], degrees=True).as_matrix()
    scale_w = 1.15
    shift_w = np.array([10.0, -15.0, 8.0])
    dst = scale_w * (src @ rot_w.T) + shift_w

    query = rng.uniform(-60.0, 60.0, size=(40, 3))
    warped, jacs, _ = warp_points_mls(query, src, dst, k=48, workers=1)
    expected = scale_w * (query @ rot_w.T) + shift_w
    assert np.allclose(warped, expected, atol=1e-3)
    assert np.allclose(jacs, scale_w * rot_w, atol=1e-3)

    q_wxyz = np.tile([1.0, 0.0, 0.0, 0.0], (40, 1)).astype(np.float32)
    s_in = np.tile([2.0, 1.0, 0.5], (40, 1)).astype(np.float32)
    x_c, q_c, s_c = warp_splat_cloud(query, q_wxyz, s_in, src, dst, k=48, workers=1)
    assert np.allclose(x_c, expected, atol=1e-3)
    assert np.allclose(np.sort(s_c, axis=1), np.sort(s_in * scale_w, axis=1), atol=1e-2)
    assert q_c.shape == (40, 4)


def test_triangulate_fit_similarity_and_head_fit():
    v_template, tris = _uv_sphere(16, 28, radius=95.0)
    n_verts = len(v_template)
    vn = v_template / np.linalg.norm(v_template, axis=1, keepdims=True)
    # Two synthetic identity modes: radial scale + horizontal width stretch.
    id_basis = np.stack(
        (
            vn * 6.0,
            np.column_stack((vn[:, 0] * 8.0, np.zeros(n_verts), -vn[:, 2] * 4.0)),
        ),
        axis=0,
    )
    z_true = np.array([0.75, -0.55], dtype=np.float64)
    s_true = 1.06
    r_true = Ro.from_euler("xyz", [4.0, -6.0, 2.0], degrees=True).as_matrix()
    t_true = np.array([5.0, -3.0, 7.0], dtype=np.float64)

    v_true_gnm = (v_template + np.tensordot(z_true, id_basis, axes=1)) @ (s_true * r_true).T + t_true
    # Add a smooth local cheek/forehead bump on the front (-Z) to test Laplacian skin correction.
    bump = 2.0 * np.exp(-((v_true_gnm[:, 0] ** 2 + v_true_gnm[:, 1] ** 2) / (50.0**2))) * (
        v_true_gnm[:, 2] < -25.0
    )
    v_true_skin = v_true_gnm + bump[:, None] * (vn @ r_true.T)
    n_true_skin = vn @ r_true.T

    w_all, _ = _orbit_cameras(10, 4, radius=950.0)
    k_all = np.tile(np.array([[1400.0, 0.0, 360.0], [0.0, 1400.0, 360.0], [0.0, 0.0, 1.0]]), (len(w_all), 1, 1))

    # Choose 36 landmarks distributed across the sphere.
    lm = np.linspace(1, n_verts - 2, 36, dtype=np.int64)
    lm_views = np.arange(len(w_all), dtype=np.int64)
    lm_xy = np.stack([project_points(v_true_gnm[lm], w_all[i], k_all[i])[0] for i in lm_views], axis=0)
    lm_sig = np.full((len(lm_views), len(lm)), 0.5, dtype=np.float64)

    tri_pts = triangulate_landmarks(w_all, k_all, lm_views, lm_xy, lm_sig)
    assert np.max(np.linalg.norm(tri_pts - v_true_gnm[lm], axis=1)) < 1e-4

    s_est, r_est, t_est = fit_similarity(v_template[lm], tri_pts)
    assert np.isclose(s_est, s_true, rtol=0.1)
    assert r_est.shape == (3, 3) and t_est.shape == (3,)

    # Build a dense surface point cloud on the true skin mesh triangles (matching real splat skin density).
    from gaussian_head.mesh.surface import normals as mesh_normals

    assert np.all((mesh_normals(v_template, tris) * vn).sum(axis=1) > 0.95)
    rng = np.random.default_rng(5)
    tri_ids = rng.integers(0, len(tris), size=12000)
    u_b = np.sqrt(rng.random(12000))
    v_b = rng.random(12000)
    bary = np.column_stack((1.0 - u_b, u_b * (1.0 - v_b), u_b * v_b))
    dense_skin_pts = np.einsum("ni,nic->nc", bary, v_true_skin[tris[tri_ids]])
    dense_skin_nrm = np.einsum("ni,nic->nc", bary, n_true_skin[tris[tri_ids]])
    dense_skin_nrm /= np.linalg.norm(dense_skin_nrm, axis=1, keepdims=True)

    # Test thinning on noisy skin cloud.
    noisy_pts = dense_skin_pts + rng.normal(scale=0.15, size=dense_skin_pts.shape)
    thinned_p, thinned_n = thin_skin_cloud(
        noisy_pts, dense_skin_nrm, subsample=8000, query_count=1500, k=24, radius=10.0, min_neighbors=6, workers=1
    )
    assert len(thinned_p) > 800
    assert thinned_p.shape == thinned_n.shape

    groups = {
        "skin": np.ones(n_verts, dtype=bool),
        "skin_exterior": np.ones(n_verts, dtype=bool),
    }
    fitted = fit_gnm_head_from_capture(
        v_template,
        tris,
        groups,
        id_basis,
        w_all,
        k_all,
        lm,
        lm_views,
        lm_xy,
        lm_sig,
        dense_skin_pts,
        dense_skin_nrm,
        iters=12,
        identity_prior=0.1,
        apply_skin_correction=True,
        residual_weight=1.0,
        laplacian_weight=4.0,
        workers=1,
    )
    err_gnm = np.median(np.linalg.norm(fitted["gnm"] - v_true_gnm, axis=1))
    err_final = np.median(np.linalg.norm(fitted["v"] - v_true_skin, axis=1))
    assert err_gnm < 1.0, f"Expected GNM fit median error < 1 mm, got {err_gnm:.3f}"
    assert err_final < 0.6, f"Expected skin-corrected median error < 0.6 mm, got {err_final:.3f}"
    # Verify Laplacian correction specifically improves the bumped patch.
    bump_mask = bump > 0.8
    assert np.mean(np.abs(fitted["v"][bump_mask] - v_true_skin[bump_mask])) < np.mean(
        np.abs(fitted["gnm"][bump_mask] - v_true_skin[bump_mask])
    )
    # Direct test of solve_laplacian_normal_correction on clean displacement.
    corr_v, corr_f = solve_laplacian_normal_correction(
        v_true_gnm, tris, np.ones(n_verts, bool), dense_skin_pts, dense_skin_nrm, residual_weight=1.0, laplacian_weight=2.0, workers=1
    )
    assert np.max(corr_f[bump_mask]) > 0.8
    assert corr_v.shape == v_true_gnm.shape


def test_silhouettes_outlines_and_headroom():
    w_all, _ = _orbit_cameras(8, 0, radius=900.0)
    k_all = np.tile(np.array([[700.0, 0.0, 128.0], [0.0, 700.0, 128.0], [0.0, 0.0, 1.0]]), (8, 1, 1))
    # Synthetic bright background (220) with a dark centered disc of radius 70 px representing head+hair.
    yy, xx = np.mgrid[0:256, 0:256]
    disc = ((xx - 128.0) ** 2 + (yy - 128.0) ** 2) <= 70.0**2
    rgb = np.full((8, 256, 256, 3), 220, dtype=np.uint8)
    rgb[:, disc] = 80
    mattes = np.zeros((8, 256, 256), dtype=np.uint8)

    sils = extract_skin_silhouettes(rgb, mattes, view_indices=range(8))
    assert len(sils) == 8
    assert sils[0][128, 128] > 0 and sils[0][5, 5] == 0

    outlines = extract_profile_outlines(rgb, mattes, w_all, view_indices=range(8))
    assert len(outlines) >= 2

    # A point at y=-60 mm moving along -Y (upward) hits the disc top edge at y ~= -90 mm -> ~30 mm headroom.
    pts = np.array([[0.0, -60.0, 0.0]], dtype=np.float64)
    nrm = np.array([[0.0, -1.0, 0.0]], dtype=np.float64)
    hr = compute_headroom(pts, nrm, w_all, k_all, range(8), sils, max_mm=60.0, step_mm=2.0)
    assert 20.0 <= hr[0] <= 40.0

