"""Tests for camera-fixed SH albedo/lighting separation and take-light evaluation."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.spatial.transform import Rotation as Ro

from gaussian_head.mesh.albedo_solve import (
    SH_AMBIENT_UNIT,
    SH_DEGREE3_BASIS_COUNT,
    bake_diffuse_transfer,
    score_held_observations,
    sh_basis_deg3,
    sh_rotation_matrix,
    solve_camera_fixed_albedo_lighting,
)
from gaussian_head.mesh.takelight import (
    score_takelight_regions,
    sh_to_equirectangular,
    solve_pigment_closure,
)


def _icosphere_like(n_lat: int = 12, n_lon: int = 24):
    """Build a closed triangulated unit sphere with outward normals."""
    verts = [[0.0, 0.0, 1.0]]
    for i in range(1, n_lat):
        theta = np.pi * i / n_lat
        for j in range(n_lon):
            phi = 2.0 * np.pi * j / n_lon
            verts.append(
                [
                    np.sin(theta) * np.cos(phi),
                    np.sin(theta) * np.sin(phi),
                    np.cos(theta),
                ]
            )
    verts.append([0.0, 0.0, -1.0])
    v = np.asarray(verts, dtype=np.float64)
    tris = []
    # North cap
    for j in range(n_lon):
        tris.append([0, 1 + j, 1 + (j + 1) % n_lon])
    # Middle bands
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            tris.append([r0 + j, r1 + j, r1 + jn])
            tris.append([r0 + j, r1 + jn, r0 + jn])
    # South cap
    south = len(v) - 1
    last = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        tris.append([south, last + (j + 1) % n_lon, last + j])
    return v * 80.0, np.asarray(tris, dtype=np.int32)


def _mesh_adjacency(n_verts: int, tris: np.ndarray) -> csr_matrix:
    edges = np.vstack((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
    mat = csr_matrix(
        (np.ones(len(edges), dtype=np.float64), (edges[:, 0], edges[:, 1])),
        shape=(n_verts, n_verts),
    )
    mat = mat + mat.T
    mat.data[:] = 1.0
    return diags(1.0 / np.maximum(mat.sum(1).A1, 1.0)) @ mat


def test_sh_rotation_equivariance():
    rng = np.random.default_rng(42)
    dirs = rng.normal(size=(64, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    rot = Ro.from_euler("xyz", [27.0, -53.0, 19.0], degrees=True).as_matrix()
    m = sh_rotation_matrix(rot)
    assert m.shape == (SH_DEGREE3_BASIS_COUNT, SH_DEGREE3_BASIS_COUNT)
    lhs = sh_basis_deg3(dirs @ rot)
    rhs = sh_basis_deg3(dirs) @ m
    assert np.allclose(lhs, rhs, atol=1e-5, rtol=1e-5)


def test_camera_fixed_albedo_lighting_separation_and_glint_rejection():
    verts, tris = _icosphere_like(12, 24)
    n_verts = len(verts)
    transfer, ao = bake_diffuse_transfer(
        verts, tris, samples=96, normal_smooth=0, transfer_smooth=0, use_occlusion=True
    )
    assert transfer.shape == (n_verts, SH_DEGREE3_BASIS_COUNT)
    # Convex sphere should have nearly full hemispherical visibility (~1.0).
    assert np.median(ao) > 0.92

    # Synthetic spatially varying skin albedo and camera-fixed directional SH light.
    vn = verts / np.linalg.norm(verts, axis=1, keepdims=True)
    true_albedo = np.column_stack(
        (
            0.35 + 0.08 * vn[:, 0] + 0.04 * vn[:, 2],
            0.22 + 0.05 * vn[:, 0] - 0.03 * vn[:, 1],
            0.16 + 0.03 * vn[:, 2],
        )
    )
    true_light = np.zeros((SH_DEGREE3_BASIS_COUNT, 3), dtype=np.float64)
    true_light[0] = SH_AMBIENT_UNIT  # Neutral ambient unit matching solver gauge.
    true_light[1] = [0.65, 0.62, 0.58]  # +Y key
    true_light[3] = [-0.50, -0.48, -0.45]  # -X key
    true_light[4] = [0.20, 0.18, 0.16]

    rng = np.random.default_rng(7)
    train_level, train_high = [], []
    held_level, held_high = [], []
    # Level orbit (0 deg pitch) + high orbit (30 deg pitch) breaks vertical SH/albedo ambiguity.
    for orbit_name, pitch_deg, train_out, held_out in (
        ("level", 0.0, train_level, held_level),
        ("high", 30.0, train_high, held_high),
    ):
        pitch_rot = Ro.from_euler("x", pitch_deg, degrees=True).as_matrix()
        for idx, yaw_deg in enumerate(np.linspace(0.0, 340.0, 18)):
            rot = pitch_rot @ Ro.from_euler("y", yaw_deg, degrees=True).as_matrix()
            sh_rot = sh_rotation_matrix(rot.T)
            cam_n = vn @ rot.T
            vis = np.flatnonzero(cam_n[:, 2] < -0.25)
            irrad = np.maximum(transfer[vis] @ (sh_rot @ true_light), 0.08)
            rgb = true_albedo[vis] * irrad
            if idx % 3 != 0:
                glint = rng.random(len(vis)) < 0.05
                rgb = rgb.copy()
                rgb[glint] *= 2.4
                w = np.clip((-cam_n[vis, 2] - 0.25) / 0.75, 0.1, 1.0).astype(np.float32)
                train_out.append((vis, rgb.astype(np.float32), w, sh_rot))
            else:
                w = np.ones(len(vis), dtype=np.float32)
                held_out.append((vis, rgb.astype(np.float32), w, sh_rot))

    fit_mask = np.ones(n_verts, dtype=bool)
    solved = solve_camera_fixed_albedo_lighting(
        {"level": train_level, "high": train_high},
        transfer,
        fit_mask,
        n_verts,
        iters=14,
        refine_iters=4,
        max_fit_samples=n_verts,
        reg_degrees=(0.0, 0.1, 0.5, 2.0),
    )
    est_albedo = np.exp(solved["log_albedo"])
    rel_err = np.median(np.abs(est_albedo - true_albedo) / true_albedo)
    assert rel_err < 0.03, f"Expected <3% median albedo error, got {rel_err:.4f}"

    score = score_held_observations(
        held_level, transfer, solved["log_albedo"], solved["mass"], solved["lights"]["level"]
    )
    assert score["held_frames"] == len(held_level)
    assert score["log_mad"] < 0.02
    assert score["log_p90"] < 0.05


def test_sh_to_equirectangular_is_nonnegative_and_matches_ambient():
    sh_c = np.zeros((SH_DEGREE3_BASIS_COUNT, 3), dtype=np.float64)
    sh_c[0] = [SH_AMBIENT_UNIT, 2.0 * SH_AMBIENT_UNIT, 0.5 * SH_AMBIENT_UNIT]
    env = sh_to_equirectangular(sh_c, np.eye(4), height=32, width=64)
    assert env.shape == (32, 64, 3)
    assert env.dtype == np.float32
    assert np.all(env >= 0.0)
    assert np.allclose(env[..., 0], 1.0, atol=1e-4)
    assert np.allclose(env[..., 1], 2.0, atol=1e-4)
    assert np.allclose(env[..., 2], 0.5, atol=1e-4)


def test_score_takelight_regions_and_pigment_closure():
    n_px = 400
    rng = np.random.default_rng(11)
    take = rng.uniform(0.15, 0.55, size=(n_px, 3)).astype(np.float32)
    # Render differs only by an overall exposure factor of 0.5 -> after single exposure gain, dE76 == 0!
    render_exact = take * 0.5
    masks = {
        "face": np.arange(n_px) < 250,
        "ears": np.arange(n_px) >= 250,
    }
    exact_rep = score_takelight_regions(
        [(take, render_exact, masks)], region_names=("face", "ears")
    )
    assert np.isclose(exact_rep["exposure_gain"], 2.0, rtol=1e-4)
    assert exact_rep["face"]["deltaE76_mean"] < 1e-3
    assert exact_rep["ears"]["log_luminance_mad"] < 1e-4

    # Introduce a chromatic tint on the ears -> dE76 & chroma must detect it.
    render_tinted = render_exact.copy()
    render_tinted[masks["ears"], 0] *= 1.35
    tinted_rep = score_takelight_regions(
        [(take, render_tinted, masks)], region_names=("face", "ears")
    )
    assert tinted_rep["face"]["deltaE76_mean"] < 1e-3
    assert tinted_rep["ears"]["deltaE76_mean"] > 3.0
    assert tinted_rep["ears"]["chroma_mean"] > 2.0

    # Verify training-only pigment closure recovers a smooth regional residual.
    verts, tris = _icosphere_like(8, 16)
    n_verts = len(verts)
    adj = _mesh_adjacency(n_verts, tris)
    vn = verts / np.linalg.norm(verts, axis=1, keepdims=True)
    # Smooth synthetic log-RGB residual on the mesh + global +0.25 exposure offset.
    true_res = np.column_stack((0.12 * vn[:, 0], -0.06 * vn[:, 1], 0.08 * vn[:, 2]))
    idx = np.arange(n_verts, dtype=np.int32)
    err = true_res + 0.25
    w = np.ones(n_verts, dtype=np.float64)
    closure = solve_pigment_closure(
        n_verts,
        adj,
        [(idx, err, w)],
        reference_mask=np.ones(n_verts, dtype=bool),
        iterations=4,
        smooth_iters=4,
        wide_smooth_iters=0,
    )
    assert abs(closure["gain"] - 0.25) < 0.03
    assert np.median(np.abs(closure["residual"] - true_res)) < 0.04
    assert closure["weight"].shape == (n_verts,)
    assert np.all((closure["weight"] >= 0.0) & (closure["weight"] <= 1.0))
