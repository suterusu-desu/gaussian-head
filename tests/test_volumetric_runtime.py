"""CPU unit tests for the full volumetric 3DGS runtime and multi-stage training modules."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from gaussian_head_actor import cli
from gaussian_head_actor.volumetric import (
    AssetContext,
    VolumetricController,
    alma,
    cases,
    closure,
    file_sha256,
    make_stage_cam,
    play,
    portrait,
    portrait_base,
    rotate,
    sustained,
)
from gaussian_head_actor.volumetric.base_rig import (
    cage_weight,
    polar_decompose_3x3,
    quat_to_rotmat,
    rodrigues,
    rotmat_to_quat,
    so3_log,
)
from gaussian_head_actor.volumetric.optics import bundle, in_material
from gaussian_head_actor.volumetric.train import (
    PIPELINE_STAGES,
    SplitSpec,
    freespace_crit,
    fullres_dssim,
    percept,
    radius_loss,
    robust,
    snap_to_triangles,
)


def test_asset_context_json_and_hash_guard(tmp_path: Path) -> None:
    cal_file = tmp_path / "cal" / "sample.npz"
    cal_file.parent.mkdir(parents=True)
    np.savez(cal_file, v=np.arange(4, dtype=np.float32))
    digest = file_sha256(cal_file)

    cfg_path = tmp_path / "runtime.json"
    cfg_path.write_text(
        json.dumps(
            {
                "asset_root": str(tmp_path),
                "checkpoint": "ckpt/response.pt",
                "actions": "ctrl/actions.npz",
                "verify_data_hashes": True,
                "calibration": {"sample_cal": "cal/sample.npz"},
            }
        ),
        encoding="utf-8",
    )

    ctx = AssetContext.from_json(cfg_path)
    resolved = ctx.resolve_calibration("sample_cal")
    assert resolved == cal_file.resolve()
    ctx.check_hash(resolved, digest, label="sample_cal")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ctx.check_hash(resolved, "0" * 64, label="sample_cal")


def test_base_rig_rotation_and_polar_invariants() -> None:
    torch.manual_seed(7)
    aa = torch.randn(32, 3) * 0.6
    R = rodrigues(aa)
    eye = torch.eye(3).expand_as(R)
    assert torch.allclose(R @ R.transpose(-1, -2), eye, atol=1e-5)
    assert torch.allclose(so3_log(R), aa, atol=1e-4)

    q = rotmat_to_quat(R)
    R2 = quat_to_rotmat(q)
    assert torch.allclose(R2, R, atol=1e-5)

    S = torch.diag_embed(torch.tensor([[1.2, 0.85, 1.05]]).expand(32, 3))
    U, _ = polar_decompose_3x3(R @ S)
    assert torch.allclose(U @ U.transpose(-1, -2), eye, atol=1e-4)

    pts = torch.tensor([[4.0, -55.0, -70.0], [4.0, 20.0, -90.0], [4.0, -10.0, 20.0]])
    cw = cage_weight(pts)
    assert cw.shape == (3,)
    assert cw[0] < 0.05 and cw[1] > 0.90


def test_snell_corneal_ray_bundle_physics_and_jacobian() -> None:
    I = torch.eye(3, dtype=torch.float64)
    v = torch.nn.functional.normalize(torch.tensor([[0.12, -0.06, -1.0]], dtype=torch.float64), dim=-1)
    d = torch.tensor([[180.0]], dtype=torch.float64)
    R = torch.tensor([[7.8]], dtype=torch.float64)
    ior = torch.tensor([[1.376]], dtype=torch.float64)
    pts = torch.tensor(
        [
            [0.2, 0.1, -4.5],
            [1.8, -1.1, -4.2],
            [-2.2, 1.4, -3.9],
            [0.5, 2.0, -4.1],
        ],
        dtype=torch.float64,
    )
    app, jac, normal, slope, residual = bundle(pts, v.expand_as(pts), d.expand(4, 1), R.expand(4, 1), ior.expand(4, 1), I, iterations=7)
    assert torch.isfinite(app).all() and torch.isfinite(jac).all()
    assert residual.max().item() < 1e-6

    # Verify Snell's law at the corneal entry point R * normal
    hit = R * normal
    cam = d * v
    v_air = torch.nn.functional.normalize(cam - hit, dim=-1)
    v_int = torch.nn.functional.normalize(hit - pts, dim=-1)
    sin_i = torch.cross(normal, v_air, dim=-1).norm(dim=-1)
    sin_t = torch.cross(normal, v_int, dim=-1).norm(dim=-1)
    assert torch.allclose(sin_i, ior[:, 0] * sin_t, atol=1e-5)

    # Verify analytical Jacobian matches central finite differences
    eps = 1e-5
    for dim in range(3):
        delta = torch.zeros_like(pts)
        delta[:, dim] = eps
        app_p = bundle(pts + delta, v.expand_as(pts), d.expand(4, 1), R.expand(4, 1), ior.expand(4, 1), I, iterations=7)[0]
        app_m = bundle(pts - delta, v.expand_as(pts), d.expand(4, 1), R.expand(4, 1), ior.expand(4, 1), I, iterations=7)[0]
        num = (app_p - app_m) / (2.0 * eps)
        assert torch.allclose(jac[:, :, dim], num, atol=1e-4, rtol=1e-3)

    # Verify in_material inverse projection is finite
    n = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float64).expand_as(pts)
    b = torch.full((4, 1), 4.2, dtype=torch.float64)
    axial = torch.full((4, 1), 0.72, dtype=torch.float64)
    real_p, J_in = in_material(pts, n, R.expand(4, 1), ior.expand(4, 1), b, axial, I)
    assert torch.isfinite(real_p).all() and torch.isfinite(J_in).all()


def test_scores_and_portrait_presentation() -> None:
    s_play = play()
    s_rot = rotate()
    s_sus = sustained()
    s_alma_b = alma(reversal="balanced")
    s_alma_m = alma(reversal="measured")
    s_close = closure()

    assert len(s_play.seq) > 1000
    assert len(s_rot.seq) > 1000
    assert len(s_sus.seq) > 300
    assert len(s_alma_b.seq) == len(s_alma_m.seq) == 2340
    assert len(s_close.seq) > 1000
    assert "rest" in cases() and "blink" in cases() and "grin" in cases()

    W, K = make_stage_cam(15.0, -5.0, res=720, zoom=1.0, device="cpu")
    assert W.shape == (4, 4) and K.shape == (3, 3)
    x = torch.tensor([[4.0, 0.0, -80.0], [4.0, 160.0, -20.0]], dtype=torch.float32)
    bg = torch.tensor([0.16, 0.17, 0.19], dtype=torch.float32)
    c = torch.ones((2, 3), dtype=torch.float32) * 0.7
    o = torch.ones((2,), dtype=torch.float32) * 0.9
    f = portrait_base(x, W)
    assert f[0] > 0.95 and f[1] < 0.25
    c3, o3 = portrait(x, W, bg, c, o, mode=3)
    assert torch.isfinite(c3).all() and torch.isfinite(o3).all() and o3[1] < o3[0]


def test_volumetric_controller_synthetic_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    xr = (rng.normal(0.0, 0.1, size=(68, 383))).astype(np.float32)
    names = np.asarray([f"ch_{i:02d}" for i in range(68)])
    keys = [
        "blink", "squeeze", "squint", "smile_eye", "up", "down", "wide",
        "right", "left", "high", "low", "jaw_mid", "jaw_full", "closed",
        "teeth", "grin", "laugh", "kiss", "oh", "wrath", "curl", "clench",
    ]
    data = {k: rng.normal(0.0, 0.1, size=(383,)).astype(np.float32) for k in keys}
    data["xr"] = xr
    data["names"] = names
    data["frontalis"] = np.asarray(True)
    data["pressure_codes"] = np.zeros((4, 18), dtype=np.float32)
    data["fiber_metric"] = np.zeros((2, 100, 100), dtype=np.float32)
    data["canthus_poses"] = np.zeros((6, 385), dtype=np.float32)
    data["quiet_brow"] = np.zeros((10, 3), dtype=np.float32)
    data["lip_pressure"] = np.zeros((182,), dtype=np.float32)

    actions_path = tmp_path / "actions.npz"
    np.savez(actions_path, **data)

    ctrl = VolumetricController(actions_path, muscles=True)
    e0, g0 = ctrl()
    assert e0.shape == (596,) and g0.shape == (2,)
    assert np.allclose(e0[:583], 0.0) and np.allclose(g0, 0.0)

    e1, g1 = ctrl(blink=1.0, jaw=0.79, smile=0.8, gaze_x=20.0, gaze_y=-10.0)
    assert e1.shape == (596,) and np.isfinite(e1).all()
    assert np.allclose(g1, [20.0, -10.0])

    # Asymmetric OpenXR gaze produces 2-eye vergence (2, 2)
    w = np.zeros(68, dtype=np.float32)
    w[16] = 0.8  # left eye gaze
    w[19] = 0.5  # right eye opposing gaze
    ex, gx = ctrl.openxr(w)
    assert ex.shape == (596,) and gx.shape == (2, 2) and np.isfinite(ex).all()


def test_training_helpers_and_material_cu() -> None:
    # Exact closest-simplex check
    V = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float32)
    F_idx = np.array([[0, 1, 2]], dtype=np.int64)
    pts = np.array([[0.5, 0.5, 1.5], [3.0, 0.0, 0.0]], dtype=np.float32)
    dist, bary = snap_to_triangles(pts, V, F_idx, np.array([[0], [0]], dtype=np.int64))
    assert np.allclose(dist[:, 0], [1.5, 1.0], atol=1e-5)
    assert np.allclose(bary[0, 0], [0.5, 0.25, 0.25], atol=1e-5)
    assert np.allclose(bary[1, 0], [0.0, 1.0, 0.0], atol=1e-5)

    # Split disjointness guard
    sp = SplitSpec()
    assert len(set(sp.neutral_train().tolist()) & set(sp.neutral_check)) == 0
    valid = np.arange(80)
    assert len(set(sp.stereo_train(valid).tolist()) & set(sp.stereo_check(valid).tolist())) == 0
    assert len(PIPELINE_STAGES) == 10

    # Photometric losses sanity
    a = torch.rand(64, 64, 3)
    b = (a + 0.05).clamp(0.0, 1.0)
    assert fullres_dssim(a, a).item() < 1e-6
    assert percept(a, b).item() > 0.0
    assert radius_loss(a, b).item() >= 0.0
    assert freespace_crit(a, b).item() > 0.0
    assert robust(torch.tensor(0.0)).abs().item() < 1e-6

    # CUDA translation unit bundled in package
    cu = Path(__file__).resolve().parents[1] / "gaussian_head_actor" / "volumetric" / "accel" / "material.cu"
    src = cu.read_text(encoding="utf-8")
    for kernel in ("orient_field", "skin", "parent_delta", "face_properties"):
        assert f"KERNEL void {kernel}(" in src

    # CLI stage listing works on CPU
    res = cli.execute(cli.build_parser().parse_args(["volumetric-stages"]))
    assert len(res["stages"]) == 10
