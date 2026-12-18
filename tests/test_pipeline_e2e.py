"""End-to-end differentiable pipeline, verification, manifest, studio, and CLI tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from gaussian_head.cli import build_parser, execute
from gaussian_head.dataset import load_capture, make_synthetic_rig
from gaussian_head.fit import fit_capture
from gaussian_head.losses import (
    fullres_dssim,
    highfreq_radius_loss,
    luminance_highpass,
    perceptual_photo_loss,
    sobel_edge_loss,
)
from gaussian_head.manifest import doctor, init_project, inspect_project, load_manifest
from gaussian_head.model import (
    ExpressionResponse,
    VolumetricGaussianHead,
    load_checkpoint,
    save_checkpoint,
)
from gaussian_head.rig import PART_HAIR, PART_SKIN
from gaussian_head.studio import build_external_command
from gaussian_head.train import calibrate_controls, shield_subspace, train_canonical, train_response
from gaussian_head.verify import (
    amplified_diff_rgb,
    audit_anatomical_band_motion,
    make_pinhole_camera,
)


def _run_cli(argv: list[str]) -> dict:
    return execute(build_parser().parse_args(argv))


def test_manifest_fail_closed_and_doctor(tmp_path: Path) -> None:
    proj_dir = tmp_path / "head-study"
    info = init_project(proj_dir, name="Study 01")
    manifest_path = Path(info["manifest"])
    root, mpath, data = load_manifest(proj_dir)
    assert root == proj_dir.resolve()
    assert mpath == manifest_path
    assert data["format"] == "gaussian-head.project/1"
    assert data["mode"] == "native"
    insp = inspect_project(proj_dir)
    assert insp["all_declared_files_present"] is True

    # Path traversal outside project root must fail closed on load_manifest.
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw["controls"] = "../../escape.npz"
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes project root"):
        load_manifest(proj_dir)

    env = doctor()
    assert env["python"]
    assert env["packages"]["numpy"]
    assert env["packages"]["torch"]


def test_photometric_losses_zero_at_match_and_differentiable() -> None:
    torch.manual_seed(3)
    target = torch.rand(24, 24, 3, dtype=torch.float32)
    pred = (target + 0.08 * torch.randn_like(target)).clamp(0.0, 1.0).detach().requires_grad_(True)

    assert float(fullres_dssim(target, target).item()) < 1e-6
    assert float(sobel_edge_loss(target, target).item()) < 1e-6
    assert float(perceptual_photo_loss(target, target).item()) < 1e-6
    assert float(highfreq_radius_loss(target, target).item()) < 1e-6
    assert luminance_highpass(target).shape == (24, 24)

    loss = perceptual_photo_loss(pred, target) + highfreq_radius_loss(pred, target)
    assert float(loss.item()) > 0.0
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_response_neutral_exact_zero_hair_lock_skin_tangent_lock_and_checkpoint_roundtrip(
    tmp_path: Path,
) -> None:
    rig = make_synthetic_rig(device="cpu")
    head = VolumetricGaussianHead.seed_from_rig(rig, splats_per_tri=2, seed=21)
    resp = ExpressionResponse(
        head,
        ranks=(4, 4, 4, 4),
        lock_skin_tangents=True,
        with_cornea=True,
        with_finish=True,
        with_strain=True,
    )
    W_np, _ = make_pinhole_camera(yaw_deg=0.0, distance_mm=240.0, width=32, height=32)
    W_t = torch.as_tensor(W_np, dtype=torch.float32)
    e0 = torch.zeros(rig.expr_dim, dtype=torch.float32)
    g0 = torch.zeros(2, dtype=torch.float32)

    # Exact-zero residual at neutral (freshly initialized charts/finish/strain).
    V0, _, _ = rig.forward(e0, g0, slide_lids=True, rigid_teeth=True)
    V0 = V0 - head.zero_slide_adj
    V_cor, (disp, dr, ds, dlogit, dc), _ = resp.correct(V0, e0)
    assert float((V_cor - V0).abs().max().item()) < 1e-6
    assert float(disp.abs().max().item()) < 1e-6
    assert float(dr.abs().max().item()) < 1e-6
    assert float(ds.abs().max().item()) < 1e-6
    assert float(dlogit.abs().max().item()) < 1e-6
    assert float(dc.abs().max().item()) < 1e-6

    # Perturb detail weights to verify skin tangent pore-lock zeroes (du, dv) in local material frame.
    with torch.no_grad():
        for b in resp.branches:
            b.detail.fill_(0.5)
    e_smile = torch.zeros(rig.expr_dim)
    e_smile[4] = 1.0
    V_sm, _, _ = rig.forward(e_smile, g0, slide_lids=True, rigid_teeth=True)
    _, (disp_sm, *_), _ = resp.correct(V_sm - head.zero_slide_adj, e_smile)
    # Transform disp_sm back into triangle local frame R_c^T @ disp_sm -> (du, dv) == 0 on PART_SKIN.
    R_c_b = rig.R_c[head.binding]
    local_disp = (R_c_b.transpose(-1, -2) @ disp_sm.unsqueeze(-1)).squeeze(-1)
    skin_mask = head.part_id == PART_SKIN
    assert float(local_disp[skin_mask, :2].abs().max().item()) < 1e-6

    # Rigid PART_HAIR lock: zero position/covariance drift under full blink + jaw.
    e_act = torch.zeros(rig.expr_dim)
    e_act[0] = 1.0
    e_act[3] = 1.0
    ev_rest, _ = resp.forward_field(e0, g0, W_t)
    ev_act, _ = resp.forward_field(e_act, g0, W_t)
    hair_mask = head.part_id == PART_HAIR
    assert torch.any(hair_mask)
    assert float((ev_act.positions[hair_mask] - ev_rest.positions[hair_mask]).abs().max().item()) < 1e-6

    # Atomic checkpoint save/load round-trip reproduces identical fields.
    ck_path = tmp_path / "roundtrip.pt"
    save_checkpoint(ck_path, head, resp, meta={"note": "roundtrip"})
    head2, resp2, meta2 = load_checkpoint(ck_path, device="cpu")
    assert resp2 is not None and meta2["note"] == "roundtrip"
    ev_rt, _ = resp2.forward_field(e_act, g0, W_t)
    assert torch.allclose(ev_act.positions, ev_rt.positions, atol=1e-5)
    assert torch.allclose(ev_act.covariances, ev_rt.covariances, atol=1e-5)
    assert torch.allclose(ev_act.colors, ev_rt.colors, atol=1e-5)


def test_anti_blindfold_catches_rogue_skin_hairline_jump() -> None:
    """Negative test: rogue PART_SKIN splat jumping > 0.10 mm in the hairline band MUST fail."""
    x_rest = np.array(
        [
            [0.0, -50.0, -25.0],  # upper forehead skin in hairline band
            [0.0, 10.0, -55.0],   # cheek skin outside hairline band
        ],
        dtype=np.float32,
    )
    x_blink = x_rest.copy()
    x_blink[0, 1] += 2.5  # rogue 2.5 mm blink jump on PART_SKIN!
    part_ids = np.array([PART_SKIN, PART_SKIN], dtype=np.int64)
    res = audit_anatomical_band_motion(
        x_rest,
        x_blink,
        part_ids,
        max_disp_mm_limit=0.10,
        max_disp_px_limit=0.25,
    )
    assert not res.passed
    assert res.max_disp_mm >= 2.4
    assert res.max_disp_px > 0.25

    # Amplified diff rejects mismatched shapes cleanly.
    a = np.zeros((16, 16, 3), dtype=np.uint8)
    b = np.full((16, 16, 3), 20, dtype=np.uint8)
    d = amplified_diff_rgb(a, b, gain=6.0)
    assert int(d.max()) == 120
    with pytest.raises(ValueError):
        amplified_diff_rgb(a, np.zeros((8, 8, 3), dtype=np.uint8))


def test_full_end_to_end_pipeline_and_cli(tmp_path: Path) -> None:
    """Exercises the complete pipeline:
    init-synthetic -> fit -> train-canonical (with subdivision) -> train-response ->
    calibrate-controls -> verify --render -> studio --test.
    """
    proj_dir = tmp_path / "project"
    cap_dir = proj_dir / "data" / "capture"
    ck_canon = proj_dir / "checkpoints" / "canonical.pt"
    ck_resp = proj_dir / "checkpoints" / "response.pt"
    actions_npz = proj_dir / "controls" / "actions.npz"

    # 1. Synthetic project + capture init via CLI.
    syn_out = _run_cli(["init-synthetic", str(proj_dir), "--resolution", "24"])
    assert Path(syn_out["manifest"]).is_file()
    ds = load_capture(cap_dir)
    assert ds.num_frames == 12 and ds.width == 24 and ds.height == 24

    # 2. Fit GNM expression & gaze tracks (perturb initial expr first so fitter genuinely reduces error).
    cam = dict(np.load(cap_dir / "cameras.npz", allow_pickle=False))
    gt_expr = cam["expr"].copy()
    rig_tmp = make_synthetic_rig(device="cpu")
    lm_idx = np.arange(rig_tmp.num_vertices, dtype=np.int64)
    lm_xy = np.zeros((ds.num_frames, len(lm_idx), 2), dtype=np.float32)
    with torch.no_grad():
        for i in range(ds.num_frames):
            V, _, _ = rig_tmp.forward(torch.as_tensor(gt_expr[i]), torch.zeros(2), slide_lids=False, rigid_teeth=True)
            W_t = torch.as_tensor(cam["W"][i])
            K_t = torch.as_tensor(cam["K"][i])
            p = V @ W_t[:3, :3].T + W_t[:3, 3]
            lm_xy[i] = ((p @ K_t.T)[:, :2] / p[:, 2:3].clamp_min(1.0)).numpy()
    np.savez(
        cap_dir / "landmarks_glr729.npz",
        landmark_indices=lm_idx,
        xy=lm_xy,
        sig=np.full((ds.num_frames, len(lm_idx)), 1.5, dtype=np.float32),
        ok=np.ones(ds.num_frames, dtype=bool),
    )
    cam["expr"] = np.zeros_like(gt_expr)
    np.savez(cap_dir / "cameras.npz", **cam)
    meta = json.loads((cap_dir / "capture.json").read_text(encoding="utf-8"))
    meta["landmarks_file"] = "landmarks_glr729.npz"
    (cap_dir / "capture.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    fit_res = _run_cli(["fit", str(proj_dir), "--capture", str(cap_dir), "--backend", "torch", "--steps", "40", "--device", "cpu"])
    assert fit_res["reproj_px_after"] < fit_res["reproj_px_before"]
    assert (cap_dir / "gnm_v4_fits.npz").is_file()

    # 3. Stage 1 Canonical volumetric 3DGS training with mid-training adjoint subdivision.
    c_res = _run_cli(
        [
            "train-canonical",
            str(proj_dir),
            "--capture",
            str(cap_dir),
            "--epochs",
            "4",
            "--splats-per-tri",
            "1",
            "--subdivide-at",
            "2",
            "--max-splits",
            "6",
            "--device",
            "cpu",
        ]
    )
    assert ck_canon.is_file()
    assert c_res["splits_added"] > 0
    assert c_res["num_splats"] == 12 + c_res["splits_added"]
    assert c_res["train_loss_last_epoch"] <= c_res["train_loss_first_epoch"] + 0.05

    # Snapshot canonical x before Stage 2 to verify identity remains strictly frozen.
    head_before, _, _ = load_checkpoint(ck_canon, device="cpu")
    x_before = head_before.x.detach().clone()

    # 4. Stage 2 Articulated ExpressionResponse training (with CornealLens + Finish + Strain).
    r_res = _run_cli(
        [
            "train-response",
            str(proj_dir),
            "--capture",
            str(cap_dir),
            "--canonical",
            str(ck_canon),
            "--steps",
            "16",
            "--with-cornea",
            "--with-finish",
            "--with-strain",
            "--device",
            "cpu",
        ]
    )
    assert ck_resp.is_file()
    assert r_res["num_splats"] == c_res["num_splats"]
    head_after, resp_after, _ = load_checkpoint(ck_resp, device="cpu")
    assert resp_after is not None
    assert resp_after.lens is not None
    assert resp_after.finish is not None
    assert resp_after.strain is not None
    assert torch.allclose(head_after.x, x_before, atol=1e-6)

    # 5. Calibrate semantic controls + verify shield_subspace attenuates protected region.
    cal = _run_cli(
        [
            "calibrate-controls",
            str(proj_dir),
            "--fits",
            str(cap_dir / "gnm_v4_fits.npz"),
            "--capture",
            str(cap_dir),
        ]
    )
    assert actions_npz.is_file() and cal["num_channels"] >= 6
    coeff = np.ones(head_after.rig.expr_dim, dtype=np.float32)
    B_up = head_after.rig.B_exp_np[: head_after.rig.upper_face_mode_count]
    protected = np.array([9, 10, 11], dtype=np.int64)
    shielded = shield_subspace(coeff, B_up, protected, flex=0.025)
    disp_orig = np.linalg.norm(np.tensordot(coeff[: len(B_up)], B_up[:, protected], axes=1))
    disp_sh = np.linalg.norm(np.tensordot(shielded[: len(B_up)], B_up[:, protected], axes=1))
    assert disp_sh < disp_orig

    # 6. Anti-blindfold verify --render writes receipt + actual uncropped 0°/±30° 6× diff plates.
    v_res = _run_cli(["verify", str(proj_dir), "--render", "--resolution", "32", "--device", "cpu"])
    assert v_res["passed"] is True
    assert v_res["checks"]["cranial_blink_band_gate"] is True
    assert v_res["checks"]["raised_brow_blink_band_gate"] is True
    assert v_res["checks"]["dental_rigidity_gate"] is True
    plates = v_res["plates"]
    assert len(plates) == 2  # blink + jaw (each 3 yaws wide x 3 rows [rest, peak, 6x diff])
    for p_str in plates:
        p = Path(p_str)
        assert p.is_file()
        with Image.open(p) as im:
            assert im.size == (96, 96)

    # 7. Native studio --test renders live InferenceEngine frames and writes snapshot PNG + JSON.
    s_res = _run_cli(["studio", str(proj_dir), "--test", "--size", "32"])
    assert s_res["passed"] is True
    assert s_res["rendered_live_checkpoint"] is True
    assert s_res["num_splats"] == c_res["num_splats"]
    assert Path(s_res["saved_frame"]["image"]).is_file()
    assert Path(s_res["saved_frame"]["pose"]).is_file()

    # 8. External-stage adapter command construction check.
    ext_dir = tmp_path / "ext-bundle"
    ext_dir.mkdir()
    (ext_dir / "launch.py").write_text("print('ok')\n", encoding="utf-8")
    (ext_dir / "model.pt").write_bytes(b"pt")
    (ext_dir / "gaussian_head.json").write_text(
        json.dumps(
            {
                "format": "gaussian-head.project/1",
                "name": "External Test",
                "mode": "external-stage",
                "checkpoints": {"main": {"path": "model.pt"}},
                "default_checkpoint": "main",
                "external_stage": {
                    "python": sys.executable,
                    "studio_script": "launch.py",
                    "checkpoint_flag": "--model",
                },
            }
        ),
        encoding="utf-8",
    )
    ext_root, _, ext_data = load_manifest(ext_dir)
    cmd, cwd = build_external_command(ext_root, ext_data, checkpoint="main", test=True)
    assert cmd[0] == sys.executable and cwd == ext_root
    assert "--model" in cmd and "--test" in cmd
