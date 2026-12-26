"""Rig, deformation math, anatomical barriers, ocular optics, controls, and GNM v4 tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from gaussian_head_actor.controls import (
    CHANNELS,
    PAIRED_CONTROLS,
    PRESETS,
    SCORES,
    SemanticController,
    build_score,
    lower_lid_blink_curve,
    preset_channels,
    pulse,
)
from gaussian_head_actor.dataset import make_synthetic_rig
from gaussian_head_actor.fit import (
    build_glr729_landmark_weights,
    build_glr729_part_multipliers,
    cap_cam_to_gnm_w2c,
    cap_gaze_deg_to_gnm_rot4x3,
    compute_gnm_similarity_alignment,
    default_gnm_to_capture_transform,
    gnm_eye_rot_to_cap_gaze_deg,
)
from gaussian_head_actor.optics import (
    CornealLens,
    backproject_in_cornea,
    corneal_specular_lobe,
    eyelid_margin_ao,
    refract_ocular_gaussians,
    trace_corneal_bundle,
)
from gaussian_head_actor.rig import (
    GNMRig,
    PART_HAIR,
    PART_SKIN,
    PART_TEETH_LOWER,
    PART_TEETH_UPPER,
    STICKY_LOWER_LIP_GRID,
    STICKY_UPPER_LIP_GRID,
    blend_polar_frames,
    bounded_stretch,
    cranial_support_weight,
    det_3x3_closed,
    inv_3x3_closed,
    polar_decompose_3x3,
    quat_to_rotmat,
    rigidify_arch,
    rodrigues,
    rotmat_to_quat,
    so3_log,
    sticky_lips_seal,
    surface_polar_factors,
    triangle_frames,
)
from gaussian_head_actor.verify import audit_arch_rigidity, make_pinhole_camera

DEFAULT_GNM_V4_CACHE = Path.home() / ".cache" / "gnm" / "models" / "v4_0" / "gnm_head.npz"


def test_closed_form_3x3_inv_det_and_so3_roundtrip() -> None:
    torch.manual_seed(7)
    A = torch.eye(3).repeat(16, 1, 1) + 0.3 * torch.randn(16, 3, 3)
    A_inv = inv_3x3_closed(A)
    eye = torch.eye(3).expand_as(A)
    assert torch.allclose(A @ A_inv, eye, atol=1e-5)
    assert torch.allclose(det_3x3_closed(A), torch.linalg.det(A), atol=1e-5)

    aa = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1e-6, -2e-6, 1e-6],
            [0.3, -0.7, 0.4],
            [-1.2, 0.8, 0.5],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    R = rodrigues(aa)
    assert torch.allclose(R @ R.transpose(-1, -2), torch.eye(3).expand_as(R), atol=1e-5)
    assert torch.allclose(det_3x3_closed(R), torch.ones(len(aa)), atol=1e-5)
    aa_rec = so3_log(R)
    assert torch.allclose(aa_rec, aa, atol=1e-4)
    aa_rec.square().sum().backward()
    assert aa.grad is not None and torch.isfinite(aa.grad).all()


def test_quat_rotmat_roundtrip_all_shepperd_branches() -> None:
    angles = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [3.12, 0.02, 0.01],  # r00 dominant, trace < 0
            [0.01, 3.12, 0.02],  # r11 dominant, trace < 0
            [0.02, 0.01, 3.12],  # r22 dominant, trace < 0
            [0.8, -1.1, 0.6],
        ],
        dtype=torch.float32,
    )
    R = rodrigues(angles)
    q = rotmat_to_quat(R)
    R2 = quat_to_rotmat(q)
    assert torch.allclose(R, R2, atol=1e-5)


def test_polar_decompose_proper_rotation_and_autograd() -> None:
    torch.manual_seed(11)
    R_true = rodrigues(torch.randn(8, 3) * 0.7)
    S_raw = torch.randn(8, 3, 3) * 0.15
    S_true = torch.eye(3) + 0.5 * (S_raw + S_raw.transpose(-1, -2))
    F_mat = (R_true @ S_true).detach().requires_grad_(True)
    R_hat, S_hat = polar_decompose_3x3(F_mat)
    assert torch.allclose(R_hat, R_true, atol=1e-4)
    assert torch.allclose(R_hat @ S_hat, F_mat, atol=1e-4)
    assert torch.allclose(det_3x3_closed(R_hat), torch.ones(8), atol=1e-4)
    (R_hat.square().sum() + S_hat.square().sum()).backward()
    assert F_mat.grad is not None and torch.isfinite(F_mat.grad).all()

    # Improper reflection matrix (det < 0) should still yield proper det(R) = +1 via SVD fallback.
    F_refl = torch.diag(torch.tensor([-1.0, 1.0, 1.0])).unsqueeze(0)
    R_refl, _ = polar_decompose_3x3(F_refl)
    assert float(det_3x3_closed(R_refl)[0].item()) > 0.999


def test_surface_polar_factors_clamping_repeated_eigenvalues_and_jbs() -> None:
    V_rest = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [10.0, 10.0, 0.0],
        ],
        dtype=torch.float32,
    )
    F_idx = torch.tensor([[0, 1, 2], [1, 3, 2]], dtype=torch.long)
    E_c, _, R_c, _, _ = triangle_frames(V_rest, F_idx)
    E_c_inv = inv_3x3_closed(E_c)

    # Exact identity at rest + finite gradients at repeated eigenvalues (minor == major == 1).
    V_id = V_rest.clone().requires_grad_(True)
    J, U, _, minor, major = surface_polar_factors(V_id, F_idx, E_c_inv, R_c)
    assert torch.allclose(J, torch.eye(3).expand_as(J), atol=1e-5)
    assert torch.allclose(U, torch.eye(3).expand_as(U), atol=1e-5)
    assert torch.allclose(minor, torch.ones_like(minor), atol=1e-5)
    assert torch.allclose(major, torch.ones_like(major), atol=1e-5)
    J.square().sum().backward()
    assert V_id.grad is not None and torch.isfinite(V_id.grad).all()

    # Extreme stretch gets smoothly bounded by [0.48, 2.05].
    V_big = V_rest * 4.0
    J_big, _, _, _, major_big = surface_polar_factors(V_big, F_idx, E_c_inv, R_c)
    assert float(major_big.min().item()) > 3.9
    sv = torch.linalg.svdvals(J_big)
    assert float(sv.max().item()) <= 2.10
    assert float(bounded_stretch(torch.tensor(0.05)).item()) >= 0.45

    # Same-part JBS blending never bleeds across distinct parts.
    rig = make_synthetic_rig(device="cpu")
    for fi in range(rig.num_faces):
        valid = rig.nbr_mask_np[fi] > 0.5
        nbrs = rig.nbr_idx_np[fi][valid]
        assert np.all(rig.tri_part_np[nbrs] == rig.tri_part_np[fi])
    J_b, U_b = blend_polar_frames(J, U, torch.tensor([[0, 1], [1, 0]]), torch.tensor([[0.8, 0.2], [0.8, 0.2]]))
    assert torch.allclose(U_b @ U_b.transpose(-1, -2), torch.eye(3).expand_as(U_b), atol=1e-5)
    assert J_b.shape == (2, 3, 3)


def test_gnm_rig_cranial_lock_fk_lbs_rigid_teeth_dental_barrier_and_openxr() -> None:
    rig = make_synthetic_rig(device="cpu")

    # Continuous cranial gate: forehead/hairline locked to 0, brow live at 1.
    w_forehead = cranial_support_weight(torch.tensor([[0.0, -52.0, -30.0]]))
    w_brow = cranial_support_weight(torch.tensor([[0.0, -10.0, -55.0]]))
    assert float(w_forehead.item()) == 0.0
    assert float(w_brow.item()) > 0.99

    # Mode 0 has intentional rogue 6.5 mm hairline pull -> cranial attenuation eliminates it.
    e_blink = torch.zeros(rig.expr_dim)
    e_blink[0] = 1.0
    V_blink, _, _ = rig.forward(e_blink, torch.zeros(2))
    assert float((V_blink[0:3] - rig.V_rest[0:3]).norm(dim=-1).max().item()) < 1e-5
    # Eyelid vertices still move strongly.
    assert float((V_blink[9:12] - rig.V_rest[9:12]).norm(dim=-1).max().item()) > 5.0

    # Mode 1 brow raise stays live.
    e_brow = torch.zeros(rig.expr_dim)
    e_brow[1] = 1.0
    V_brow, _, _ = rig.forward(e_brow, torch.zeros(2))
    assert float((V_brow[6:9] - rig.V_rest[6:9]).norm(dim=-1).max().item()) > 4.0

    # Mode 3 jaw open has 2 mm shear noise -> rigidify_arch enforces exact SE(3) rigidity.
    e_jaw = torch.zeros(rig.expr_dim)
    e_jaw[3] = 1.0
    V_jaw, _, _ = rig.forward(e_jaw, torch.zeros(2), rigid_teeth=True)
    arch = audit_arch_rigidity(rig.V_rest_np, V_jaw.detach().numpy(), np.arange(16, 20))
    assert arch["passed"] and arch["max_nonrigid_mm"] < 1e-4

    # 4-joint FK + LBS: independent eye gaze rotates left eye without moving right eye or head.
    V_gaze, _, R_w = rig.forward(torch.zeros(rig.expr_dim), torch.tensor([[20.0, 0.0], [0.0, 0.0]]))
    assert float((V_gaze[32:35] - rig.V_rest[32:35]).norm(dim=-1).max().item()) > 1.5
    assert float((V_gaze[35:38] - rig.V_rest[35:38]).norm(dim=-1).max().item()) < 1e-5
    assert float((V_gaze[0:3] - rig.V_rest[0:3]).norm(dim=-1).max().item()) < 1e-5
    assert R_w.shape == (4, 3, 3)

    # C1 dental-arch exterior lip barrier: 0.000 mm shift at neutral, prevents lip penetration.
    V_neutral_bar = rig.slide_lips_over_dental_arch(rig.V_rest)
    assert float((V_neutral_bar - rig.V_rest).abs().max().item()) < 1e-5
    e_smile = torch.zeros(rig.expr_dim)
    e_smile[4] = 1.0
    V_smile_raw = rig.V_rest + (e_smile @ rig.B_exp).view(-1, 3)
    V_smile_bar = rig.slide_lips_over_dental_arch(V_smile_raw)
    # Barrier pushes retracted lower lip anteriorly (-Z) away from teeth.
    assert float((V_smile_bar[23:26, 2] - V_smile_raw[23:26, 2]).min().item()) < -1.0

    # Sticky lips seal pulls close upper/lower pairs together cleanly.
    V_pair = torch.tensor([[0.0, 34.0, -58.0], [0.0, 34.6, -58.0]], dtype=torch.float32)
    V_sealed = sticky_lips_seal(V_pair, torch.tensor([0]), torch.tensor([1]), gap_threshold_mm=1.5)
    assert float(abs(V_sealed[1, 1] - V_sealed[0, 1]).item()) < 0.25

    # OpenXR 68-channel routing through GNM PCA + pure eye-closure basis.
    names = ["eyes_closed_l", "eyes_closed_r", "jaw_drop"] + [f"ch_{i}" for i in range(65)]
    W_oxr = np.zeros((68, rig.expr_dim), dtype=np.float32)
    W_oxr[2, 3] = 1.0
    basis_cap = np.zeros((68, rig.num_vertices, 3), dtype=np.float32)
    basis_cap[0, 9:12, 1] = 6.0
    rig_oxr = GNMRig(
        V_rest=rig.V_rest_np,
        F_np=rig.F_np,
        B_exp=rig.B_exp_np,
        W_lbs=rig.W_lbs_np,
        parents=rig.parents,
        J_rest=rig.J_rest_np,
        vertex_groups=rig.G,
        tri_part_id=rig.tri_part_np,
        openxr_names=names,
        openxr_W=W_oxr,
        openxr_basis_cap=basis_cap,
        upper_face_mode_count=3,
        attenuate_cranial=False,
    )
    oxr_w = torch.zeros(68)
    oxr_w[0] = 1.0
    oxr_w[2] = 0.8
    V_oxr, _, _ = rig_oxr.forward(torch.zeros(rig.expr_dim), torch.zeros(2), openxr_68=oxr_w)
    assert float((V_oxr[9:12, 1] - rig_oxr.V_rest[9:12, 1]).mean().item()) > 4.5
    assert float((V_oxr[16:20] - rig_oxr.V_rest[16:20]).norm(dim=-1).mean().item()) > 4.0


def test_corneal_snell_refraction_fd_jacobians_and_corneal_lens() -> None:
    # Verify exact meridional Snell law and finite-difference Jacobians in float64.
    n = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float64)
    R = torch.tensor([[7.8]], dtype=torch.float64)
    eta = 1.336
    rel = torch.tensor([[2.1, -1.3, 6.2]], dtype=torch.float64)
    depth = torch.tensor([[5.3]], dtype=torch.float64)

    mat, J_back = backproject_in_cornea(rel, n, R, eta, depth, axial_deriv=0.24)
    eps = 1e-6
    J_back_fd = torch.zeros_like(J_back)
    for k in range(3):
        d = torch.zeros_like(rel)
        d[0, k] = eps
        dp = depth + 0.24 * (d * n).sum(dim=-1, keepdim=True)
        dm = depth - 0.24 * (d * n).sum(dim=-1, keepdim=True)
        mp, _ = backproject_in_cornea(rel + d, n, R, eta, dp, axial_deriv=0.24)
        mm, _ = backproject_in_cornea(rel - d, n, R, eta, dm, axial_deriv=0.24)
        J_back_fd[0, :, k] = (mp[0] - mm[0]) / (2.0 * eps)
    assert torch.allclose(J_back, J_back_fd, atol=1e-5)

    view = torch.nn.functional.normalize(torch.tensor([[0.35, -0.15, -0.92]], dtype=torch.float64), dim=-1)
    dist = torch.tensor([[320.0]], dtype=torch.float64)
    virt, J_fwd, surf_n, slope, miss = trace_corneal_bundle(mat, view, dist, R, eta, depth_mix=0.46)
    assert float(miss.item()) < 1e-6
    assert float(slope.item()) > 0.5

    # Verify Snell's law directly at the corneal entry point P_surf = R * surf_n.
    cam_pos = dist * view
    surf_p = R * surf_n
    d_air = torch.nn.functional.normalize(cam_pos - surf_p, dim=-1)
    d_aq = torch.nn.functional.normalize(surf_p - mat, dim=-1)
    sin_air = torch.linalg.cross(d_air, surf_n, dim=-1).norm(dim=-1)
    sin_aq = torch.linalg.cross(d_aq, surf_n, dim=-1).norm(dim=-1)
    assert float((sin_air - eta * sin_aq).abs().item()) < 1e-6

    J_fwd_fd = torch.zeros_like(J_fwd)
    for k in range(3):
        d = torch.zeros_like(mat)
        d[0, k] = eps
        vp, *_ = trace_corneal_bundle(mat + d, view, dist, R, eta, depth_mix=0.46)
        vm, *_ = trace_corneal_bundle(mat - d, view, dist, R, eta, depth_mix=0.46)
        J_fwd_fd[0, :, k] = (vp[0] - vm[0]) / (2.0 * eps)
    assert torch.allclose(J_fwd, J_fwd_fd, atol=1e-5)

    # Stateless ocular refraction preserves PSD covariances.
    pos = torch.tensor([[21.5, -0.5, -51.8], [24.5, 0.5, -51.8]], dtype=torch.float32)
    cov = torch.eye(3).repeat(2, 1, 1) * 0.4
    C_eye = torch.tensor([23.0, 0.0, -46.5], dtype=torch.float32)
    opt_axis = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32)
    cam = torch.tensor([80.0, 0.0, -320.0], dtype=torch.float32)
    X_out, S_out, mix = refract_ocular_gaussians(pos, cov, C_eye, opt_axis, cam)
    assert float(mix.min().item()) > 0.1
    assert float((X_out - pos).norm(dim=-1).max().item()) > 0.01
    eigvals = torch.linalg.eigvalsh(S_out)
    assert float(eigvals.min().item()) > 0.0

    # Eyelid-margin AO and specular catchlight bounds.
    ao = eyelid_margin_ao(pos, upper_lid_y_mm=-1.5, lower_lid_y_mm=2.5)
    assert float(ao.min().item()) >= 0.41 and float(ao.max().item()) <= 1.0
    spec = corneal_specular_lobe(
        torch.tensor([[0.0, 0.0, -1.0]]),
        torch.tensor([[0.0, 0.0, -1.0]]),
        torch.tensor([0.0, 0.0, -1.0]),
    )
    assert float(spec.item()) > 0.01

    # CornealLens module runs cleanly with finite gradients on synthetic rig.
    rig = make_synthetic_rig(device="cpu")
    from gaussian_head_actor.model import VolumetricGaussianHead

    head = VolumetricGaussianHead.seed_from_rig(rig, splats_per_tri=2, seed=5)
    lens = CornealLens(rig, head.eye_right_idx, head.eye_left_idx, head.x.detach())
    assert len(lens.idx) > 0 and len(lens.center) > 0
    W_np, _ = make_pinhole_camera(yaw_deg=25.0, distance_mm=260.0, width=64, height=64)
    W_t = torch.as_tensor(W_np, dtype=torch.float32)
    ev = head.forward_field(torch.zeros(rig.expr_dim), torch.zeros(2), W_t)
    (x_r, cov_r, o_r, c_r), pen = lens(ev.positions, ev.covariances, ev.opacities, ev.colors, ev.vertices, W_t)
    loss = x_r.square().mean() + cov_r.square().mean() + o_r.square().mean() + c_r.square().mean() + pen
    loss.backward()
    assert lens.curvature.grad is not None and torch.isfinite(lens.curvature.grad).all()
    assert lens.ocular.grad is not None and torch.isfinite(lens.ocular.grad).all()


def test_controls_and_fit_alignment_helpers() -> None:
    assert len(CHANNELS) == 24
    assert len(PAIRED_CONTROLS) == 4
    assert len(PRESETS) == 9
    assert len(SCORES) == 5

    # C1 Hermite pulse stays in [0, 1] and hits peak 1.0.
    assert pulse(0.0, 0.2, 0.8) == 0.0
    assert pulse(0.5, 0.2, 0.8) == pytest.approx(1.0)
    assert pulse(1.0, 0.2, 0.8) == 0.0
    assert lower_lid_blink_curve(0.0) == pytest.approx(0.0)
    assert lower_lid_blink_curve(0.5) > 0.15

    # Decoupled blink vs brow & score generation.
    st_blink = preset_channels("Blink")
    ctrl = SemanticController(
        expr_dim=4,
        action_basis={
            "blink_l": np.array([1.0, 0.0, 0.0, 0.0]),
            "blink_r": np.array([0.0, 1.0, 0.0, 0.0]),
            "brow_in": np.array([0.0, 0.0, 1.0, 0.0]),
            "brow_out": np.array([0.0, 0.0, 0.0, 1.0]),
        },
    )
    e_blink, gaze = ctrl.evaluate(st_blink)
    assert np.allclose(e_blink, [1.0, 1.0, 0.0, 0.0])
    assert np.allclose(gaze, [0.0, 0.0])
    score_frames = build_score("blink_sweep", fps=15)
    assert len(score_frames) > 10 and any(f.channels.get("blink", 0.0) > 0.5 for f in score_frames)

    # Exact Kabsch similarity alignment + camera world-to-camera conversion invariance.
    rng = np.random.default_rng(19)
    V_gnm_m = rng.uniform(-0.1, 0.1, size=(64, 3)).astype(np.float64)
    R_true = rodrigues(torch.tensor([0.3, -0.4, 0.2], dtype=torch.float64)).numpy()
    t_true = np.array([12.0, -305.0, 18.0], dtype=np.float64)
    scale_true = 1000.0
    V_cap_mm = scale_true * (V_gnm_m @ R_true.T) + t_true

    s_hat, R_hat, t_hat, max_err = compute_gnm_similarity_alignment(V_gnm_m, V_cap_mm)
    assert max_err < 1e-9
    assert abs(s_hat - scale_true) < 1e-6

    W_cap, K = make_pinhole_camera(yaw_deg=18.0, distance_mm=300.0, width=256, height=256)
    W_gnm = cap_cam_to_gnm_w2c(W_cap, s_hat, R_hat, t_hat)
    p_cap = V_cap_mm @ W_cap[:3, :3].T + W_cap[:3, 3]
    uv_cap = (p_cap @ K.T)[:, :2] / p_cap[:, 2:3]
    p_gnm = V_gnm_m @ W_gnm[:3, :3].T + W_gnm[:3, 3]
    uv_gnm = (p_gnm @ K.T)[:, :2] / p_gnm[:, 2:3]
    assert float(np.abs(uv_cap - uv_gnm).max()) < 1e-3

    # GLR-729 landmark weighting zeroes ears/parotid & out-of-frame and boosts eyelid_keepabove + brows.
    lm_idx = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    xy = np.array([[[50.0, 50.0], [50.0, 50.0], [-5.0, 50.0], [50.0, 50.0], [50.0, 50.0]]], dtype=np.float32)
    sig = np.array([[2.0, 2.0, 2.0, 2.0, 2.0]], dtype=np.float32)
    vg = {
        "eyelid_keepabove": np.array([True, False, False, False, False]),
        "ears": np.array([False, True, False, False, False]),
        "left_brow_region": np.array([False, False, False, False, True]),
    }
    wts = build_glr729_landmark_weights(xy, sig, lm_idx, vg, width=128, height=128)
    assert wts[0, 0] > wts[0, 4] > wts[0, 3] > 0.0
    assert wts[0, 1] == 0.0  # ears masked out
    assert wts[0, 2] == 0.0  # out-of-frame masked out

    mults = build_glr729_part_multipliers(lm_idx, vg, preserve_median=True)
    assert mults[1] == 0.0
    assert np.median(mults[mults > 0.0]) == pytest.approx(1.0, abs=1e-5)
    assert mults[0] > mults[4] > mults[3]

    # Exact GNM-meter <-> capture-mm gaze rotation roundtrip (conjugate batch & per-eye) & 3D vertex parity.
    R_orth = np.diag([1.0, -1.0, -1.0])
    gaze_in = np.array([[22.5, -11.0], [-15.0, 8.5]], dtype=np.float32)
    rot_gnm = cap_gaze_deg_to_gnm_rot4x3(gaze_in, R_orth, per_eye=False)
    gaze_back = gnm_eye_rot_to_cap_gaze_deg(rot_gnm, R_orth, per_eye=False)
    assert np.allclose(gaze_back, gaze_in, atol=1e-4)
    rot_per = cap_gaze_deg_to_gnm_rot4x3(gaze_in, R_orth, per_eye=True)
    gaze_per_back = gnm_eye_rot_to_cap_gaze_deg(rot_per, R_orth, per_eye=True)
    assert np.allclose(gaze_per_back, gaze_in, atol=1e-4)

    # Verify rotating an eyeball point in GNM space and transforming by R_orth matches GNMRig.forward!
    rig = make_synthetic_rig(device="cpu")
    g_test = np.array([18.0, -9.0], dtype=np.float32)
    V_cap, _, _ = rig.forward(torch.zeros(rig.expr_dim), torch.as_tensor(g_test), slide_lids=False)
    rot_test = cap_gaze_deg_to_gnm_rot4x3(g_test, R_orth)
    R_eye_gnm = rodrigues(torch.as_tensor(rot_test[2], dtype=torch.float32)).numpy()
    p_eye_cap = rig.V_rest_np[32:35]
    j_eye_cap = rig.J_rest_np[2]
    # Transform capture -> GNM via R_orth.T, rotate by R_eye_gnm, transform back via R_orth.
    rel_gnm = (p_eye_cap - j_eye_cap) @ R_orth
    p_rot_cap = (rel_gnm @ R_eye_gnm.T) @ R_orth.T + j_eye_cap
    assert np.allclose(V_cap.detach().numpy()[32:35], p_rot_cap, atol=1e-4)


@pytest.mark.skipif(
    not DEFAULT_GNM_V4_CACHE.is_file(),
    reason="Official google/GNM v4 cache (~/.cache/gnm/models/v4_0/gnm_head.npz) not installed locally",
)
def test_real_official_google_gnm_v4_rig_integration() -> None:
    """Verify GNMRig.from_gnm_npz against the real 17,821-vertex official google/GNM v4 model."""
    rig = GNMRig.from_gnm_npz(DEFAULT_GNM_V4_CACHE, device="cpu")
    assert rig.num_vertices == 17821
    assert rig.num_faces == 35324
    assert rig.expr_dim == 383
    assert rig.has_gnm_eye_markers
    assert len(rig.sticky_up) == 95 and len(rig.sticky_lo) == 95
    assert len(STICKY_UPPER_LIP_GRID) == 95 and len(STICKY_LOWER_LIP_GRID) == 95
    assert len(rig.eye_rims) == 2 and len(rig.eye_rims[0][0]) > 4

    # Verify proper capture-mm alignment (+X left, +Y down, -Z anterior, eyes centered near y=0).
    eye_pts = rig.V_rest_np[rig.G["eyes"]]
    assert abs(float(eye_pts[:, 1].mean())) < 5.0
    assert float(eye_pts[:, 2].mean()) < -50.0
    assert float(rig.V_rest_np[rig.G["left"], 0].mean()) > 20.0
    assert float(rig.V_rest_np[rig.G["right"], 0].mean()) < -20.0

    # Forehead crown vertices have zero cranial support; lower brow remains active.
    forehead_y = rig.V_rest_np[:, 1] < -55.0
    assert float(rig.cranial_weights[forehead_y].max().item()) == 0.0
    assert float(rig.cranial_weights[rig.G["left_brow_region"]].max().item()) > 0.9

    # Forward evaluation + polar frames + anatomical losses run cleanly on real GNM v4.
    e = torch.zeros(383, dtype=torch.float32)
    e[0] = 1.5
    e[210] = 1.2
    V, J, U, T_c, minor, major = rig.evaluate_frames(e, torch.tensor([12.0, -5.0]))
    assert V.shape == (17821, 3) and torch.isfinite(V).all()
    assert J.shape == (35324, 3, 3) and torch.isfinite(J).all()
    assert U.shape == (35324, 3, 3) and torch.isfinite(U).all()
    assert torch.isfinite(rig.sticky_lips_loss(V))
    assert torch.isfinite(rig.eyeball_collision_loss(V))

    # Rigid dental arches on real GNM v4 have < 1e-3 mm non-rigid residual.
    arch_u = audit_arch_rigidity(rig.V_rest_np, V.detach().numpy(), rig.upper_teeth_idx.numpy())
    arch_l = audit_arch_rigidity(rig.V_rest_np, V.detach().numpy(), rig.lower_teeth_idx.numpy())
    assert arch_u["passed"] and arch_l["passed"]


def test_gnm_discovery_and_bundled_vertex_groups(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    from gaussian_head_actor.dataset import load_rig_from_capture_or_gnm
    from gaussian_head_actor.manifest import discover_gnm_model, discover_gnm_vertex_groups_dir, doctor

    fake_model = tmp_path / "gnm_head.npz"
    fake_model.write_bytes(b"placeholder")
    fake_vg = tmp_path / "fitter_vertex_groups.npz"
    np.savez_compressed(fake_vg, eyelid_keepabove=np.array([1, 0, 1], dtype=np.uint8))

    monkeypatch.setenv("GAUSSIAN_HEAD_GNM_MODEL", str(fake_model))
    monkeypatch.setenv("GAUSSIAN_HEAD_GNM_VERTEX_GROUPS", str(fake_vg))
    assert discover_gnm_model() == fake_model.resolve()
    assert discover_gnm_vertex_groups_dir() == fake_vg.resolve()

    doc = doctor()
    assert "google_gnm" in doc["packages"]
    assert doc["gnm_v4_model"]["present"] is True
    assert doc["gnm_vertex_groups"]["present"] is True
    assert "ready_for_gnm_v4_fit" in doc

    # If real GNM v4 cache exists, verify bundled single-file fitter_vertex_groups.npz loads via capture.json.
    if DEFAULT_GNM_V4_CACHE.is_file():
        monkeypatch.delenv("GAUSSIAN_HEAD_GNM_MODEL", raising=False)
        monkeypatch.delenv("GAUSSIAN_HEAD_GNM_VERTEX_GROUPS", raising=False)
        cap_dir = tmp_path / "cap"
        cap_dir.mkdir()
        mask_17821 = np.zeros(17821, dtype=np.uint8)
        mask_17821[[10, 20, 30]] = 1
        np.savez_compressed(cap_dir / "fitter_vertex_groups.npz", custom_fitter_mask=mask_17821)
        (cap_dir / "capture.json").write_text(
            json.dumps({"format": "gaussian-head.capture/1", "vertex_groups_file": "fitter_vertex_groups.npz"}),
            encoding="utf-8",
        )
        rig_loaded = load_rig_from_capture_or_gnm(cap_dir, device="cpu")
        assert "custom_fitter_mask" in rig_loaded.G
        assert int(rig_loaded.G["custom_fitter_mask"].sum()) == 3
