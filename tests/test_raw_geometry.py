"""Synthetic CPU tests for neutral camera registration and subject creation."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gaussian_head_actor.raw.geometry import align_similarity, project, register_surface, triangulate
from gaussian_head_actor.raw.geometry_eyes import calibrate_spacing, spacing_shift
from gaussian_head_actor.raw.geometry_landmarks import MESH_TO_68, observed_anchors
from gaussian_head_actor.raw.subject import fit_subject
from gaussian_head_actor.raw.subject_fit import initialize


def cameras(n=15):
    W = np.repeat(np.eye(4)[None], n, axis=0)
    W[:, :3, :3] = Rotation.from_euler("y", np.linspace(-55, 55, n)[:, None], degrees=True).as_matrix()
    W[:, 2, 3] = 1800
    K = np.repeat(np.array([[[4120., 0, 360], [0, 4120., 360], [0, 0, 1]]]), n, axis=0)
    return W, K


def synthetic_head():
    y, x = np.meshgrid(np.linspace(-57, 69, 9), np.linspace(-52, 52, 9), indexing="ij")
    v = np.stack([x, y, -90 + x**2 / 160 + y**2 / 230], axis=-1).reshape(-1, 3)
    face = np.array([[i, i + 9, i + 1] for i in range(72) if i % 9 != 8] +
                    [[i + 1, i + 9, i + 10] for i in range(72) if i % 9 != 8])
    mask = np.ones(len(v), bool)
    groups = {name: np.zeros(len(v), bool)
              for name in ("teeth", "gums", "tongue", "upper_lip", "lower_lip", "ears",
                           "eyes", "eye_sockets", "forehead_region", "chin_region")}
    groups.update(skin_exterior=mask, left_cheek_region=mask)
    return v, face, groups


def test_recover_rays_under_corrupt_view_and_missing_tracks():
    W, K = cameras()
    v, _, _ = synthetic_head()
    xy = project(v, W, K)
    xy[3] += [120, -84]
    xy[7, 1:5] = np.nan
    X, quality = triangulate(xy, np.ones(xy.shape[:2]), W, K)
    assert quality.min() > 8
    np.testing.assert_allclose(X, v, atol=.03)


def test_initialize_registers_metric_head_in_capture_space():
    W, K = cameras()
    v, _, _ = synthetic_head()
    R = Rotation.from_euler("xy", [178., 3.], degrees=True).as_matrix() * .94
    t = np.array([2., 3., -4.])
    src = (v - t) @ np.linalg.inv(R)
    xy = project(v, W, K)
    matrix, center = initialize(src, xy, np.ones(xy.shape[:2]), W, K)
    np.testing.assert_allclose(matrix, R, atol=1e-6)
    np.testing.assert_allclose(center, t, atol=1e-6)
    with pytest.raises(ValueError, match="Collinear"):
        align_similarity(np.zeros_like(src), v)
    with pytest.raises(ValueError, match="separated"):
        triangulate(xy, np.ones(xy.shape[:2]), W[[0] * len(W)], K)


def test_478_correspondences_preserve_scores_and_camera_order():
    W, _ = cameras()
    xy = np.broadcast_to(np.arange(478)[None, :, None], (len(W), 478, 2)).copy()
    score = np.full(len(W), 11.)
    score[1] = 2
    pix, precision = observed_anchors({"xy": xy, "score": score}, W)
    np.testing.assert_array_equal(pix[3, :, 0], MESH_TO_68)
    assert np.all(precision[1] == 0)
    assert np.all(precision[0] > 0)


def test_neutral_lift_responds_to_depth_and_shields_contact():
    v, face, groups = synthetic_head()
    W, K = cameras()
    groups["upper_lip"][40] = True
    cloud = np.repeat(v - [0, 0, .95], 15, axis=0)
    shell, _, lift = register_surface(v, face, groups, np.arange(68)[:, None], cloud, W, K)
    assert np.median(shell[:, 2] - v[:, 2]) < -.5
    assert np.abs(lift[40]) < np.median(np.abs(lift))
    assert np.abs(lift).max() <= 2.4


def test_iris_spacing_rejects_common_gaze_and_moves_only_isolated_globes():
    W, K = cameras(51)
    eyes = np.array([[-31., 0., -86.], [31., 0., -86.]])
    change = np.array([[-1.4, 0., 0.], [1.4, 0., 0.]])
    pixels = project(eyes + change, W, K) + [8., -5.]
    shift, _ = spacing_shift(eyes, pixels, W, K)
    np.testing.assert_allclose(shift, change, atol=1e-6)
    with pytest.raises(ValueError, match="ordering"):
        spacing_shift(eyes, pixels[:, ::-1], W, K)
    mask = np.eye(3, dtype=bool)
    actor = dict(v=np.vstack([eyes, [0., 0., -88.]]), joints=eyes.copy(), residual=np.zeros((3, 3)))
    groups = dict(right_eye=mask[0], left_eye=mask[1], eyes=~mask[2], skin_exterior=mask[2], pupils=~mask[2])
    model = dict(triangles=np.empty((0, 3), int), joint_regressor=np.eye(3)[:2])
    xy = np.zeros((len(W), 478, 2))
    xy[:, [468, 473]] = pixels
    xy[:, [469, 474], 0] = 16
    xy[:, [145, 374], 1] = 14
    held = len(W) // 2
    xy[held, 468] += 100
    stats = calibrate_spacing(actor, model, groups, dict(xy=xy), np.arange(len(W)) != held, W, K, .5)
    np.testing.assert_allclose(actor["v"][:2], eyes + change * .5, atol=1e-6)
    np.testing.assert_allclose(actor["joints"], actor["v"][:2])
    np.testing.assert_allclose(actor["v"][2], [0., 0., -88.])
    assert stats["fitted_median_px"] < stats["applied_median_px"] < stats["initial_median_px"]


def test_create_subject_from_synthetic_calibration(tmp_path):
    v, face, groups = synthetic_head()
    rotation = np.diag([1., -1., -1.])
    template = ((v @ rotation + [0, 300, 100]) / 1000).astype("f")
    W, K = cameras()
    rng = np.random.default_rng(987)
    model = dict(
        template_vertex_positions=template,
        vertex_identity_basis=rng.normal(0, .0003, (4, len(v), 3)).astype("f"),
        joint_identity_basis=rng.normal(0, .0001, (4, 2, 3)).astype("f"),
        template_joint_positions=template[[5, 12]],
        expression_basis=rng.normal(0, .0001, (7, len(v), 3)).astype("f"),
        triangles=face, vertex_group_names=np.asarray(list(groups)), vertex_groups=np.stack(list(groups.values())),
    )
    table = np.zeros((68, 6))
    table[:, 0], table[:, 1] = np.arange(68), 1.0
    target = v.copy()
    target[:, 1] += .25 * np.sin(v[:, 0] * .05)
    scene = dict(W=W, K=K, p=target, rgb=np.tile([154, 112, 81], (len(target), 1)))
    observations = dict(xy=project(target[:68], W, K))
    observations["xy"][2] += 80
    path = fit_subject(model, table, scene, observations, tmp_path,
                       steps=3, seed_steps=2, device="cpu", exclude_views=[2])
    with np.load(path) as s:
        assert set(s.files) == {"v", "joints", "basis", "R", "t", "residual", "identity"}
        assert s["basis"].shape == (7, len(v), 3)
        assert s["joints"].shape == (2, 3)
        predicted = (template + np.einsum("i,ijk->jk", s["identity"], model["vertex_identity_basis"]))
        np.testing.assert_allclose(predicted * 1000 @ s["R"] + s["t"] + s["residual"], s["v"], atol=.0001)
        np.testing.assert_allclose(model["expression_basis"] * 1000 @ s["R"], s["basis"], atol=1e-6)
    report = json.loads((tmp_path / "identity.json").read_text())
    assert 2 not in report["fitted_views"]
    assert report["train_px_p50_p90_p95"][0] < 2.
    assert report["excluded_px_p50_p90_p95"][0] > 60.
    with pytest.raises(FileExistsError):
        fit_subject(model, table, scene, observations, tmp_path)
