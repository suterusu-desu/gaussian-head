"""Small analytic controls for calibrating the moving lip banks."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gaussian_head.mesh.iris import stroma_hue
from gaussian_head.mesh.materials import LUMA
from gaussian_head.mesh.oral_motion import (
    compressed_fold,
    confirm_closed,
    design,
    open_lips,
    solve,
)


def test_signed_camera_depth_jacobian_is_rigid_covariant():
    rng = np.random.default_rng(101)
    directions = np.column_stack(
        (rng.uniform(-0.2, 0.2, size=(1500, 2)), np.ones(1500))
    )
    n = rng.uniform(-0.6, 0.6, size=directions.shape)
    n[:, 2] = -1
    n[0] = [1, 0, 0]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    support = rng.uniform(0, 1, size=(len(n), 2))
    keep, system = design(directions, n, support, np.eye(3))
    assert not keep[0] and keep[1:].all()
    target = np.array([0.5, 0.15, 1.3, -0.22])
    shift = np.zeros_like(n)
    shift[:, [2, 1]] = support @ target.reshape(2, 2)
    depth = (n[keep] * shift[keep]).sum(1) / (n[keep] * directions[keep]).sum(1)
    np.testing.assert_allclose(system @ target, depth)
    r = Rotation.from_rotvec([0.7, -0.42, 1.5]).as_matrix()
    mask, moved = design(directions @ r.T, n @ r.T, support, r)
    np.testing.assert_array_equal(keep, mask)
    np.testing.assert_allclose(moved, system, atol=1e-12)
    depth[::23] += 100
    weights = np.ones_like(depth)
    estimate, stats = solve([(system, 1.37 * depth, weights)], 1.37)
    assert stats["observations"] == len(depth)
    np.testing.assert_allclose(estimate[[0, 2]], target[[0, 2]], atol=0.10)
    with pytest.raises(ValueError):
        solve([(system, depth, weights * 0)], 1.0)


def test_motion_updates_only_supported_skin_and_keeps_closed_poses():
    x = np.linspace(-18, 18, 30)
    top = np.column_stack([x, np.full_like(x, -15), -43 + 0.018 * x * x])
    bottom = top + [0, 30, 0]
    local = np.vstack([top, bottom, bottom, top + 60])
    pair = np.arange(60).reshape(2, 30)
    skin = np.arange(len(local)) < 60
    delta, gap = open_lips(local, pair, skin, [0.64, 0, 1.81, 0])
    assert gap == pytest.approx(30) and delta[:, 2].max() == pytest.approx(1.81)
    assert not delta[~skin].any() and not delta[:, :2].any()
    local[pair[1], 1] = -14
    assert not open_lips(local, pair, skin, [0.64, 0, 1.81, 0])[0].any()
    fold = compressed_fold(local, pair, skin)
    shifted = local + fold
    assert not fold[~skin].any() and np.isfinite(shifted).all()
    assert np.all(np.diff(shifted[pair, 1], axis=0) > 0)


def test_closed_smile_needs_support_in_all_views(tmp_path):
    views = tmp_path / "smile"
    views.mkdir()
    ones = np.ones((32, 32))
    for index in (0, 5, 6):
        np.savez(views / f"{index:03}.npz", lip=ones, oral=ones * 0, teeth=ones * 0)
    assert len(confirm_closed(tmp_path)) == 3
    np.savez(views / "006.npz", lip=ones, oral=ones * 0, teeth=ones)
    with pytest.raises(ValueError, match="seal"):
        confirm_closed(tmp_path)


def test_stroma_hue_keeps_oracle_luma_without_a_glint():
    image = np.tile(np.array([72, 39, 18], dtype=np.uint8), (110, 110, 1))
    prior = np.array([0.022, 0.011, 0.009])
    c = stroma_hue(image, [55, 55], 39, 0.35, prior)
    assert c @ LUMA == pytest.approx(prior @ LUMA)
    assert c[0] > prior[0] and c[2] < prior[2]
    image[68:75, 70:75] = 255
    np.testing.assert_allclose(stroma_hue(image, [55, 55], 39, 0.35, prior), c)
    np.testing.assert_array_equal(
        stroma_hue(image * 0, [55, 55], 39, 0.35, prior), prior
    )
