"""Invariants for initialization, volumetric support and registered geometry."""

import numpy as np
import pytest

from gaussian_head_actor.raw.parent_pose import predicted_poses


def write_pose(path, n, label):
    e = np.zeros((n, 383), dtype="f")
    e[:, 0] = label
    g = np.column_stack((np.arange(n), np.full(n, label))).astype("f")
    np.savez(path, e=e, g=g, rest_e=np.zeros(383))


def test_all_predictions_follow_the_actual_samples_and_fail_closed(tmp_path):
    folder = tmp_path / "tracks"
    folder.mkdir()
    for k, count in enumerate([192, 240, 240, 240, 240], 1):
        write_pose(folder / f"temporal{k}.npz", count, k)
    for k in (1, 2, 3):
        write_pose(folder / f"stereo{k}.npz", 1, -k)
    with pytest.raises(FileNotFoundError):
        predicted_poses(tmp_path)
    write_pose(folder / "stereo4.npz", 81, -4)
    dynamic, holds = predicted_poses(tmp_path)
    assert dynamic.shape == (1152, 385)
    np.testing.assert_array_equal(dynamic[[0, 192, 432, 672, 912], 0], np.arange(1, 6))
    assert not dynamic[[0, 192, 432, 672, 912], 383].any()
    for k in (1, 2, 3):
        assert holds[k].shape == (385,) and holds[k][0] == holds[k][-1] == -k
    np.testing.assert_array_equal(holds[4][:, 383], np.arange(81))
    write_pose(folder / "stereo4.npz", 1, -4)
    with pytest.raises(ValueError, match="dimensions"):
        predicted_poses(tmp_path)
    write_pose(folder / "stereo4.npz", 81, np.nan)
    with pytest.raises(ValueError, match="Nonfinite"):
        predicted_poses(tmp_path)
    # A fit from before the resting correction must not join corrected ones.
    np.savez(folder / "temporal3.npz", e=np.zeros((240, 383)), g=np.zeros((240, 2)))
    with pytest.raises(ValueError, match="no resting correction"):
        predicted_poses(tmp_path)


def test_parent_keeps_free_axes_and_propagates_bound_normal_scale_gradients():
    torch = pytest.importorskip("torch")
    from gaussian_head_actor.raw.volume_parent import thickness

    base = torch.tensor([[1.0, 0.2, 0.0001], [0.3, 0.6, 0.0001], [0.1, 0.025, 0.0001]],
                        requires_grad=True)
    free = torch.tensor([[0.5, 0.1, 1.5]])
    s = thickness(base, torch.tensor([1]), free)
    torch.testing.assert_close(s[1], free[0])
    torch.testing.assert_close(s[:, 2], torch.tensor([0.072, 1.5, 0.017]))
    s.sum().backward()
    torch.testing.assert_close(base.grad[1], torch.zeros(3))
    assert base.grad[0, 1] > 1.0


def test_single_surface_zero_width_and_visible_layer_dispersion():
    torch = pytest.importorskip("torch")
    from gaussian_head_actor.raw.volume_parent import moments, distributions

    W = torch.eye(4)
    W[2, 3] = 1900
    K = torch.tensor([[2000, 0, 4.5], [0, 2000, 4.5], [0, 0, 1]])
    x = torch.tensor([[0.0, 0.0, -74.0], [0.0, 0.0, -70.0], [0.0, 0.0, 170.0]], requires_grad=True)
    q = torch.tensor([[1., 0., 0., 0.]]).repeat(3, 1)
    out = moments(x, q, W, torch.tensor([[1.0], [1.0], [0.0]]))
    assert not out[-1].any()
    _, normal, expected, d0 = distributions(out[0].expand(9, 9, -1), W, K)
    torch.testing.assert_close(d0, torch.zeros_like(d0))
    torch.testing.assert_close(normal, expected)
    torch.testing.assert_close(normal[4, 4], torch.tensor([0., 0., -1.]))
    image = (0.5 * out.sum(0)).expand(9, 9, -1)
    _, _, _, d = distributions(image, W, K)
    assert 0.0 < float(d.detach().mean()) < 2.0
    d.mean().backward()
    assert torch.isfinite(x.grad).all() and x.grad[0, 2] < 0 and x.grad[1, 2] > 0
    assert x.grad[2, 2] == 0.0


def test_depth_normals_respect_a_tilt_and_ignore_an_occlusion():
    torch = pytest.importorskip("torch")
    from gaussian_head_actor.raw.volume_parent import depth_normals

    u = torch.arange(9) - 4.0
    K = torch.tensor([[2000.0, 0, 4.5], [0, 2000, 4.5], [0, 0, 1]])
    z = (1800 / (1 - u * 0.3 / 2000)).expand(9, 9)
    mass = torch.ones_like(z)
    mass[3, 7] = 0.0
    normal, good = depth_normals(z, mass, K)
    assert good[4, 4] and not good[3, 6]
    n = torch.tensor([0.3, 0., -1.0])
    torch.testing.assert_close(normal[4, 4], n / n.norm(), atol=2e-4, rtol=1e-4)
