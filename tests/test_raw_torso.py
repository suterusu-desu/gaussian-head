"""Geometry, temporal support and physical consistency of raw torso calibration."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw import torso
from gaussian_head_actor.volumetric.skin_neck import _collar_rotation, bind_body
from gaussian_head_actor.volumetric.train.data import SplitSpec


def test_motion_and_all_jacobians_match_runtime():
    rng = np.random.default_rng(271)
    x = rng.uniform([-95, 65, -65], [103, 184, 73], size=(1024, 3)).astype("f")
    actor = SimpleNamespace(x=torch.from_numpy(x), part=torch.arange(len(x)) % 2)
    collar = bind_body(actor)
    ids = collar.ix.numpy()
    weight = collar.weight[:, 0].numpy()
    grad = collar.gradient[:, 0].numpy()
    basis = torso._basis(x[ids], grad, weight)
    poses = rng.uniform(-9, 9, (7, 6)).astype("f")
    det = 1 + basis @ torso._coefficients(poses).T
    for i, p in enumerate(poses):
        rotation = _collar_rotation(torch.from_numpy(p)).numpy()
        delta = rotation - np.eye(3)
        shift = (x[ids] - collar.pivot.numpy()) @ delta.T + p[3:]
        j = (
            np.eye(3)
            + weight[:, None, None] * delta
            + shift[:, :, None] * grad[:, None, :]
        )
        np.testing.assert_allclose(det[:, i], np.linalg.det(j), atol=1e-5)
        y, _ = collar(actor.x, torch.eye(3).repeat(len(x), 1, 1), torch.from_numpy(p))
        np.testing.assert_allclose(
            torso._move(x[ids], weight, p), y.numpy()[ids], atol=2e-5
        )
    values, indices = torso._minimum(basis, poses)
    np.testing.assert_allclose(values, det[indices, np.arange(len(poses))], atol=1e-5)


def test_movement_has_no_collapse_at_high_gradient():
    x = np.array([torso.PIVOT])
    g = np.array([[0.0, 0.10, 0.0]])
    basis = torso._basis(x, g, np.array([0.5]))
    p = np.zeros((21, 6))
    p[6:14, 4] = -12.0
    assert torso._minimum(basis, p)[0].min() < 0
    adjusted, lo = torso._protect(basis, p)
    assert lo >= 0.33 and np.isfinite(adjusted).all()
    assert np.any(adjusted[:, 4] < 0)


def test_warm_observation_fit_reduces_projected_profile_error():
    w = np.eye(4)
    w[2, 3] = 1500.0
    k = np.array([[3000.0, 0, 360], [0, 3000.0, 360], [0, 0, 1]])
    y = np.linspace(115, 165, 51)
    left = np.column_stack(
        [
            -50.0 - 0.1 * (y - 120),
            y,
            np.zeros(len(y)),
            np.ones(len(y)),
            np.zeros(len(y)),
        ]
    )
    right = left.copy()
    right[:, 0] *= -1
    right[:, 4] = 1
    anchors = np.vstack([left, right])
    im = np.zeros((720, 720, 3), np.uint8)
    for iy in range(545, 720):
        half = round(100 + 0.1 * (iy - 600))
        im[iy, 372 - half : 373 + half] = [145, 87, 62]
    assert torso._sides(np.zeros_like(im)) is None
    sides = torso._sides(im)
    rest = np.zeros(6)
    pose = torso._solve(anchors, w, k, sides, rest)

    def error(p):
        d, _ = torso._side_residual(anchors, p, w, k, sides)
        return np.mean(np.abs(d))

    assert error(pose) < 0.2 * error(rest)
    assert pose[3] > 1.0


def test_training_reads_no_holdout_rows_or_closeups(monkeypatch):
    split = SplitSpec(
        neutral_count=3,
        neutral_check=(1,),
        segments=tuple((i, i + 5) for i in range(0, 25, 5)),
        blocks=tuple(((2, 3),) for _ in range(5)),
    )
    flag = split.dyn_check()

    class Images:
        def __init__(self):
            self.used = []

        def __getitem__(self, i):
            self.used.append(i)
            return i

    training = Images()
    neutral = Images()
    W = np.tile(np.eye(4), (25, 1, 1))
    K = np.tile(np.eye(3), (25, 1, 1))
    anchors = np.zeros((28, 5))
    anchors[14:, 4] = 1
    monkeypatch.setattr(torso, "_anchors", lambda *a: anchors)
    monkeypatch.setattr(torso, "_sides", lambda i: int(i) // 5 + 1)
    monkeypatch.setattr(
        torso, "_solve", lambda a, w, k, obs, prior, tight=False: np.ones(6) * obs
    )
    monkeypatch.setattr(torso, "_side_residual", lambda *a: (np.zeros(2), np.ones(2)))
    result = torso._register(
        (None, np.zeros((2, 37))),
        {"W": W[:3], "K": K[:3]},
        neutral,
        training,
        W,
        K,
        flag,
        split,
        29,
    )
    assert not flag[training.used].any() and max(training.used) < 20
    assert 1 not in neutral.used
    assert result.shape == (29, 6)
    np.testing.assert_array_equal(
        result[:, 0], np.r_[np.repeat([1, 2, 3, 4], 5), np.zeros(9)]
    )
    with pytest.raises(ValueError, match="inconsistent"):
        torso._register(None, None, None, None, W, K, ~flag, split, 29)
