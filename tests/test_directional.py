"""Synthetic sensor and moment tests for expression-aware subdivision."""

from types import SimpleNamespace

import pytest
import torch

from gaussian_head_actor.volumetric.train.canonical_stage import grow_motion_aware_density
from gaussian_head_actor.volumetric.train.directional import axis_energy, choose_axes, edge_tensor


def test_axis_energy_perspective_and_foreshortening():
    x = torch.tensor([[.2, -.1, 2.5], [.6, -.3, 5.]], dtype=torch.float64)
    L = torch.tensor([[[.6, .02, .2], [.04, .3, -.04], [.01, .25, .6]]], dtype=x.dtype).repeat(2, 1, 1)
    K = torch.tensor([[8., 0., 3.2], [0., 9., 4.2], [0., 0., 1.]], dtype=x.dtype)
    W = torch.eye(4, dtype=x.dtype)
    W[:3, 3] = torch.tensor([-.3, .4, .6])
    adj = torch.tensor([[.81, -.27, .09], [.81, -.27, .09]], dtype=x.dtype)

    def project(pos):
        h = (pos + W[:3, 3]) @ K.T
        return h[:, :2] / h[:, 2:]

    energy = axis_energy(x, L, W, K, adj)
    for j in range(3):
        delta = L[:, :, j] * 1.e-5
        direction = (project(x + delta) - project(x - delta)) / 2.e-5
        predicted = (.9 * direction[:, 0] - .3 * direction[:, 1]).square()
        predicted /= 1. + .25 * direction.square().sum(1)
        torch.testing.assert_close(energy[:, j], predicted)


def test_only_corroborated_axis_can_change():
    target = torch.zeros(16, 16, 3)
    target[8:] = 1.
    t = edge_tensor(target, torch.zeros_like(target))
    assert t[:, :, :2].abs().max() == 0 and t[:, :, 2].max() > 0
    assert t.sum() > edge_tensor(target, target).sum()
    axes = torch.arange(3).repeat(3, 1)
    sizes = torch.tensor([[1., .8, .2], [1., .8, .2], [1., .18, .12]])
    votes = torch.zeros(2, 3, 3)
    votes[:, :, 1] = .8
    votes[1, 1, 1] = 0.
    assert choose_axes(axes, sizes, votes).tolist() == [[1, 0, 2], [0, 1, 2], [0, 1, 2]]
    votes[0, 0, 1] = torch.nan
    with pytest.raises(ValueError, match="directional"):
        choose_axes(axes, sizes, votes)


def test_oriented_split_retains_optical_mass_and_covariance(tmp_path):
    # One axis only. Pick a growth ratio between the two region budgets.
    field = SimpleNamespace(
        part=torch.tensor([0]), parent=torch.tensor([51]), x=torch.tensor([[0., 38., -63.]]),
        q=torch.tensor([[1., 0., 0., 0.]]), R=torch.eye(3)[None],
        s=torch.tensor([[1., .8, .2]]), o=torch.tensor([.62]),
        c=torch.tensor([[.3, .4, .5]]), H=torch.ones(1, 15, 3) * .013,
    )
    mass = torch.ones(2, 1, 8) * 4.
    votes = torch.tensor([[[0., 1., 0.]]]).repeat(2, 1, 1)
    torch.save(dict(mass=mass, directions=votes), tmp_path / "visibility.pt")
    ids = grow_motion_aware_density(SimpleNamespace(A=field), tmp_path / "visibility.pt", tmp_path, ratio=.0001)
    assert ids.tolist() == [0, 0]
    dense = torch.load(tmp_path / "rest.pt", weights_only=True)
    delta = dense["x"] - field.x
    assert delta[0, 1] != 0 and delta[0, 0] == 0
    torch.testing.assert_close(delta.mean(0), torch.zeros(3))
    cov = delta.T @ delta / 2 + torch.diag(dense["s"].square().mean(0))
    torch.testing.assert_close(cov, torch.diag(field.s[0].square()))
    depth = -torch.log1p(-dense["o"]) * dense["s"].prod(1)
    torch.testing.assert_close(depth.sum(), -torch.log1p(-field.o[0]) * field.s[0].prod())
