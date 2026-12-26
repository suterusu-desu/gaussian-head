import numpy as np
import pytest
import torch

from gaussian_head_actor.volumetric.shared_skin import mixture, representatives, surface_samples
from gaussian_head_actor.volumetric.train.shared_skin import fine_excess, pose_bank


def test_rest_neighborhood_reproduces_constant_detail():
    rng = np.random.default_rng(6)
    sample = rng.normal(size=(3200, 3)).astype("f") * 10.
    points, ids, weight = surface_samples(sample)
    assert len(points) < len(sample)
    assert weight.shape == ids.shape == (len(sample), 6)
    assert weight.min() >= 0
    np.testing.assert_allclose(weight.sum(1), 1., atol=2.e-7)
    with pytest.raises(ValueError):
        surface_samples(np.zeros((12, 3)))


def test_unseen_face_cannot_extrapolate_past_bank():
    x = torch.linspace(-4., 5., 91)[:, None]
    x[0] = 0.
    ids = representatives(x, 12)
    assert len(ids.unique()) == 12 and ids[0] == 0
    q = torch.tensor([-1.e4, -2., 0., 1., 1.e4])
    w = mixture((q[:, None] - x[ids, 0]).square())
    assert (w > 0.).all()
    torch.testing.assert_close(w.sum(1), torch.ones(len(q)))
    assert ((w @ x[ids]).abs() < 5.).all()


def test_excess_excludes_real_texture_and_non_skin():
    v = torch.arange(400).reshape(20, 20).float() % 2
    mask = torch.ones_like(v)
    assert fine_excess(v, v, mask) == 0.
    assert fine_excess(v, 0. * v, mask) > .05
    assert fine_excess(v, 0. * v, 0. * mask) == 0.


def test_pose_bank_filters_both_training_splits():
    from types import SimpleNamespace

    e = torch.arange(4.).view(4, 1).expand(4, 383)
    data = SimpleNamespace(e=e, S=SimpleNamespace(check=np.array([False, True, False])))
    rows = dict(train=np.array([False, True]), hold=np.array([True, False]),
                valid=np.ones(2, bool), e=e[2:].numpy())
    views = SimpleNamespace(clips={"open": (None, rows, None, None)})
    bank = pose_bank(data, views)
    assert bank[:, 0].tolist() == [0., 0., 2., 3.]
    rows["train"][0] = True
    with pytest.raises(ValueError):
        pose_bank(data, views)
