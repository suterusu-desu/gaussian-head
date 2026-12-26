"""Training boundaries and native temporal and visibility losses on synthetic observations."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.eye_motion import MotionSamples, exposure_loss, temporal_pairs, validate_parent


def test_pairs_never_cross_takes_exclusions_or_invisible_poses():
    seq = SimpleNamespace(
        split=SimpleNamespace(segments=[(0, 6), (6, 10)]),
        observed={"eye_gap": np.ones((10, 2))},
        check=np.zeros(10, bool),
    )
    seq.check[2] = True
    gaze = np.zeros((10, 2))
    gaze[5] = 4
    seq.observed["eye_gap"][8] = 0.0
    visible = set(range(10)) - {7}
    pairs, fast = temporal_pairs(seq, gaze, visible)
    np.testing.assert_array_equal(pairs, [1, 4, 5, 9])
    np.testing.assert_array_equal(fast, [5, 9])
    with pytest.raises(ValueError, match="adjacent"):
        temporal_pairs(seq, gaze, {5, 6})
    # A static scene must still yield valid two-exposure draws.
    seq.observed["eye_gap"][:] = 1.0
    samples = MotionSamples.__new__(MotionSamples)
    samples.pairs, samples.rapid = temporal_pairs(seq, gaze * 0, visible)
    assert not len(samples.rapid)
    samples.draw = lambda _: 4
    rng = np.random.default_rng(265211)
    windows = set(samples.window(rng, 1) for _ in range(120))
    assert (4,) in windows and (3, 4) in windows and (5, 6) not in windows


def test_closed_and_held_eyes_receive_complete_passes_without_glints():
    from gaussian_head_actor.raw.eye_motion import held_views

    seq = SimpleNamespace(
        split=SimpleNamespace(segments=[(0, 3)]),
        ranges=[(0, 3), (3, 6), (6, 9), (9, 12), (12, 15)],
        check=np.zeros(15, bool),
    )
    seq.check[[4, 11]] = True
    samples = MotionSamples.__new__(MotionSamples)
    samples.held, samples.closure = held_views(seq, set(range(14)))
    assert samples.closure == (3, 6)
    rng = np.random.default_rng(3311)
    expected = {3, 5, 6, 7, 8, 9, 10, 12, 13}
    for epoch in range(3):
        actual = [samples.window(rng, 6 * (i + 1 + epoch * len(expected))) for i in range(len(expected))]
        assert set(actual) == {(i,) for i in expected}
    with pytest.raises(ValueError, match="Missing visible"):
        held_views(seq, set(range(6, 15)))


def test_motion_loss_matches_photographic_change_without_freezing_saccades():
    samples = MotionSamples.__new__(MotionSamples)
    samples.boxes = {0: np.s_[:2, :2], 1: np.s_[:2, :2]}
    goal = torch.tensor([0.0, 1.0])[:, None, None, None].expand(2, 3, 3, 3)

    def cost(pred):
        samples.render = lambda _, i: (0.0, pred[i] - goal[i])
        return samples.objective(None, (0, 1))

    assert cost(goal).item() == 0.0
    assert cost(goal + 0.125).item() == 0.0
    assert cost(goal * 0).item() > 0.8
    elsewhere = goal.clone()
    elsewhere[0, 2, 2] = 5.0
    assert cost(elsewhere).item() == 0.0


def test_aperture_clearance_is_local_allows_dark_iris_and_zero_observations():
    e = torch.zeros((2, 3, 3))
    v = torch.tensor([[0.4, 0.1, 0.1], [0.1, 1.0, 0.1]], requires_grad=True)
    coords = torch.tensor([[0, 1, 2], [0, 1, 1]])
    w = torch.tensor([1.0, 1.0, 0.0])
    loss = exposure_loss(e, v, coords, w)
    loss.backward()
    assert v.grad[0, 0] < 0 and torch.count_nonzero(v.grad) == 1
    assert exposure_loss(e, v, coords[:, :0], w[:0]).item() == 0.0
    assert exposure_loss(e, v.detach() * 0 + 1, coords, w).item() == 0.0


def test_motion_fit_requires_matching_combined_checkpoint_and_recorded_driver(tmp_path):
    actor = tmp_path / "actor.json"
    src = dict(driver="registered", actions="same", checkpoint="initial")
    (tmp_path / "fit.json").write_text(json.dumps(dict(source=src, checkpoint_sha256="combined")))
    inputs = dict(src, checkpoint="combined")
    validate_parent(actor, inputs)
    for name in ("driver", "checkpoint", "actions"):
        with pytest.raises(ValueError):
            validate_parent(actor, {**inputs, name: "different"})
