"""Synthetic CPU contracts for native registered-capture training and dense growth."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.volumetric.train import RegisteredCapture, SplitSpec, training_windows
from gaussian_head_actor.volumetric.train.canonical_stage import (
    grow_motion_aware_density, subdivide_neutral, transfer_response_weights,
)
from gaussian_head_actor.volumetric.train.data import read_motion
from gaussian_head_actor.volumetric.train.finetune import _flow_loss, _write_candidate


def _capture(tmp_path):
    root = tmp_path / "arrays"
    root.mkdir()
    frames = np.lib.format.open_memmap(root / "rgb.npy", "w+", shape=(6, 720, 720, 3), dtype="uint8")
    frames[:, 0, 0, 0] = np.arange(6)
    del frames
    W = np.repeat(np.eye(4)[None], 4, axis=0)
    K = np.repeat(np.eye(3)[None], 4, axis=0)
    np.savez(root / "neutral.npz", W=W[:2], K=K[:2])
    np.savez(root / "registration.npz", W=W)
    np.savez(root / "driver.npz", W=W, K=K, e=np.zeros((4, 383)), g=np.zeros((4, 2)))
    np.savez(root / "features.npz", xy=np.zeros((4, 478, 2)))
    np.savez(root / "glr.npz", landmark_indices=[0], dyn_xy=np.zeros((4, 1, 2)), dyn_sig=np.ones((4, 1)))
    keys = "eye_xy eye_closed eye_gap eye_span eye_conf iris_xy iris_conf glint_xy glint_conf"
    keys += " lip_xy lip_gap lip_conf lip_closed"
    np.savez(root / "observations.npz", camera=W, K=K[0], check=[False, True, False, False],
             **{key: np.zeros((4, 2)) for key in keys.split()})
    np.save(root / "torso.npy", np.zeros((4, 6)))
    data = dict(
        asset_root="arrays", training_frames="rgb.npy", scene_npz="neutral.npz",
        aligned_npz="registration.npz", driver="driver.npz", features_npz="features.npz",
        glr_landmarks_npz="glr.npz", measure_dir=".", tracks_dir=".", motion_dir=".",
        torso="torso.npy", split=dict(segments=[[0, 2], [2, 4]], blocks=[[[1, 2]], []],
                                      neutral_count=2, neutral_check=[1]),
    )
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_raw_manifests_play_back_all_performances_and_orbit(tmp_path):
    from gaussian_head_actor.raw.registration import review_ranges
    from gaussian_head_actor.volumetric.studio_tracks import Captures

    path = _capture(tmp_path)
    source = RegisteredCapture.from_json(path)
    data = json.loads(path.read_text())
    data.update(review_ranges(source.sequence.split))
    path.write_text(json.dumps(data))
    player = Captures(path)
    assert [(t.count, t.start, t.neutral) for t in player.tracks] == [
        (2, 0, False), (2, 2, False), (2, 4, True)
    ]
    for tr in player.tracks:
        for i in range(tr.count):
            np.testing.assert_array_equal(player.source(tr, i), source.sequence.image(tr.start + i))
            assert player.pose(tr, i)[0].shape == (383,)


def test_prediction_overrides_only_the_selected_take(tmp_path):
    cap = RegisteredCapture.from_json(_capture(tmp_path))
    before = cap.e.copy(), cap.g.copy()
    path = tmp_path / "fit.npz"
    np.savez(path, expr=np.ones((2, 383)), gaze_deg=-np.ones((2, 2)))
    e, g = cap.prediction_seeds([("2", path)])
    np.testing.assert_array_equal(e[:2], before[0][:2])
    np.testing.assert_array_equal(g[:2], before[1][:2])
    assert (e[2:] == 1).all() and (g[2:] == -1).all()
    np.testing.assert_array_equal(cap.e, before[0])
    np.testing.assert_array_equal(cap.g, before[1])
    with pytest.raises(ValueError, match="duplicate"):
        cap.prediction_seeds([(1, path), (1, path)])
    with pytest.raises(ValueError, match="Invalid"):
        cap.prediction_seeds([(0, path)])
    np.savez(path, expr=np.ones((3, 383)), gaze_deg=np.ones((3, 2)))
    with pytest.raises(ValueError, match="shape"):
        cap.prediction_seeds([(1, path)])
    np.savez(path, expr=np.ones((2, 383)), gaze_deg=np.full((2, 2), np.nan))
    with pytest.raises(ValueError, match="finite"):
        cap.prediction_seeds([(1, path)])


def test_inspect_splits_and_relative_paths(tmp_path):
    cap = RegisteredCapture.from_json(_capture(tmp_path))
    assert cap.driver == tmp_path / "arrays" / "driver.npz"
    assert cap.summary() == dict(resolution=720, dynamic=4, held=0, orbit=2, pose_width=383,
                                  tracked_torso=True, fit_frames=4, regression_frames=2,
                                  segments=[[0, 2], [2, 4]])
    windows = training_windows(cap.sequence, np.random.default_rng(3))
    assert sorted(windows) == [[0], [2, 3], [4]]
    assert [cap.sequence.image(i)[0, 0, 0] for i in range(6)] == list(range(6))


def test_reject_bad_track_and_disagreeing_split(tmp_path):
    path = _capture(tmp_path)
    np.save(tmp_path / "arrays" / "torso.npy", np.full((4, 6), np.nan))
    with pytest.raises(ValueError, match="torso"):
        RegisteredCapture.from_json(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["split"]["blocks"] = [[], []]
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="labels"):
        RegisteredCapture.from_json(path)


def test_temporal_windows_cover_every_fit_view_once_without_crossing_takes_or_checks():
    split = SplitSpec()
    dynamic = split.dyn_check()
    held = np.tile(np.arange(60) % 8 == 3, 4)
    ranges = list(split.segments) + [(a, a + 60) for a in range(len(dynamic), len(dynamic) + len(held), 60)]
    seq = SimpleNamespace(ranges=ranges, dyn_size=len(dynamic), check=np.r_[dynamic, held],
                          size=len(dynamic) + len(held), split=split)
    rng = np.random.default_rng
    windows = training_windows(seq, rng(892))
    assert windows == training_windows(seq, rng(892))
    assert windows != training_windows(seq, rng(893))
    all_frames = [i for w in windows for i in w]
    assert sorted(all_frames) == [*np.flatnonzero(~seq.check), *(split.neutral_train() + seq.size)]
    for w in windows:
        assert len(w) <= 5
        if len(w) > 1:
            assert w == list(range(w[0], w[0] + len(w)))
            assert any(a <= w[0] <= w[-1] < b for a, b in split.segments)


@pytest.mark.parametrize("padding", [0, 1])
def test_timing_accepts_optional_last_row_and_validates_confidence(tmp_path, padding):
    path = tmp_path / "motion.npy"
    raw = np.zeros((3 + padding, 180, 180, 4), dtype=np.float16)
    raw[..., 2] = 0.5
    raw[2, 5, 7, :2] = [-2, 6]
    np.save(path, raw)
    flow = read_motion(path, 4)
    assert flow.shape == (3, 180, 180, 3)
    np.testing.assert_array_equal(flow[2, 5, 7], [-2, 6, 0.5])
    del flow
    raw[2, 5, 7, 2] = -1.0
    np.save(path, raw)
    with pytest.raises(ValueError, match="confidence"):
        read_motion(path, 4)


def test_flow_residual_tracks_correspondence_and_backpropagates():
    axis = torch.arange(2, 720, 4, dtype=torch.float32)
    grid = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1)
    old = torch.zeros((720, 720, 3))
    old[:, 100:200] = 1
    new = torch.roll(old, 24, dims=1).requires_grad_()
    flow = torch.zeros((180, 180, 3))
    flow[..., 2] = 1
    wrong = _flow_loss(new, old, flow, grid)
    flow = flow.clone()
    flow[..., 0] = 24
    aligned = _flow_loss(new, old, flow, grid)
    assert aligned < wrong / 10
    wrong.backward()
    assert torch.isfinite(new.grad).all() and new.grad.abs().sum() > 0
    assert _flow_loss(new, old, flow * 0, grid) == 0


def test_checkpoint_preserves_non_fitted_weights_and_descriptors(tmp_path):
    src, dst = tmp_path / "src.pt", tmp_path / "dst.pt"
    model = dict(source="dense1", angular_integral=True, cervical=dict(rank=16))
    geometry = torch.tensor([[2.3, 1.8, -1.0]])
    weights = {"finish.shading": torch.zeros(2), "geometry": geometry}
    torch.save(dict(model=model, step=8, weights=weights), src)
    prior = src.read_bytes()
    _write_candidate(src, dst, {"finish.shading": torch.ones(2)}, 5)
    saved = torch.load(dst, weights_only=True)
    assert saved["model"] == model and saved["step"] == 13
    assert saved["weights"].keys() == weights.keys()
    torch.testing.assert_close(saved["weights"]["geometry"], geometry)
    torch.testing.assert_close(saved["weights"]["finish.shading"], torch.ones(2))
    assert src.read_bytes() == prior
    with pytest.raises(ValueError, match="Bad update"):
        _write_candidate(src, dst, {"finish.shading": torch.full((2,), torch.nan)}, 1)


def test_neutral_growth_preserves_centroid_and_parent_indices():
    x = torch.tensor([[2.0, 3.0, 4.0]])
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    s = torch.tensor([[1.0, 0.3, 0.2]])
    field = (x, q, s, torch.tensor([0.75]), x, torch.ones(1, 15, 3))
    parent = torch.zeros(1, dtype=torch.long)
    args = (field, parent, torch.tensor([1]), torch.ones(1))
    assert subdivide_neutral(*args, torch.zeros(1, 1))[0] is field
    child, mapping = subdivide_neutral(*args, torch.ones(1, 1))
    assert mapping.tolist() == [0, 0]
    torch.testing.assert_close(child[0].mean(0), x[0])
    torch.testing.assert_close(((child[0] - x).square() + child[2].square()).mean(0), s[0].square())


def test_motion_growth_preserves_measured_hair_and_visible_moments(tmp_path):
    # An observed cheek broad enough for two axes, an observed thin cheek,
    # a hair Gaussian and one cheek without coverage.
    field = SimpleNamespace(
        part=torch.tensor([0, 0, 1, 0]),
        parent=torch.tensor([51, 73, 83, 72]),
        x=torch.tensor([[0., 38., -63.], [2., 36., -65.], [9., -40., -36.], [-3., 37., -67.]]),
        q=torch.tensor([[1., 0., 0., 0.]]).repeat(4, 1),
        R=torch.eye(3).repeat(4, 1, 1),
        s=torch.tensor([[1., .8, .2], [.14, 1., .08], [.2, 1., .5], [.4, 1., .4]]),
        o=torch.tensor([.47, .5, .6, .75]),
        c=torch.arange(12, dtype=torch.float32).reshape(4, 3) * .02,
        H=torch.ones(4, 15, 3) * .013,
    )
    evidence = torch.ones(2, 4, 8)
    evidence[..., 0] = 4
    evidence[:, -1] = 0
    torch.save(dict(mass=evidence), tmp_path / "visibility.pt")
    origin = grow_motion_aware_density(SimpleNamespace(A=field), tmp_path / "visibility.pt", tmp_path)
    assert origin.bincount().tolist() == [4, 2, 1, 1]
    dense = torch.load(tmp_path / "rest.pt", weights_only=True)
    torch.testing.assert_close(dense["parents"], field.parent[origin])
    for k in "xqsocH":
        torch.testing.assert_close(dense[k][2:4], getattr(field, k)[2:4])
    for i in (0, 1):
        sel = origin == i
        offsets = dense["x"][sel] - field.x[i]
        torch.testing.assert_close(offsets.mean(0), torch.zeros(3))
        torch.testing.assert_close(
            (offsets.square() + dense["s"][sel].square()).mean(0), field.s[i].square()
        )
        depth = -torch.log1p(-dense["o"][sel]) * dense["s"][sel].prod(1)
        torch.testing.assert_close(depth.sum(), -torch.log1p(-field.o[i]) * field.s[i].prod())


def test_bad_dense_ancestry_rejected_before_copy():
    src = SimpleNamespace(A=SimpleNamespace(parent=torch.tensor([8, 9])))
    dest = SimpleNamespace(A=SimpleNamespace(parent=torch.tensor([8, 9, 8])))
    with pytest.raises(ValueError, match="origin"):
        transfer_response_weights(torch.tensor([0, 1, 1]), src, dest)
