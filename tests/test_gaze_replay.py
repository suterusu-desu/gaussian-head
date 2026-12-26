# SPDX-License-Identifier: MIT
"""Synthetic CPU tests for the opt-in source-driven gaze replay."""

import json

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.gaze_replay.__main__ import _draw
from gaussian_head_actor.raw.gaze_replay.camera import _join, gaps
from gaussian_head_actor.raw.gaze_replay.observe import (
    digest,
    load_observations,
    observe,
    write_archive,
)
from gaussian_head_actor.raw.gaze_replay.packet import FORMAT, _commands, _decode
from gaussian_head_actor.raw.gaze_replay.solve import _phase, solve
from gaussian_head_actor.raw.tracking import samples


def packet():
    frames = np.setdiff1d(samples(240), [18, 21])
    count = len(frames)
    rows = np.full(240, -1)
    rows[frames] = np.arange(count) + 1152
    reserved = np.zeros(240, bool)
    reserved[frames[3::8]] = True
    camera = np.eye(4, dtype="f")
    camera[2, 3] = 1000
    lens = np.array([[900, 0, 360], [0, 900, 360], [0, 0, 1]], dtype="f")
    return {
        "format": FORMAT, "subject_hash": "test", "rows": rows, "reserved": reserved,
        "expressions": np.zeros((count, 383), "f"), "directions": np.zeros((count, 2), "f"),
        "transforms": np.tile(camera, (count, 1, 1)), "intrinsics": np.tile(lens, (count, 1, 1)),
        "body": np.zeros((count, 6), "f"), "estimated_frames": np.arange(16, 24),
        "upper": np.ones((8, 200), "f"), "gaze": np.ones((8, 2), "f"), "camera": np.tile(camera, (8, 1, 1)),
        "blink": np.tile(np.array([0.25, 0.75], "f"), (8, 1)),
    }


def test_motion_archive_cannot_be_used_as_a_registration_driver(tmp_path):
    data = packet()
    data["expressions"][:] = np.linspace(-1, 1, len(data["expressions"]))[:, None]
    replay_path = write_archive(tmp_path / "replay.npz", **data)
    with pytest.raises(FileExistsError):
        write_archive(replay_path, **data)
    with np.load(replay_path) as archive:
        assert not set(archive.files) & {"e", "g", "W", "K"}
        replay = _decode(archive, {"subject_hash": "test"})
    original = replay.baseline
    for i in range(240):
        e, g, w, k, torso = replay.packet(i)
        np.testing.assert_array_equal(torso, original.torso[i])
        np.testing.assert_array_equal(k, original.K[i])
        np.testing.assert_array_equal(w, original.W[i])
        if i in range(16, 24):
            assert original.row[i] == -1 and not original.check[i] and len(e) == 595
            np.testing.assert_array_equal(e[:200], np.ones(200))
            np.testing.assert_array_equal(e[200:383], original.e[i, 200:])
            np.testing.assert_array_equal(e[383:583], original.e[i, :200])
            np.testing.assert_array_equal(e[591:595], [0.25, 0.75, 0, 0])
        else:
            np.testing.assert_array_equal(e, original.e[i])
            np.testing.assert_array_equal(g, original.g[i])
    with pytest.raises(IndexError):
        replay.packet(-1)


def test_bad_anchors_wrong_actor_and_invalid_drive_fail_closed():
    data = packet()
    with pytest.raises(ValueError, match="subject"):
        _decode(data, {"subject_hash": "another"})
    for key, site, value in [
        ("estimated_frames", 0, 15), ("upper", (0, 0), np.nan), ("camera", (0, 0, 0), -1),
        ("blink", (0, 0), 1.2), ("reserved", 17, True), ("reserved", 9, False), ("rows", 0, -1),
    ]:
        data = packet()
        data[key][site] = value
        with pytest.raises(ValueError):
            _decode(data, {})


def test_support_and_bilateral_order():
    actions = {"blink_axis": np.array([0, 0.50, 0.78, 1.0]), "frontalis": True, "quiet_brow": True}
    closure = np.array([[0, 1], [1, 0]], float)
    with pytest.raises(ValueError, match="blink"):
        _commands(actions, closure)
    actions["blink_response"] = True
    np.testing.assert_array_equal(_commands(actions, closure), [[1, 0], [0, 1]])
    # Two invented outliers while the iris is hidden must never change the inferred phase.
    position = np.column_stack([np.arange(7), np.zeros(7)])
    visible = np.array([True, True, False, False, True, True, True])
    baseline = _phase(position, visible)
    position[2:4] = [[-80, 9], [120, 6]]
    np.testing.assert_array_equal(_phase(position, visible), baseline)
    assert np.all(np.diff(baseline) > 0)


def test_camera_tangent_uses_outer_samples_but_preserves_them():
    poses = np.tile(np.eye(4, dtype="f"), (12, 1, 1))
    poses[:, 2, 3] = 1000
    poses[3:9, 1, 3] = 0.7
    old = poses.copy()
    _join(poses, np.zeros(3), np.zeros((12, 30, 2)), 2, 9)
    assert 0 < poses[3, 1, 3] < 0.3 and 0 < poses[8, 1, 3] < 0.3
    np.testing.assert_array_equal(poses[:3], old[:3])
    np.testing.assert_array_equal(poses[9:], old[9:])


def test_one_eye_blink_in_a_missing_interval():
    shot = _decode(packet(), {}).baseline
    assert gaps(shot.row, shot.check) == [(15, 24)]
    rest = np.zeros((729, 3), "f")
    rest[:, 2] = -100
    rims = np.arange(84).reshape(2, 2, 21)
    rest[rims, 0] = np.array([-28, 28])[:, None, None] + np.linspace(-10, 10, 21)
    rest[rims[:, 0], 1], rest[rims[:, 1], 1] = -4, 4
    rest[100:200, 0] = np.linspace(-40, 40, 100)
    rest[100:150, 1], rest[150:200, 1] = -20, 25
    rest[200:220, 1] = -48
    groups = {name: np.zeros(729, bool) for name in (
        "nose_region", "forehead_region", "left_temple_region", "right_temple_region",
        "left_zygomatic_region", "right_zygomatic_region", "skin_exterior", "lower_lip",
        "eyes", "eyelid_keepabove",
    )}
    groups["lower_lip"][250] = True
    groups["eyelid_keepabove"][:84] = True
    groups["skin_exterior"][:] = True
    groups["nose_region"][100:200] = True
    groups["eyes"][84:100] = True
    basis = np.zeros((383, 729, 3), "f")
    for side in range(2):
        basis[side, rims[side, 0], 1] = 4
        basis[side, rims[side, 1], 1] = -4
    xy = np.tile(rest[:, :2].astype(float) + 359.5, (240, 1, 1))
    for i, gain in enumerate([0.2, 0.55, 0.92, 0.9, 0.52, 0.18], 17):
        xy[i, :, 1] += gain * basis[0, :, 1]
    obs = {"lm": np.arange(729), "xy": xy, "sigma": np.ones((240, 729))}
    closed = np.zeros(383, "f")
    closed[:2] = 1
    upper, gaze, camera, closure = solve(rest, basis, groups, rims, shot, obs, closed)
    assert 0.85 < upper[19, 0] < 1 and np.max(np.abs(upper[:, 1:])) < 1e-5
    assert closure[19, 0] == pytest.approx(0.92)
    np.testing.assert_array_equal(camera, shot.W)
    np.testing.assert_array_equal(gaze, shot.g)
    np.testing.assert_array_equal(upper[shot.row >= 0], shot.e[shot.row >= 0, :200])


def test_native_lens_and_clipping():
    args = _decode(packet(), {}).packet(18)
    lens = args[3].copy()

    class Stage:
        def render(self, e, g, w, k, *, n, torso, return_alpha):
            assert n == (728, 728) and return_alpha
            np.testing.assert_array_equal(k[:2, 2], lens[:2, 2] + 4)
            np.testing.assert_array_equal(k[:2, :2], lens[:2, :2])
            return torch.zeros((*n, 3)), torch.ones(n)

    with pytest.raises(ValueError, match="padding"):
        _draw(Stage(), args, 4)
    np.testing.assert_array_equal(args[3], lens)


def test_observe_reuses_all_previous_measurements(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from gaussian_head_actor.raw import observations, prepare
    from gaussian_head_actor.raw.gaze_replay import observe as source

    rgb = tmp_path / "gaze.test"
    rgb.write_bytes(b"test")
    saved = tmp_path / "capture"
    saved.mkdir()
    config = tmp_path / "raw.json"
    config.write_text(json.dumps({"full_head": True, "measure_gaze_holds": True, "held_raw": [rgb.name] * 4,
                                      "mesh_tflite": "fixture"}), encoding="utf-8")
    for name in ("sources", "full_head"):
        (saved / f"{name}.json").write_text(json.dumps([{"sha256": digest(rgb)}] * 11), encoding="utf-8")
    cached = samples(240)
    prior = saved / "glr729_landmarks.npz"
    lm = np.arange(729)
    np.savez(saved / "tracked4.npz", f=cached)
    np.savez(prior, preset="vit_large", refinement_steps=1, landmark_indices=lm,
             stereo4_xy=np.zeros((len(cached), 729, 2), "f"), stereo4_sig=np.ones((len(cached), 729), "f"),
             stereo4_ok=np.ones(len(cached), bool))
    calls = []
    model = SimpleNamespace(decoder=SimpleNamespace(metadata=SimpleNamespace(landmark_indices=lm)))
    monkeypatch.setattr(observations, "_initialize", lambda threads: None)
    monkeypatch.setattr(observations, "_model", model, raising=False)
    monkeypatch.setattr(prepare, "decode_video", lambda path, n: range(n))

    def predict(model, detector, i):
        calls.append(i)
        return np.full((729, 2), i), np.ones(729)

    monkeypatch.setattr(source, "_predict", predict)
    path = observe(config, tmp_path / "dense.npz")
    data = load_observations(path, prior)
    np.testing.assert_array_equal(calls, np.setdiff1d(np.arange(240), cached))
    np.testing.assert_array_equal(data["xy"][cached], np.zeros((len(cached), 729, 2)))
    np.testing.assert_array_equal(data["xy"][calls, 0, 0], calls)
    with np.load(path) as archive:
        stale = dict(archive)
    stale["xy"][0, 0, 1] = 1
    with pytest.raises(ValueError, match="Cached"):
        load_observations(write_archive(tmp_path / "stale.npz", **stale), prior)
    rgb.write_bytes(b"different")
    with pytest.raises(ValueError, match="differs"):
        observe(config, tmp_path / "other.npz")
