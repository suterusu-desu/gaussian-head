"""Small CPU-only checks for landmark, camera and timing conventions."""

import json

import numpy as np
import pytest

from gaussian_head_actor.raw.geometry import project
from gaussian_head_actor.raw.tracking import (
    SEGMENTS,
    WINDOWS,
    Landmarks,
    frames,
    read_config,
    samples,
    segments,
)
from gaussian_head_actor.raw.tracking_held import poses
from gaussian_head_actor.raw.tracking_solve import Subject, batch, solve_anchor


def test_capture_protocol(tmp_path):
    path = tmp_path / "raw.json"
    path.write_text(json.dumps({"asset_root": "inputs", "dynamic_raw": ["take.npy"], "mesh_tflite": "model"}))
    config = read_config(path)
    assert config["dynamic_raw"] == [tmp_path / "inputs" / "take.npy"]
    assert config["mesh_tflite"] == tmp_path / "inputs" / "model"
    assert segments(config) == SEGMENTS
    with pytest.raises(ValueError, match="contiguous"):
        segments({"segments": [(0, 180), *SEGMENTS[1:]]})
    np.testing.assert_array_equal(samples(240), [*range(0, 240, 3), 239])
    np.testing.assert_array_equal(samples(4), [0, 3])
    np.save(tmp_path / "wrong.npy", np.zeros((1, 12, 12, 3), np.uint8))
    with pytest.raises(ValueError, match="720"):
        frames(tmp_path / "wrong.npy", 1)


def test_adaptive_landmark_uncertainty(monkeypatch):
    lm = Landmarks(None)
    calls = []

    def detect_stub(image, x, y, side, *, fixed=False):
        calls.append((x, y, side, fixed))
        return np.broadcast_to([x, y], (478, 2))

    monkeypatch.setattr(lm, "project", detect_stub)
    pts, sd = lm.detect(None)
    assert len(calls) == 4 and all(v[-1] for v in calls)
    np.testing.assert_allclose(pts[0], np.median(np.array(WINDOWS)[:, :2], axis=0))
    assert sd.shape == (478,) and sd.min() > 0
    calls.clear()
    pts, sd = lm.detect(None, (360, 340, 700))
    assert len(calls) == 4 and not any(v[-1] for v in calls)
    np.testing.assert_allclose(pts[0], [360 - 2 / 3, 340 + 2 / 3])
    assert sd.shape == (478,) and sd.min() > 0


def test_held_calibration_uses_take_local_indices():
    e = np.broadcast_to(np.arange(1152)[:, None], (1152, 383))
    (blink, smile, jaw), wide = poses(SEGMENTS, e)
    np.testing.assert_allclose(blink[:200], 0.65 * 43 + 0.35 * (912 + 41))
    assert not blink[200:].any()
    np.testing.assert_array_equal(smile, 192 + 80)
    np.testing.assert_array_equal(jaw, 912 + 156)
    np.testing.assert_array_equal(wide, 672 + 165)


def test_barycentric_correspondence(tmp_path):
    np.savez(tmp_path / "actor.npz", v=np.eye(3), basis=np.zeros((383, 3, 3)))
    np.savez(tmp_path / "model.npz", vertex_groups=np.ones((1, 3)), vertex_group_names=["skin_exterior"])
    np.savez(tmp_path / "camera.npz", K=[[1200, 0, 360], [0, 1200, 360], [0, 0, 1]])
    data = {
        "subject": tmp_path / "actor.npz",
        "gnm_model": tmp_path / "model.npz",
        "scene_npz": tmp_path / "camera.npz",
        "landmarks": tmp_path / "lm.txt",
    }
    anchors = np.tile([0, 0.333, 1, 0.333, 2, 0.333], (68, 1))
    np.savetxt(data["landmarks"], anchors)
    subject = Subject(data)
    np.testing.assert_allclose(subject.lm, 0.333)
    assert subject.beta.shape == (383, 68, 3)
    anchors[0, 0] = -1
    np.savetxt(data["landmarks"], anchors)
    with pytest.raises(ValueError, match="barycentric"):
        Subject(data)


def test_camera_pose_roundtrip():
    pytest.importorskip("cv2")
    k = np.array([[1200, 0, 360], [0, 1200, 360], [0, 0, 1]])
    xyz = np.random.default_rng(2).normal(size=(68, 3)) * 25
    W = batch(np.array([[0.11, -0.32, 0.01, 2.0, -14.0, 750.0]]))[0]
    r, t = solve_anchor(xyz, project(xyz, W, k), k)
    np.testing.assert_allclose(batch(np.hstack((r.T, t.T)))[0], W, atol=2e-5)
