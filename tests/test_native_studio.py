"""CPU-only control scheduling, camera registration and optional offscreen Qt exercises."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from gaussian_head.volumetric.studio_tracks import Captures, difference, independent


def manifest(tmp_path):
    data = tmp_path / "inputs"
    data.mkdir()
    frames = np.arange(7, dtype=np.uint8)[:, None, None, None]
    np.save(data / "images.npy", np.broadcast_to(frames, (7, 32, 32, 3)))
    e = np.zeros((5, 383), np.float32)
    e[:, 0] = np.arange(5)
    W = np.tile(np.eye(4), (5, 1, 1))
    W[:, 0, 3] = np.arange(5)
    K = np.tile(np.eye(3), (5, 1, 1))
    np.savez(data / "driver.npz", e=e, g=e[:, :2], W=W, K=K)
    np.save(data / "torso.npy", e[:, :6])
    np.savez(data / "scene.npz", W=W[2:], K=K[2:])
    descriptor = tmp_path / "tracks.json"
    descriptor.write_text(
        json.dumps(
            {
                "asset_root": "inputs",
                "training_frames": "images.npy",
                "driver": "driver.npz",
                "torso": "torso.npy",
                "scene_npz": "scene.npz",
                "takes": [{"start": 0, "count": 2}, {"start": 2, "count": 2}],
                "orbit_start": 4,
                "fps": 24,
            }
        )
    )
    return descriptor


def test_registered_takes_keep_orbit_and_pose_indices_separate(tmp_path):
    capture = Captures(manifest(tmp_path))
    first, second, orbit = capture.tracks
    assert first.fps == 24 and second.count == 2 and orbit.neutral
    e, g, w, _k, torso = capture.pose(second, 1)
    assert e[0] == g[0] == w[0, 3] == torso[0] == 3
    assert capture.images[second.start + 1, 0, 0, 0] == 3
    e, g, w, _k, torso = capture.pose(orbit, 1)
    assert not e.any() and not g.any() and w[0, 3] == 3 and torso is None
    assert capture.images[orbit.start + 1, 0, 0, 0] == 5
    with pytest.raises(ValueError, match="frame"):
        capture.pose(second, 2)


def test_stereo_registration_resolves_original_view_and_driver_indices(tmp_path):
    path = manifest(tmp_path)
    data = tmp_path / "inputs"
    np.savez(data / "held1.npz", index=np.array([2]))
    path.write_text(
        json.dumps({**json.loads(path.read_text()), "measure_dir": ".", "held_mattes": ["images.npy"]})
    )
    capture = Captures(path)
    stereo = capture.tracks[-1]
    assert stereo.stereo == 0 and stereo.count == 1 and not stereo.neutral
    assert capture.pose(stereo, 0)[0][0] == 4
    assert capture.source(stereo, 0)[0, 0, 0] == 2
    np.savez(data / "held1.npz", index=np.array([-1]))
    with pytest.raises(ValueError, match="stereo"):
        Captures(path)


@pytest.mark.parametrize(
    "bad",
    [
        {"orbit_start": 2},
        {"takes": [{"start": 2, "count": 4}]},
        {"fps": float("nan")},
    ],
)
def test_invalid_track_alignment_fails_closed(tmp_path, bad):
    path = manifest(tmp_path)
    path.write_text(json.dumps({**json.loads(path.read_text()), **bad}))
    with pytest.raises(ValueError):
        Captures(path)


def test_independent_studies_preserve_fixed_and_moving_controls():
    _, _, moving, fixed, held, blink = independent()
    assert moving.count == fixed.count == 2340
    for index in range(moving.count):
        q = moving.controls(index)
        f = fixed.controls(index)
        assert f["yaw"] == f["pitch"] == 0.0
        assert q | {"yaw": 0.0, "pitch": 0.0} == f
    assert held.controls(202)["jaw"] == 1.0
    assert blink.blink and blink.controls(36)["blink"] == 0.5
    assert blink.controls(155)["yaw"] == -30.0


def test_difference_is_absolute_and_saturates_in_both_directions():
    a = np.array([0, 5, 255], np.uint8)
    b = np.array([255, 3, 0], np.uint8)
    assert difference(a, b, 6).tolist() == [255, 12, 255]
    with pytest.raises(ValueError):
        difference(a, b[:1], 4)


def test_studio_offscreen_with_synthetic_cpu_frames(tmp_path, monkeypatch):
    """Exercise the event loop and reference switch, without any GPU or actor."""
    pytest.importorskip("PySide6")
    from gaussian_head.volumetric import studio, studio_model
    from gaussian_head.volumetric.raster import make_stage_cam

    observed = []

    class TestStage:
        def __init__(self, ctx, **opts):
            assert opts["fade"] is False and opts["base"] == 0
            self.A = SimpleNamespace(x=range(32))
            self.device = "cpu"

        @staticmethod
        def prepare(q, n):
            w, k = make_stage_cam(q["yaw"], q["pitch"], res=n, zoom=q["zoom"], device=None)
            return np.array([q.get("blink", 0.0)]), np.zeros(2), w, k

        @staticmethod
        def render(e, g, w, k, n, *, torso=None, presentation_base=None):
            observed.append((n, presentation_base))
            return np.full((n, n, 3), round(36 * e[0]), np.uint8)

        @staticmethod
        def read(frame):
            return frame

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(studio_model, "VolumetricStage", TestStage)
    monkeypatch.setattr(studio_model.torch.cuda, "get_device_name", lambda device: "Synthetic CPU")
    monkeypatch.setattr(studio_model.torch, "set_num_threads", lambda n: None)
    config = tmp_path / "actor.json"
    config.write_text("{}")
    out = tmp_path / "out"
    assert studio.launch(config, tracks=manifest(tmp_path), size=720, out=out, test=True) == 0
    assert (out / "capture-8-difference.png").is_file()
    with Image.open(out / "capture-7-frame-1.png") as image:
        assert image.size == (32, 32)
        assert image.getpixel((0, 0)) == (108, 108, 108)
    assert set(observed) == {(720, 3), (32, None)}
    assert json.loads(next(out.glob("frame-*.json")).read_text())["controls"]["smile"] == 1.0


def test_cli_propagates_studio_exit_status(monkeypatch, capsys):
    from gaussian_head import cli
    from gaussian_head.volumetric import studio

    def fake(config, **options):
        assert config.name == "runtime.json"
        assert options["tracks"].name == "tracks.json"
        assert options["test"] and not options["accelerate"] and not options["reuse"]
        return 1

    args = ["volumetric-studio", "runtime.json", "--tracks", "tracks.json", "--test", "--no-live"]
    monkeypatch.setattr(studio, "launch", fake)
    with pytest.raises(SystemExit, match="Studio exited with status 1"):
        cli.main(args)
    monkeypatch.setattr(studio, "launch", lambda *a, **kw: 0)
    cli.main(args)
    assert json.loads(capsys.readouterr().out) == {"status": "closed", "test": True}
