"""CPU-only control scheduling, camera registration and optional offscreen Qt exercises."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from gaussian_head_actor.volumetric.studio_tracks import Captures, difference, independent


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
    assert capture.source_video(stereo, 0) is None
    np.savez(data / "held1.npz", index=np.array([2]), frame=np.array([27]))
    source = data / "scene.npz"
    with np.load(source) as f:
        matrices = dict(f)
    np.savez(source, **matrices, names=["0000.bmp", "v0238.bmp", "v0239.bmp"])
    capture = Captures(path)
    assert capture.source_video(capture.tracks[1], 1) == ("Take 2", 1)
    assert capture.source_video(capture.tracks[2], 1) == ("vertical", 238)
    assert capture.source_video(capture.tracks[2], 2) == ("vertical", 239)
    assert capture.source_video(capture.tracks[-1], 0) == ("held-1", 27)
    assert capture.source_index(capture.tracks[-1], 0) == 2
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


def test_extended_score_exercises_held_jaw_and_release_without_changing_existing_scores():
    from gaussian_head_actor.volumetric.joint_effort import activation

    tracks = independent(effort=True)
    for original, same in zip(independent(), tracks[:-1], strict=True):
        assert original.title == same.title and original.score.seq == same.score.seq
    extra = tracks[-1]
    z = np.array([activation(extra.controls(i)) for i in range(extra.count)])
    assert extra.title == "Laugh effort" and z[0] == z[-1] == 0 and z.max() == 1
    assert z[extra.score.part("Hold and turn")].min() == 1
    assert z[extra.score.part("Opposing gesture")].min() == 0
    assert np.count_nonzero((z > 0) & (z < 1)) > 50


def test_difference_is_absolute_and_saturates_in_both_directions():
    a = np.array([0, 5, 255], np.uint8)
    b = np.array([255, 3, 0], np.uint8)
    assert difference(a, b, 6).tolist() == [255, 12, 255]
    with pytest.raises(ValueError):
        difference(a, b[:1], 4)


def test_whole_head_lens_is_constant_across_all_cameras():
    import torch
    from gaussian_head_actor.volumetric.raster import inspection_zoom, make_stage_cam

    # Include a distant, low-opacity wisp at the outer radius.
    x = torch.tensor([[-48., -126., -91.], [42., 214., 36.], [176., -41., -132.]])
    s = torch.ones_like(x) * 2.4
    zoom = inspection_zoom(x, s, torch.tensor([0.9, 0.6, 0.008]))
    assert 0.0 < zoom < 0.7
    for yaw in range(-180, 181, 10):
        for pitch in (-65, -20, 0, 20, 65):
            w, k = make_stage_cam(yaw, pitch, 960, zoom, device=None)
            p = (x.numpy() @ w[:3, :3].T + w[:3, 3]) @ k.T
            xy = p[:, :2] / p[:, 2:]
            assert xy.min() > 42 and xy.max() < 918
    with pytest.raises(ValueError, match="inside"):
        inspection_zoom(x * 20, s, torch.ones(3))


def test_studio_offscreen_with_synthetic_cpu_frames(tmp_path, monkeypatch):
    """Exercise the event loop and reference switch, without any GPU or actor."""
    pytest.importorskip("PySide6")
    from gaussian_head_actor.volumetric import studio, studio_model
    from gaussian_head_actor.volumetric.raster import make_stage_cam

    observed = []

    class TestStage:
        def __init__(self, ctx, **opts):
            assert opts["fade"] is False and opts["base"] == 0
            self.A = SimpleNamespace(x=studio_model.torch.full((32, 3), 90.0),
                                     s=studio_model.torch.ones(32, 3), o=studio_model.torch.ones(32))
            self.device = "cpu"

        @staticmethod
        def prepare(q, n):
            w, k = make_stage_cam(q["yaw"], q["pitch"], res=n, zoom=q["zoom"], device=None)
            return np.array([q.get("blink", 0.0)]), np.zeros(2), w, k

        @staticmethod
        def render(e, g, w, k, n, *, torso=None, presentation_base=None, return_alpha=False):
            observed.append((n, presentation_base))
            frame = np.full((n, n, 3), round(36 * e[0]), np.uint8)
            if return_alpha:
                assert presentation_base is None
                return frame, studio_model.torch.zeros(n, n, 1)
            return frame

        @staticmethod
        def read(frame):
            return frame

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(studio_model, "VolumetricStage", TestStage)
    monkeypatch.setattr(studio_model.torch.cuda, "get_device_name", lambda device: "Synthetic CPU")
    monkeypatch.setattr(studio_model.torch, "set_num_threads", lambda n: None)
    config = tmp_path / "actor.json"
    for name in ("subject.npz", "stage2.pt", "rest.pt", "ocular.npz"):
        (tmp_path / name).write_bytes(name.encode())
    config.write_text(json.dumps({"calibration": {"ocular": "ocular.npz"}}))
    out = tmp_path / "out"
    assert studio.launch(config, tracks=manifest(tmp_path), size=720, out=out, test=True) == 0
    assert (out / "capture-8-difference.png").is_file()
    with Image.open(out / "capture-7-frame-1.png") as image:
        assert image.size == (32, 32)
        assert image.getpixel((0, 0)) == (108, 108, 108)
    assert set(observed) == {(720, 3), (720, None), (32, None)}
    assert (out / "whole-head.png").is_file()
    saved = json.loads(next(out.glob("frame-*.json")).read_text())
    assert saved["controls"]["smile"] == 1.0
    assert saved["actor_sha256"] == studio.file_sha256(config)
    assert saved["assets_sha256"]["calibration/ocular"] == studio.file_sha256(tmp_path / "ocular.npz")


def test_cli_propagates_studio_exit_status(monkeypatch, capsys):
    from gaussian_head_actor import cli
    from gaussian_head_actor.volumetric import studio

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
