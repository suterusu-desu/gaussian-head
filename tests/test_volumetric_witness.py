import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gaussian_head_actor.volumetric.sourceclock import full_intrinsics, interpolate
from gaussian_head_actor.volumetric.witness import border, display, match_build


def test_video_hashes_do_not_prove_the_camera_and_rig_match(tmp_path):
    from types import SimpleNamespace

    from gaussian_head_actor.volumetric.context import AssetContext

    first, second = tmp_path / "first", tmp_path / "second"
    for folder in (first, second):
        folder.mkdir()
        for key in ("subject.npz", "glr.npz", "scene.npz", "stage2.pt", "rest.pt", "response.pt"):
            (folder / key).write_bytes(key.encode())
    ctx = AssetContext(subject=first / "subject.npz", landmarks=first / "glr.npz",
                       stage2=first / "stage2.pt", rest_field=first / "rest.pt", checkpoint=first / "response.pt")

    def camera(folder):
        return SimpleNamespace(training_frames=folder / "training.npy", scene_npz=folder / "scene.npz",
                               glr_landmarks_npz=folder / "glr.npz")

    before = match_build(ctx, camera(first))
    with pytest.raises(ValueError, match="same raw reconstruction"):
        match_build(ctx, camera(second))
    other = camera(first)
    other.scene_npz = second / "scene.npz"
    with pytest.raises(ValueError, match="same raw reconstruction"):
        match_build(ctx, other)
    ctx.checkpoint.write_bytes(b"new")
    assert match_build(ctx, camera(first))["checkpoint"] != before["checkpoint"]


def test_review_frame_keeps_original_crown_ears_and_throat():
    for height in (720, 960):
        raw = np.full((height, 720, 3), 238, dtype="u1")
        raw[0, -1] = 144
        raw[-1, 0] = 76
        out = display(raw)
        start = (960 - height) // 2
        np.testing.assert_array_equal(out[start:start + height, 120:-120], raw)
        assert (out[..., 0] == 238).sum() == height * 720 - 2
        assert np.all(out[:, :120] == 22)
    with pytest.raises(ValueError, match="exceeds"):
        display(np.zeros((1000, 720, 3), "u1"))


def test_one_wide_lens_keeps_anatomical_support_at_every_camera():
    W = np.repeat(np.eye(4)[None], 21, axis=0)
    W[:, :3, 3] = [-18, 29, 1432]
    W[:, :3, :3] = Rotation.from_euler("y", np.linspace(-177, 177, len(W))[:, None], degrees=True).as_matrix()
    hull = np.array([[-136, 17, 47], [114, -17, -52], [-6, -143, 115], [2, 179, -47]])
    K = full_intrinsics(W, hull, padding=0.1)
    for camera in W:
        p = (hull @ camera[:3, :3].T + camera[:3, 3]) @ K.T
        pixels = p[:, :2] / p[:, 2:]
        assert pixels.min() >= 95.99 and pixels.max() < 864.01
    for idx in ((0, 300), (5, -3), (3, 20), (-2, 12), (33, 3)):
        alpha = np.zeros((960, 960, 1))
        alpha[idx] = 0.003
        assert border(alpha) > 0.5 / 255.0


def test_between_camera_estimates_never_replace_a_measurement():
    W = np.repeat(np.eye(4, dtype="f")[None], 3, axis=0)
    W[:, :3, 3] = [[0, 0, 1280], [45, 0, 1180], [45, 0, 1250]]
    W[:, :3, :3] = Rotation.from_euler("y", [[0], [170], [-170]], degrees=True).as_matrix()
    keys = np.array([2, 6, 10])
    out = interpolate(keys, W, 12, poses=True)
    np.testing.assert_array_equal(out[keys], W)
    np.testing.assert_allclose(out[0], W[0])
    np.testing.assert_allclose(out[-1], W[2])
    assert out[8, 0, 0] == pytest.approx(-1.0)
    assert out[4, 2, 3] == pytest.approx(1230.0)
    with pytest.raises(ValueError, match="ordered"):
        interpolate(keys[::-1], W, 12, poses=True)
    W[-1, :3] = 0
    with pytest.raises(ValueError, match="orientation"):
        interpolate(keys, W, 12, poses=True)
