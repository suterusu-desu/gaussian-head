from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_head_actor.volumetric.context import AssetContext, file_sha256
from gaussian_head_actor.volumetric.direct import DirectDrive, _statistics, _study
from gaussian_head_actor.volumetric.stage import VolumetricStage
from gaussian_head_actor.volumetric.train.appearance_views import _mask


def example(subject="", mesh=""):
    basis = np.zeros((200, 2))
    basis[0, 0] = basis[100, 1] = -3
    return DirectDrive(np.zeros(350), np.eye(350), np.array([9., 9.]), basis,
                       basis.T / 9., subject, mesh)


def test_independent_closure_and_open_eye():
    drive = example()
    e = np.zeros((4, 383))
    e[:, [0, 100]] = 3
    e[3, 0] = 4.5
    e[:, 350:] = 9
    e[:, 230] = 8
    out = drive.map(e, [[0, 1], [.2, .4], [1, 0], [0, 1]])
    gap = drive.rest_gap + out[:, :200] @ drive.gap_basis
    np.testing.assert_allclose(gap, [[-2.8, 0], [-1.4, 0], [0, -2.8], [-4.5, 0]], atol=1e-6)
    np.testing.assert_array_equal(out[:, 350:], e[:, 350:])
    assert (out[:, 230] == 7).all() and (e[:, 230] == 8).all()


def test_external_fit_subtracts_rest_only_once_and_forwards_camera():
    stage = SimpleNamespace(render=lambda *args, **kwargs: (args, kwargs))
    e = np.full(383, 2.)
    args, opts = VolumetricStage.render_direct(stage, example(), e, [1, 1], "g", "W", "K",
                                               rest=np.ones(383), return_alpha=True)
    np.testing.assert_array_equal(args[0], np.ones(383))
    assert args[1:] == ("g", "W", "K", 800) and opts == {"return_alpha": True}
    for bad in ([1], [np.nan, 0], [-.1, 1]):
        with pytest.raises(ValueError):
            example().map(e, bad)


def test_clip_mass_independent_of_duration_and_no_held_frames(tmp_path):
    x = np.zeros((2, 383))
    x[0] = 6
    x[1] = 777
    path = tmp_path / "registration.npz"
    np.savez(path, e=x, train=[True, False], hold=[False, True], valid=[True, True])
    mean, cov = _statistics(np.zeros_like(x), [np.repeat(_study(path), 10, axis=0)])
    np.testing.assert_allclose(mean, 1.)
    np.testing.assert_allclose(cov, 5.)
    np.savez(path, e=x, train=[True, True], hold=[False, True], valid=[True, True])
    with pytest.raises(ValueError, match="split"):
        _study(path)


def test_portable_map_is_rig_bound(tmp_path):
    ctx = AssetContext(subject=tmp_path / "subject", rest_mesh=tmp_path / "mesh")
    ctx.subject.write_bytes(b"one")
    ctx.rest_mesh.write_bytes(b"two")
    drive = example(file_sha256(ctx.subject), file_sha256(ctx.rest_mesh))
    path = tmp_path / "drive.npz"
    drive.save(path)
    np.testing.assert_array_equal(DirectDrive.load(path, ctx).projection, drive.projection)
    ctx.rest_mesh.write_bytes(b"three")
    with pytest.raises(ValueError, match="different subject"):
        DirectDrive.load(path, ctx)


def test_focus_masks_keep_skin_and_upper_teeth_separate():
    xy = np.full((478, 2), 60.)
    xy[[33, 263, 152, 17]] = [[10, 10], [110, 10], [60, 112], [60, 77]]
    xy[[1, 2]] = [[19, 107], [100, 107]]
    xy[[78, 13, 308, 14]] = [[40, 60], [60, 50], [80, 60], [60, 70]]
    xy[[191, 80, 81, 82]] = [48, 55]
    xy[[312, 311, 310, 415]] = [72, 55]
    xy[[324, 318, 402, 317]] = [72, 65]
    xy[[87, 178, 88, 95]] = [48, 65]
    jaw = _mask(xy, (120, 120), "jaw")
    teeth = _mask(xy, (120, 120), "dental", np.full(120, 60))
    assert teeth[55, 60] > teeth[65, 60] > 0
    assert jaw[55, 60] == jaw[112, 60] == teeth[90, 60] == 0
    assert jaw[90, 60] == 255
    assert not _mask(xy, (120, 120), "dental").any()
