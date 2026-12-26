"""Anatomical coordinates and original-raster training checks."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.framing import sensor_intrinsics
from gaussian_head_actor.raw.head_frame import HeadFrame
from gaussian_head_actor.volumetric.train.data import load_portraits
from gaussian_head_actor.volumetric.train.portrait import Portraits


def test_native_contours_restore_coordinates_and_distances_but_preserve_confidence(tmp_path):
    from gaussian_head_actor.raw.measure_contours import held_plate, to_registration

    np.save(tmp_path / "native1.npy", np.zeros((1, 960, 720, 3), dtype=np.uint8))
    K = np.array([[400, 0, 360], [0, 400, 360], [0, 0, 1.0]], "f")
    hints = np.array([[[90, 0], [360, 360], [600, 630]]], "f")
    images, xy, P, sensor = held_plate(tmp_path, 1, hints, K)
    assert images.shape[1:3] == (960, 720)
    np.testing.assert_allclose(xy, [[[0, 0], [360, 480], [680, 840]]], atol=.0001)
    np.testing.assert_allclose(P[:2, 2], [360, 480])
    z = {k: xy.copy() for k in ("eye_xy", "seam_xy", "lip_xy", "glint_xy")}
    z.update(eye_gap=np.array([12.]), lip_gap=np.array([24.]), iris_xy=np.full_like(xy, np.nan),
             iris_conf=np.array([0.]), hints=hints.copy())
    to_registration(z, sensor)
    for key in ("eye_xy", "seam_xy", "lip_xy", "glint_xy", "hints"):
        np.testing.assert_allclose(z[key], hints, atol=.0001)
    assert np.isnan(z["iris_xy"]).all() and not np.any(z["iris_conf"])
    np.testing.assert_allclose([z["eye_gap"][0], z["lip_gap"][0]], [9, 18])


def test_similarity_preserves_neutral_and_deformed_views_across_oblique_cameras():
    rng = np.random.default_rng(42)
    joints = np.array([[0, 120, 30], [0, 81, -1], [21, 6, -77], [-29, 9, -78]], "f")
    frame = HeadFrame.fitted(joints)
    verts = rng.normal(size=(73, 3)) * 60
    basis = rng.normal(size=(6, len(verts), 3))
    actor = dict(joints=joints, v=verts, basis=basis, residual=verts * 0.2,
                 R=np.eye(3) * 0.9, t=np.ones(3), identity=rng.normal(size=64))
    fit = frame.subject(actor)
    np.testing.assert_allclose(fit["joints"][2:].mean(0), [4, 4, -75], atol=1e-5)
    assert np.linalg.norm(np.diff(fit["joints"][2:], axis=0)) == pytest.approx(57.0)
    np.testing.assert_array_equal(fit["identity"], actor["identity"])
    np.testing.assert_allclose(fit["v"] - fit["residual"], frame.points(verts - actor["residual"]))
    np.testing.assert_allclose(verts @ fit["R"] + fit["t"], frame.points(verts @ actor["R"] + actor["t"]))
    W = np.tile(np.eye(4), (11, 1, 1))
    W[:, :3, :3] = np.linalg.qr(rng.normal(size=(11, 3, 3)))[0]
    W[:, :3, 3] = rng.normal(size=(11, 3)) * 50 + [0, 0, 1490]
    K = np.array([[3200, 0, 353], [0, 3100, 361], [0, 0, 1]])
    src = dict(W=W, K=K, p=verts, xyz=verts.copy())
    dst = frame.scene(src)
    np.testing.assert_array_equal(dst["p"], dst["xyz"])

    def xy(x, camera):
        v = x @ camera["W"][:, :3, :3].transpose(0, 2, 1) + camera["W"][:, None, :3, 3]
        v = v @ camera["K"].T
        return v[..., :2] / v[..., 2:]

    for weights in (np.zeros(6), rng.normal(size=6)):
        old = actor["v"] + np.einsum("i,ijk->jk", weights, actor["basis"])
        new = fit["v"] + np.einsum("i,ijk->jk", weights, fit["basis"])
        np.testing.assert_allclose(xy(new, dst), xy(old, src), atol=1e-10)
    for bad in (joints[:3], np.zeros_like(joints), np.full_like(joints, np.nan)):
        with pytest.raises(ValueError):
            HeadFrame.fitted(bad)


def test_native_sensor_skips_checks_and_lifts_refined_intrinsics(tmp_path):
    path = tmp_path / "portrait.npy"
    data = np.zeros((3, 960, 720, 3), np.uint8)
    # Only physical row 2 is valid. A failed or held row has no plate samples.
    data[2, :, :] = [198, 199, 200]
    data[2, 400, 321] = [59, 46, 31]
    np.save(path, data)
    portraits = load_portraits([None, path], [range(3), range(3)])
    seq = SimpleNamespace(portraits=portraits, row=[0, 1, 2, 0],
                          kind=[0, 1, 2, 2], check=np.array([False, False, False, True]))
    bank = Portraits(seq, "cpu")
    assert list(bank.frames) == [2]
    assert not (3 in bank or 0 in bank or 9 in bank)
    W = torch.eye(4)
    K = torch.tensor([[1780.0, 0, 353.2], [0, 1760, 358.4], [0, 0, 1]])
    bg = torch.tensor([0.15, 0.16, 0.19])
    expected = sensor_intrinsics(K.numpy(), (960, 720))
    rgb = bg.expand(960, 720, 3).clone().requires_grad_()
    alpha = torch.zeros((960, 720, 1), requires_grad=True)

    def raster(field, camera, lifted, size):
        assert field == 82 and camera is W
        assert size == (720, 960)
        np.testing.assert_allclose(lifted.numpy(), expected, atol=6.1e-5)
        return rgb, alpha, None, {}

    model = SimpleNamespace(A=SimpleNamespace(bg=bg), raster=raster)
    pred, target = bank.draw(2, model, 82, W, K)
    torch.testing.assert_close(pred[0, 0], target[0, 0])
    torch.testing.assert_close(target[400, 321], torch.tensor([59., 46., 31.]) / 255)
    (pred[400, 321] - target[400, 321]).square().mean().backward()
    assert torch.all(rgb.grad[400, 321] > 0) and alpha.grad[400, 321] < 0
    with pytest.raises(KeyError):
        bank.draw(3, model, 82, W, K)
    with pytest.raises(ValueError, match="each held proxy"):
        load_portraits([path], [range(2)])
    assert not load_portraits([], [range(2)])
