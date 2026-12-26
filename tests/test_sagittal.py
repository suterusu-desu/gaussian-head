# SPDX-License-Identifier: MIT
"""Synthetic CPU checks of measured and manually authored sagittal motion."""

import itertools
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw import sagittal as capture
from gaussian_head_actor.volumetric.context import AssetContext
from gaussian_head_actor.volumetric.parity import unmasked_band_displacement_audit
from gaussian_head_actor.volumetric.sagittal import CHANNELS, LIMITS, Sagittal
from gaussian_head_actor.volumetric.stage import VolumetricStage


def observations(angle=70., scale=1.):
    n, m = 20, 19
    pose = np.linspace(0., 1., n)
    pose[:5] = 0.
    world = np.zeros((n, m, 3))
    world[:, :, 0] = np.linspace(-17., 21., m)
    world[:, :, 1] = 106. + 12.*pose[:, None]
    world[:, :, 2] = -77. + 8.*pose[:, None]
    w = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    a = np.deg2rad(angle)
    w[:, :3, :3] = [[np.cos(a), 0., np.sin(a)], [0., 1., 0.], [-np.sin(a), 0., np.cos(a)]]
    w[:, :3, 3] = [3., -16., 1500.]
    w[:, 1, 3] += np.sin(6.*pose)*12.
    k = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    k[:, 0, 0] = k[:, 1, 1] = 3100.*scale
    k[:, :2, 2] = 360.*scale
    extra = pose[:, None] * [3., 7.]
    actual = world.copy()
    actual[:, :, 1:] += extra[:, None, :]
    v = actual @ w[:, :3, :3].swapaxes(-2, -1) + w[:, None, :3, 3]
    xy = (3100.*v[:, :, :2]/v[:, :, 2:] + 360. + [2., -1.])*scale - .5
    return [world, xy, np.ones((n, m))*scale, w, k, pose == 0.], extra


@pytest.mark.parametrize("angle", [-70., 29., 70.])
def test_observed_motion_is_camera_and_sensor_independent(angle):
    for scale in (1., 2.):
        data, expected = observations(angle, scale)
        data[1][7:, 0] += 100.*scale
        data[2][7:, 0] = 999.
        measured = capture.chin_drive(*data)
        np.testing.assert_allclose(measured, expected, atol=.18)
        assert np.isfinite(measured).all()
        np.testing.assert_allclose(measured[:5], 0., atol=1.e-6)


def test_unobservable_depth_is_suppressed_but_downward_motion_survives():
    data, expected = observations(0.)
    measured = capture.chin_drive(*data)
    np.testing.assert_array_equal(measured[:, 1], 0.)
    assert 2.3 < measured[-1, 0] < expected[-1, 0]


@pytest.mark.parametrize("bad", ["short", "invalid", "missing", "nonrigid", "reference", "behind"])
def test_inverse_requires_registered_visible_motion(bad):
    args, _ = observations()
    if bad == "short":
        args[0] = args[0][:, :4]
    elif bad == "invalid":
        args[1][2, 1] = np.nan
    elif bad == "missing":
        args[2][5, 5:] = 999.
    elif bad == "nonrigid":
        args[3][1, 0, 0] = 27.
    elif bad == "reference":
        args[5][:] = False
    elif bad == "behind":
        args[3][0, 2, 3] = -500.
    with pytest.raises(ValueError):
        capture.chin_drive(*args)


def test_neck_tracking_is_optional_and_cannot_change_chin_packets():
    chin = np.float32([[0., 0.], [3., 7.], [-12., 18.]])
    base, clipped = capture.prepare(chin)
    np.testing.assert_allclose(base, [[0., 0., 0., 0.], [3., 7., 0., 0.], [-4., 9., 0., 0.]])
    np.testing.assert_array_equal(clipped.sum(0), [1, 1, 0, 0])
    measured, _ = capture.prepare(chin, np.float32([[0., 0.], [1., 10.], [3., -1.]]))
    np.testing.assert_array_equal(base[:, :2], measured[:, :2])
    np.testing.assert_allclose(measured[1, 2:], [4.72, 8.7])
    with pytest.raises(ValueError):
        capture.prepare(chin, np.zeros((2, 2)))
    ramp = np.linspace(-8., 11., 1001)
    sweep, _ = capture.prepare(np.column_stack((ramp, ramp)))
    assert np.diff(sweep, axis=0).min() >= 0.


def test_extraction_accounts_for_existing_mandible_and_uses_no_neck_data(tmp_path, monkeypatch):
    # Nineteen points in the measured chin band and unrelated remote points.
    args, _ = observations()
    world, _, uncertainty, w, k, ref = args
    n, m = world.shape[:2]
    rest = np.zeros((729, 3), "f")
    rest[:m] = world[0]
    model_path = tmp_path / "model.npz"
    np.savez(model_path, vertex_group_names=["skin_exterior"], vertex_groups=np.ones((1, 729)))
    mandible = SimpleNamespace(
        probe=torch.tensor([0]),
        anchors=torch.as_tensor(rest[None, :1]),
        estimate=lambda v: torch.tensor([(v[0, 1]-106.)/6., 0., 0., 0., 0.]),
        confidence=lambda v: .75,
    )
    stage = SimpleNamespace(
        A=SimpleNamespace(r=SimpleNamespace(V_rest=rest)),
        net=SimpleNamespace(sagittal=True, mandible=mandible),
        ctx=SimpleNamespace(resolve_gnm_model=lambda: model_path),
    )
    monkeypatch.setattr(capture, "VolumetricStage", lambda *a, **k: stage)
    monkeypatch.setattr(capture, "body", lambda net, e: torch.tensor(rest) + e[:, None, :3])
    e = np.zeros((n, 383), "f")
    e[:, :3] = world[:, 0] - world[0, 0]
    measured = world.copy()
    measured[:, :, 1] += (e[:, 1:2]/6.) * .75 * capture.basis(rest[:m])[:, 0]
    v = measured @ w[:, :3, :3].swapaxes(-2, -1) + w[:, None, :3, 3]
    xy = np.zeros((n, 729, 2), "f")
    xy[:, :m] = 3100.*v[:, :, :2]/v[:, :, 2:] + 359.5
    glr, poses = tmp_path / "glr.npz", tmp_path / "poses.npz"
    np.savez(glr, lm=np.arange(729), xy=xy, sigma=np.ones((n, 729))*uncertainty[:, :1],
             preset="vit_large", refinement_steps=1)
    np.savez(poses, W=w, K=k, e=e, neutral=ref)
    actor = tmp_path / "actor.json"
    actor.write_text("{}")
    result = capture.extract(actor, glr, poses, tmp_path / "drive.npz")
    with np.load(result) as trace:
        assert trace["surface"][-1].mean() > 1.
        assert not trace["tracked_neck"].item()
        np.testing.assert_allclose(trace["sagittal"], 0., atol=1.e-5)
        assert not trace["clipped"].any()
    with pytest.raises(FileExistsError):
        capture.extract(actor, glr, poses, result)


def test_legacy_stage_rejects_unbound_sagittal_commands():
    storage = np.zeros(4, np.float32)
    stage = SimpleNamespace(sagittal_slot=None)
    with pytest.raises(ValueError, match="no sagittal"):
        VolumetricStage.load(stage, None, None, None, sagittal=storage)


def surface():
    points = torch.tensor([[4., 89., -76.], [4., 110., -81.], [4., 138., -36.], [4., 138., -36.],
                           [4., 138., -36.], [68., 107., -70.], [4., 186., -40.], [3., 110., -62.],
                           [4., 108., -48.], [4., 103., -37.], [4., 113., -52.]])
    mandible = SimpleNamespace(probe=torch.tensor([0]), anchors=torch.zeros((4, 1, 3)))
    assets = SimpleNamespace(x=points, part=torch.tensor([0, 0, 0, 1, 2, 0, 1, 0, 1, 1, 1]))
    return SimpleNamespace(A=assets, net=SimpleNamespace(mandible=mandible))


def test_signed_controls_bounds_clear_and_stage_dispatch():
    q = {"chin_back_mm": -4., "neck_down_mm": .75, "jaw": 1.}
    storage = np.zeros(4, "f")
    Sagittal.write(storage, Sagittal.controls(q))
    np.testing.assert_array_equal(storage, [0., -4., .75, 0.])
    Sagittal.write(storage, Sagittal.controls({"jaw": .1}))
    np.testing.assert_array_equal(storage, 0.)
    for key, (low, high) in zip(CHANNELS, LIMITS):
        for bad in (low-.01, high+.01, np.nan, np.inf, "2"):
            with pytest.raises(ValueError):
                Sagittal.controls({key: bad})
    for bad in (np.zeros((4, 1)), [0., 0., np.inf, 0.], [0., -6.1, 0., 0.]):
        with pytest.raises(ValueError):
            Sagittal.write(storage, bad)
    stage = SimpleNamespace(sagittal_slot=slice(401, 405), control=lambda p: (p, np.zeros(2)),
                            net=SimpleNamespace(sagittal=Sagittal))
    stage.prepare = lambda *a: VolumetricStage.prepare(stage, *a)
    stage.render = lambda e, *args, sagittal=None: (e, sagittal)
    e, command = VolumetricStage.draw(stage, q)
    assert e == {"jaw": 1.}
    np.testing.assert_array_equal(command, [0., -4., .75, 0.])


def test_contact_covariance_mask_and_zero_legacy_motion():
    stage = surface()
    packet = torch.zeros(4)
    op = Sagittal(stage, packet)
    p = stage.A.x
    c = torch.eye(3).repeat(len(p), 1, 1)
    field = (p, c, torch.ones(len(p)), torch.ones(len(p), 3))
    v = torch.tensor([[0., 18., 16.]])
    assert all(torch.equal(x, y) for x, y in zip(op.apply(field, v), field))
    packet[1] = -4.
    moved, _, _, _ = op.apply(field, v)
    assert moved[1, 2] == p[1, 2]-4.
    assert torch.equal(moved[2], p[2])
    packet[1] = 4.
    moved, _, _, _ = op.apply(field, v)
    assert moved[2, 2] == p[2, 2]+3.
    assert torch.equal(moved[2], moved[3])
    packet[:] = torch.tensor([0., 0., -2., -3.])
    moved, _, _, _ = op.apply(field, v)
    assert torch.equal(moved[2]-p[2], torch.tensor([0., -2., -3.]))
    assert torch.equal(moved[1], p[1])
    for case in itertools.product(*LIMITS):
        packet[:] = torch.tensor(case)
        x, cov, opacity, color = op.apply(field, v)
        assert opacity is field[2] and color is field[3]
        assert torch.equal(x[[0, 4, 5, 6]], p[[0, 4, 5, 6]])
        assert torch.equal(x[:, 0], p[:, 0])
        assert torch.linalg.eigvalsh(cov).min() > 0.
        assert torch.linalg.det(cov).min() > .25**2
        assert torch.linalg.det(op.apply(field, v*0.)[1]).min() > .25**2
        assert not torch.equal(cov[7], c[7])


def test_fixed_camera_audit_forwards_explicit_millimetres():
    stage = surface()
    stage.sagittal_slot = slice(401, 405)
    stage.net.sagittal = Sagittal(stage, torch.zeros(4))
    stage.W = torch.eye(4)
    stage.W[2, 3] = 1000.
    stage.prepare = lambda q, n: (None, None, stage.W, np.diag([n, n, 1.]).astype("f"))
    p = stage.A.x
    base = (p, torch.eye(3).repeat(len(p), 1, 1), torch.ones(len(p)), torch.ones_like(p))

    def field(e, g, w, *, sagittal=None):
        op = stage.net.sagittal
        op.write(op.signal.numpy(), sagittal)
        return op.apply(base, torch.zeros((1, 3)))

    stage.field = field
    stage.raster = lambda f, w, k, n: (f[-1].mean(0).expand(n, n, 3), torch.zeros(n, n))
    result = unmasked_band_displacement_audit(
        stage, {}, "chin_down_mm", np.array([0., 1., 3.]), y_min=89., y_max=121., yaws=(0.,), res=64,
    )
    assert result["max_mm"] == pytest.approx(3.)
    assert result["max_px"] > .19
    assert result["per_yaw"]["+0"]["levels"][-1]["bands"]["jaw"]["max_mm"] == pytest.approx(3.)


def test_optional_actor_binding_and_wrong_surface(tmp_path):
    for key in ("field", "rest", "chin"):
        (tmp_path/key).write_bytes(key.encode())
    actor = tmp_path/"actor.json"
    actor.write_text(json.dumps({"checkpoint": "field", "rest_field": "rest", "calibration": {"mandible": "chin"}}))
    path = capture.install(actor, tmp_path/"out")
    assert "sagittal" not in AssetContext.from_json(actor).calibration
    stage = surface()
    stage.ctx = AssetContext.from_json(path)
    Sagittal.load(stage, torch.zeros(4), stage.ctx.checkpoint)
    with pytest.raises(FileExistsError):
        capture.install(actor, path.parent)
    (tmp_path/"chin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Mismatched"):
        Sagittal.load(stage, torch.zeros(4), stage.ctx.checkpoint)
