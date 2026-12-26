# SPDX-License-Identifier: MIT
"""Synthetic CPU checks for the optional performance-space chin correction."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.mandible import strain
from gaussian_head_actor.raw.mandible.surface import fit_motion
from gaussian_head_actor.volumetric.context import AssetContext
from gaussian_head_actor.volumetric.mandible import Mandible


def fixture():
    neutral = np.float32([[-7., 102., -70.], [0., 106., -75.], [8., 111., -66.]])
    shifts = np.float32([[0, 0, 0], [0, -2, 2], [1, -1, 3], [0, 20, 12]])
    anchors = neutral + shifts[:, None]
    goals = np.zeros((4, 5), np.float32)
    goals[:, 0] = [-3., 0., -1., -.5]
    coef = np.zeros((3, 13, 3), np.float32)
    coef[:, 0, 0], coef[:, 7, 0] = .15, .25
    bundle = dict(ids=np.arange(3), probe=np.arange(3), neutral=neutral, coef=coef,
                  **fit_motion(anchors, goals))
    lift = np.zeros_like(neutral)
    lift[:, 1] = [-1, 2, -1]
    return bundle, lift


def test_strain_is_orthogonal_and_derivatives_stop_at_missing_exposures():
    data, lift = fixture()
    a = data["anchors"]
    path = a[0] + np.linspace(0., 1., 41)[:, None, None] * (a[3] - a[0])
    first, second = path[:20]+lift, path[20:]+lift*1.4
    joined = np.concatenate([first, second])
    times = np.r_[np.arange(20), 21+np.arange(21)]
    normal = strain.fit_strain(a, [(times, joined)], [path])
    exact = strain.fit_strain(a, [(times[:20], first), (times[20:], second)], [path])
    np.testing.assert_array_equal(normal, exact)
    assert normal.dtype == np.float32
    np.testing.assert_allclose(((a-a[0])*normal).sum((1, 2)), 0., atol=1.e-5)
    assert .65 < (lift*normal).sum() < 1.
    continuous = strain.fit_strain(a, [(np.arange(41), joined)], [path])
    assert (lift*continuous).sum() < (lift*normal).sum()-.1
    # No deformation outside the measured span means no support for a guard.
    with pytest.raises(ValueError, match="Insufficient"):
        strain.fit_strain(a, [(times, path)], [path])


def test_invalid_motion_fails_closed():
    data, lift = fixture()
    a = data["anchors"]
    bad = a.copy()
    bad[0, 0, 0] = np.nan
    for anchors in (a[:3], a*0, bad):
        with pytest.raises(ValueError):
            strain.fit_strain(anchors, [(np.arange(4), a+lift)], [a])
    for path in ([], [(np.arange(3), a)], [([1, 3, 2, 4], a)], [([-1, 0, 1, 2], a)],
                 [([0, 1, 1, 3], a)], [(np.arange(4), bad)], [(np.arange(4), a[:, :2])]):
        with pytest.raises(ValueError):
            strain.fit_strain(a, path, [a])
    for normal in (np.ones_like(lift), lift[:2], lift.astype(float), bad[0]):
        with pytest.raises(ValueError):
            Mandible(dict(data, strain=normal), "cpu")


def test_guard_keeps_anchors_and_couples_displacement_covariance_and_light():
    data, lift = fixture()
    old = Mandible(data, "cpu")
    m = Mandible(dict(data, strain=lift/(lift*lift).sum()), "cpu")
    field = (m.neutral, torch.eye(3).repeat(3, 1, 1), torch.ones(3),
             torch.full_like(m.neutral, .4))
    W = torch.eye(4)
    for v in m.anchors:
        assert old.confidence(v) == 1. and m.confidence(v) == 1.
        for new, base in zip(m.apply(field, v, W), old.apply(field, v, W)):
            assert torch.equal(new, base)
    v = m.anchors[0] + 1.2*torch.from_numpy(lift)
    assert m.confidence(v) == 0.
    for new, base in zip(m.apply(field, v, W), field):
        assert torch.equal(new, base)
    v = m.anchors[0] + .65*torch.from_numpy(lift)
    w = m.confidence(v)
    assert abs(float(w)-.5) < 1.e-5
    x, cov, o, rgb = m.apply(field, v, W)
    motion = m.transport(field, w*m.estimate(v))
    assert torch.equal(x, motion[0]) and torch.equal(cov, motion[1]) and o is field[2]
    # Light uses the original displacement coordinate before fading the result.
    torch.testing.assert_close(rgb, torch.lerp(field[-1], old.apply(field, v, W)[-1], w))
    weights = torch.stack([m.confidence(m.anchors[0] + t*torch.from_numpy(lift))
                           for t in torch.linspace(0., 1.3, 131)])
    assert (torch.diff(weights) <= 0).all() and torch.diff(weights).abs().max() < .018


def test_raw_postpass_excludes_reserves_and_preserves_other_assets(tmp_path, monkeypatch):
    data, lift = fixture()
    a = data["anchors"]
    path = tmp_path / "actor.json"
    manifest = {"asset_root": ".", "actions": "actions.npz",
                    "calibration": {"mandible": "base.npz", "other": "other.npz"}}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    source = tmp_path / "base.npz"
    np.savez(source, **data, future_option=np.array([412], np.int32))
    capture = tmp_path / "capture.json"
    capture.write_text("{}", encoding="utf-8")
    (tmp_path / "actions.npz").write_bytes(b"synthetic")
    paths = SimpleNamespace(scene_npz=tmp_path / "capture/scene.npz")
    cap = SimpleNamespace(driver=capture, sequence=SimpleNamespace(paths=paths))
    monkeypatch.setattr(strain.RegisteredCapture, "from_json", lambda _: cap)
    model = Mandible(data, "cpu")

    def expr(points):
        return np.r_[points.ravel(), np.zeros(383-points.size)]

    def cpu_stage(ctx, **kwargs):
        assert kwargs["device"] == "cpu" and not kwargs["accelerate"]
        return SimpleNamespace(net=SimpleNamespace(mandible=model),
                               control=lambda q: (expr(a[0]), None))

    def body(net, e):
        assert torch.isfinite(e).all()
        return e[:, :9].reshape(-1, 3, 3)

    def packet(name, points):
        e = np.repeat(expr(points)[None], 12, axis=0)
        e[[0, 5]] = np.nan
        return SimpleNamespace(name=name, e=e, row=np.arange(12)-1, check=np.arange(12)==5)

    shots = [packet(name, points) for name, points in zip(strain.SCANS, a)]
    shots.extend([packet("vertical", a[0]), packet("take-1", a[0]+lift)])
    monkeypatch.setattr(strain, "clock", lambda _: shots)
    monkeypatch.setattr(strain, "VolumetricStage", cpu_stage)
    monkeypatch.setattr(strain, "body", body)
    out = tmp_path / "post"
    actor = strain.run(path, capture, out)
    result = AssetContext.from_json(actor)
    receipt = json.loads((out / "fit.json").read_text(encoding="utf-8"))
    assert receipt["training_rows"] == {"take-1": 10} and receipt["authored_rows"] == 328
    assert result.calibration["other"] == tmp_path / "other.npz"
    assert result.actions == tmp_path / "actions.npz"
    with np.load(result.calibration["mandible"]) as archive, np.load(source) as original:
        assert set(archive.files) == set(original.files) | {"strain"}
        for name in original:
            np.testing.assert_array_equal(original[name], archive[name])
        fit = Mandible(archive, "cpu")
        # Ten repeated training rows of squared RMS lift 2, with unit ridge.
        # Their projected effort is 20/21 and lies on the upper quadratic shoulder.
        t = (20./21. - .3) / .7
        weight = float(fit.confidence(torch.from_numpy(a[0]+lift)))
        assert weight == pytest.approx((1.-t)**2 / (2*.16*.84), abs=1.e-6)
    with pytest.raises(FileExistsError):
        strain.run(path, capture, out)
    with pytest.raises(ValueError, match="already installed"):
        strain.run(actor, capture, tmp_path / "twice")
    shots[0].e[1, 0] += 3.
    with pytest.raises(ValueError, match="scans"):
        strain.run(path, capture, tmp_path / "wrong-anchors")
    paths.scene_npz = tmp_path / "wrong-capture"
    with pytest.raises(ValueError, match="different runs"):
        strain.run(path, capture, tmp_path / "wrong")
