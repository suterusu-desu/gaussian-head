"""Synthetic signed pressure calibration against a photographed dark line."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.pressure import _COMMANDS, _LIFT, _interval, pressure_controls
from gaussian_head_actor.volumetric.hooks import bind_pressure, part_fingerprint
from gaussian_head_actor.volumetric.train.data import SplitSpec


class _Mapper(torch.nn.Module):
    k = 18

    def forward(self, x):
        return x[: self.k], x.new_zeros(())


class _Part(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mapper = _Mapper()
        self.index = self.vertices = torch.arange(6)
        self.w = self.wv = torch.ones(6, 1)
        self.offset = torch.nn.Parameter(torch.full((18, 18), 0.03))
        self.detail = torch.nn.Parameter(torch.full((18, 66), 0.01))

    def forward(self, e):
        z, pen = self.mapper(e)
        return (z @ self.offset).view(-1, 3), (z @ self.detail).view(-1, 11), pen, z


class _Net:
    def __init__(self):
        v = torch.tensor(
            [
                [-30.0, -40.0, -80.0],
                [34.0, -40.0, -80.0],
                [-30.0, 4.0, -80.0],
                [34.0, 4.0, -80.0],
                [4.0, -10.0, -80.0],
                [5.0, -9.0, -80.0],
            ]
        )
        rig = SimpleNamespace(
            V_rest=v,
            V_rest_np=v.numpy(),
            G={"skin_exterior": np.ones(6, bool)},
            eye_rim_tensors=[(torch.tensor([5]), torch.tensor([5]))],
        )
        self.A = SimpleNamespace(x=v, cf=v, r=rig, geometry=lambda e, g: v + e[0])
        self.parts = [None, None, _Part()]
        self.tissue = SimpleNamespace(effort=torch.full((200,), -1.0))

    def codes(self, v, e):
        return None, None, e

    def correct(self, v, e):
        return (v + self.parts[2](e)[0],)


def _capture():
    spec = SplitSpec()
    check = spec.dyn_check()
    n = len(check)
    im = np.full((720, 720, 3), 168, np.uint8)
    im[:, 366:370] = 20
    flat = np.full_like(im, 168)

    def image(i):
        assert not check[i]
        return flat if i == 331 else im

    def training(take):
        a, b = spec.segments[take - 1]
        return np.arange(a, b)[~check[a:b]]

    seq = SimpleNamespace(split=spec, check=check, image=image, training=training)
    e = np.zeros((n, 383), "f")
    for t, interval in enumerate(_COMMANDS):
        e[_interval(seq, *interval), :18] = 0.25 * (t + 1)
    e[_interval(seq, *_LIFT), :200] = 5.0
    e[331] = 2.5
    w = np.eye(4, dtype="f")
    w[2, 3] = 1080.0
    k = np.array([[2000.0, 0, 360.0], [0, 2000.0, 360.0], [0, 0, 1.0]], "f")
    return SimpleNamespace(
        sequence=seq,
        e=e,
        g=np.zeros((n, 2), "f"),
        W=np.tile(w, (n, 1, 1)),
        K=np.tile(k, (n, 1, 1)),
    )


def _actions():
    table = {
        name: np.zeros(383, "f")
        for name in (
            "jaw_mid",
            "jaw_full",
            "closed",
            "teeth",
            "grin",
            "laugh",
            "kiss",
            "oh",
            "clench",
            "curl",
            "right",
            "left",
            "low",
            "high",
            "smile_eye",
            "wrath",
            "squint",
            "wide",
            "blink",
            "squeeze",
            "up",
            "down",
        )
    }
    return {
        **table,
        "names": np.asarray([str(i) for i in range(68)]),
        "xr": np.zeros((68, 383), "f"),
    }


def test_pressures_match_training_code_and_exclude_unmeasured_fold():
    net = _Net()
    prev = net.tissue.effort
    cap = _capture()
    data = pressure_controls(SimpleNamespace(rest_mesh=None), cap, _actions(), net)
    np.testing.assert_allclose(
        data["pressure_codes"], np.repeat(np.arange(1, 5)[:, None] * 0.25, 18, axis=1)
    )
    np.testing.assert_array_equal(data["pressure_vertices"], [4])
    np.testing.assert_array_equal(data["lift_peak"], np.full(200, 3.5))
    assert data["pressure_step"].shape == (5, 1, 3)
    assert np.linalg.norm(data["pressure_step"], axis=2).max() <= 2.25
    assert data["pressure_hash"] == part_fingerprint(net.parts[2])
    assert not net.parts[2]._forward_hooks and net.tissue.effort is prev
    brow = torch.tensor([-1.0, 0.0])
    handle = bind_pressure(net, data, brow)
    try:
        np.testing.assert_array_equal(
            net.brow_transport.offset().numpy(), data["pressure_step"][1]
        )
    finally:
        handle.remove()


def test_pressure_refuses_holdout_and_zero_contrast():
    cap = _capture()
    net = _Net()
    cap.sequence.check[333] = True
    with pytest.raises(ValueError, match="training split"):
        pressure_controls(SimpleNamespace(rest_mesh=None), cap, _actions(), net)
    cap.sequence.check[333] = False
    cap.sequence.image = lambda i: np.zeros((720, 720, 3), np.uint8)
    with pytest.raises(ValueError, match="contrast"):
        pressure_controls(SimpleNamespace(rest_mesh=None), cap, _actions(), net)


def test_failed_geometry_solve_restores_frozen_model():
    net = _Net()
    prev = net.tissue.effort

    def fail(v, e):
        raise RuntimeError("invalid geometry")

    net.correct = fail
    with pytest.raises(RuntimeError, match="invalid geometry"):
        pressure_controls(SimpleNamespace(rest_mesh=None), _capture(), _actions(), net)
    assert not net.parts[2]._forward_hooks and net.tissue.effort is prev
