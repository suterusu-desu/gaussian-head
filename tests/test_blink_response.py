# SPDX-License-Identifier: MIT
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.volumetric.blink_response import (
    BlinkResponse,
    bind_blink_response,
    stroke,
)
from gaussian_head_actor.volumetric.controls import _blink_follow_combine, curve
from gaussian_head_actor.volumetric.eyelids import Flow, LidField


def actions():
    return {
        "blink_axis": np.array([0.0, 0.32, 0.76, 1.0], dtype="f"),
        "blink_follow": np.zeros(200, "f"),
        "lash_finish": np.float32(0.66),
        "blink": np.ones(200, "f"),
        "squeeze": np.ones(200, "f"),
    }


def test_stroke_follows_deployed_controller():
    d = actions()
    values = stroke(d)
    for i, b in enumerate(np.linspace(0.0, 1.0, len(values))):
        q = curve(b, (0.0, 0.5, 0.78, 1.0), d["blink_axis"])
        direct = _blink_follow_combine(d, slice(0, 200), q * d["blink"], 0., 0., b, 0., 0.)
        assert np.allclose(direct, values[i], atol=2e-7)
    for axis in ([0, .8, .7, 1], [0, .1, 1], [0., np.nan, .8, 1.], [0., .4, .5, .9]):
        with pytest.raises(ValueError):
            stroke(dict(d, blink_axis=axis))
    with pytest.raises(ValueError):
        stroke(dict(d, lash_finish=float("inf")))


def test_independent_blink_only_changes_midstroke_with_current_globe():
    cmd = torch.zeros(2)
    seal = torch.ones(2, 18, 3)
    pose = torch.zeros(2, 21, 3)
    pose[:, 18:] = torch.arange(18).reshape(2, 3, 3)
    response = BlinkResponse(cmd, seal, actions())
    probes = []

    def encode(p):
        probes.append(p)
        return p.flatten(1).square()

    raw = encode(pose)
    for stop in (0.0, 0.75, 1.0):
        cmd.fill_(stop)
        assert torch.equal(raw, response(encode, pose))
    for i in (0, 1):
        cmd.zero_()
        cmd[i] = .25
        changed = response(encode, pose)
        # A semantic left blink drives the second eye in GNM.
        assert torch.equal(changed[i], raw[i])
        assert not torch.equal(changed[1 - i], raw[1 - i])
        for p in probes:
            assert torch.equal(p[:, 18:], pose[:, 18:])
    # Changing the command through the same storage must clear the effect.
    cmd.zero_()
    assert torch.equal(raw, response(encode, pose))


def test_chord_preserves_affine_transport_and_cancels_local_reversal():
    command = torch.zeros(2)
    seal = torch.ones(2, 18, 3)
    response = BlinkResponse(command, seal, actions())
    values = stroke(actions())
    slopes = torch.linspace(-1.0, 1.0, 63)

    def affine(p):
        return 2.3 + p.flatten(1) * slopes

    # This synthetic nonlinear residual initially uncovers an aperture.
    def curved(p):
        x = p[:, 0, 0:1]
        return x * (2.0 - 2.2 * x)

    native, corrected = [], []
    for j in range(65):
        command.fill_(j / 128)
        pose = torch.full((2, 21, 3), float(values[j]))
        assert torch.allclose(response(affine, pose), affine(pose), atol=5e-7)
        gap = 1.0 - float(values[j])
        native.append(gap + curved(pose)[0, 0].item())
        corrected.append(gap + response(curved, pose)[0, 0].item())
    assert max(native) > 1.1
    assert np.all(np.diff(corrected) < 0)


def test_blink_response_rejects_invalid_endpoint():
    with pytest.raises(ValueError):
        BlinkResponse(torch.zeros(2), torch.zeros(2, 17, 3), actions())
    with pytest.raises(ValueError):
        BlinkResponse(torch.zeros(2), torch.full((2, 18, 3), float("nan")), actions())


def test_bind_on_calibrated_stage_uses_live_blink_signal_and_restores_neutral():
    class Control:
        def __init__(self):
            self.d = dict(actions(), blink_response=True)

        def __call__(self, blink=0.0):
            return blink, 0.0

    calls = []
    signal = torch.zeros(4)
    lid = SimpleNamespace(vertices=torch.arange(42).view(2, 21), _encode=lambda p: p.flatten(1).square())

    def load(e, g, W):
        calls.append(e)
        signal[:2].fill_(e)

    contact = torch.ones(42, 3)
    net = SimpleNamespace(
        lid_field=lid, quiet_brow=SimpleNamespace(values=signal),
        planes=Flow.__new__(Flow),
        field=lambda *args, **kwargs: (None, None, None, contact),
    )
    stage = SimpleNamespace(
        control=Control(), quiet=True, net=net, graph=None, load=load, e=None, g=None, W=None, fade=False,
    )
    current = torch.zeros_like(contact)
    original = LidField.code(lid, current)
    bind_blink_response(stage)
    assert calls == [1.0, 0.0]
    assert net.planes.blink_response is lid.blink_response
    assert torch.equal(original, LidField.code(lid, current))
    contact.zero_()  # The model can reuse its output storage.
    signal[0] = 0.25
    changed = LidField.code(lid, current)
    assert torch.equal(changed[0], original[0])
    assert not torch.equal(changed[1], original[1])
    with pytest.raises(ValueError, match="already bound"):
        bind_blink_response(stage)


def test_binding_requires_explicit_valid_setting_and_blink_inputs():
    stage = SimpleNamespace(control=SimpleNamespace(d={}), quiet=False)
    stage.control.d["blink_response"] = np.bool_(False)
    bind_blink_response(stage)
    for invalid in (1, 0.0, "true", np.array([True])):
        stage.control.d["blink_response"] = invalid
        with pytest.raises(ValueError, match="boolean"):
            bind_blink_response(stage)
    stage.control.d["blink_response"] = np.bool_(True)
    with pytest.raises(ValueError, match="independent blink"):
        bind_blink_response(stage)


def test_pitch_transfer_withdraws_on_upward_blink_without_stopping_tissue():
    class Sheets(Flow):
        def __init__(self):
            self.vtx = torch.arange(42).reshape(2, 21)
            self.side = torch.tensor([0, 1])
            self.axis = torch.zeros(2, 3)
            self.aperture = torch.zeros(1, 2, 21, 3)
            self.aperture[:, :, 9:18, 1] = 9.0
            self.direction = torch.full((1, 2), -0.48)
            self.sheet_weight = torch.full((2, 18), 1.0 / 18)
            self.vertical = (torch.ones(1, 16), 2.0 * torch.ones(1, 16))

        def assess(self, pose):
            # Closing passes near a sample in the pitch bank, then leaves it.
            d = (pose[:, 0, 1] - 0.52) / 0.14
            return 1.0 - (-0.5 * d.square()).exp(), None

        def plan(self, f, V):
            return None, None, None, None, self.assess(V[self.vtx])[0]

    original = Sheets()
    corrected = Sheets()
    cmd = torch.zeros(2)
    closed = original.aperture[0, :, :18].clone()
    closed[:, :9, 1] = 9.0
    response = BlinkResponse(cmd, closed, actions())
    corrected.blink_response = response
    before, after = [], []
    for j in range(129):
        cmd[0] = j / 128
        pose = original.aperture[0].clone()
        pose[1, :9, 1] = 9.0 * response.values[j]
        for elevation in (-0.48, 0.0, 0.48):
            pose[:, 20, 1:] = torch.tensor([elevation, -0.88])
            V = pose.flatten(0, 1)
            _, source, shift, live = original.forecast(None, V)
            _, material, moving, support = corrected.forecast(None, V)
            assert torch.equal(source, material)
            assert torch.equal(shift, moving)
            assert torch.equal(live[0], support[0])
            if elevation >= 0.0 or j == 0 or j / 128 >= 0.67:
                assert torch.equal(live, support)
            if elevation < 0.0:
                before.append(live[1].item())
                after.append(support[1].item())
    assert np.diff(before).max() > 0.10
    assert np.diff(after).max() <= 1.e-6
    assert after[0] > 0.99 and after[-1] == 0.0
