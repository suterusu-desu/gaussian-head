"""CPU-only synthetic checks for independent expression and cranial transport."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw import eyelids
from gaussian_head_actor.volumetric.controls import VolumetricController
from gaussian_head_actor.volumetric.hooks import Canthus, protect_transport
from gaussian_head_actor.volumetric.oral_probes import OralProbes


def _controls(path, **extra):
    keys = (
        "jaw_mid jaw_full closed teeth grin laugh kiss oh clench curl right left low high "
        "smile_eye wrath squint wide squeeze blink up down"
    )
    bank = {key: np.zeros(383, "f") for key in keys.split()}
    bank["smile_eye"][:200] = 0.25
    bank["laugh"][225] = 0.6
    bank["blink"][:200] = 1.5
    bank["squint_partial"] = np.full(200, -0.6, "f")
    bank["squint_contact"] = np.full(200, 0.9, "f")
    np.savez(path, **bank, **extra, xr=np.zeros((68, 383), "f"), names=np.arange(68).astype(str))
    return VolumetricController(path)


def test_open_lid_witness_keeps_mixed_semantic_and_stereo_controls(tmp_path):
    controller = _controls(tmp_path / "actor.npz")
    controller.d["right"][100:200] = 0.4
    controller.d["low"][:100] = -0.6
    controller.xr[63, :200] = 0.45
    controller.xr[64, :200] = 0.13
    q = dict(blink_l=0.73, squint=0.51, smile=0.93, tongue=0.84, brow=0.23, gaze_y=12)
    pose, _, upper = controller._solve(q, {}, isolate=True)
    assert not np.array_equal(pose[:200], upper)
    np.testing.assert_array_equal(upper, controller(q, blink_l=0.0)[0][:200])
    np.testing.assert_array_equal(pose, controller(q)[0])
    w = np.zeros(68, dtype="f")
    w[[12, 13, 14, 17, 24, 32, 33, 63, 64]] = [.9, .24, .51, .37, .4, .66, .8, .93, .53]
    actual, gaze, probe = controller._openxr(w, isolate=True)
    expected_gaze = np.float32([[0, 25 * float(w[14])], [37 * float(w[17]), 0]])
    np.testing.assert_array_equal(gaze, expected_gaze)
    for i, side in enumerate(gaze):
        single = w.copy()
        if i:
            single[63] = 0
        expected = controller.openxr(single, side)[0]
        sl = slice(100 * i, 100 * i + 100)
        np.testing.assert_allclose(actual[sl], expected[sl], atol=2e-7)
    w[12:14] = 0.0
    np.testing.assert_array_equal(probe, controller.openxr(w)[0][:200])
    assert controller._openxr(w, isolate=True)[2] is None


def test_sparse_oral_features_keep_physical_cheek_and_clear_legacy_inputs():
    basis = np.zeros((383, 4, 3), dtype="f")
    basis[4, 2, 0] = 0.7
    basis[243, 2, 2] = 1.2
    rig = SimpleNamespace(B_exp_np=basis, V_rest_np=np.zeros((4, 3), "f"),
                          W_lbs_np=np.ones((2, 4), "f") / 2, eyelid_keepabove={})
    net = SimpleNamespace(A=SimpleNamespace(r=rig), control_pts=[None] * 3 + [torch.tensor([3, 2, 1])])
    probes = OralProbes(net, 596)
    assert probes.size == 4
    packet = torch.zeros(probes.size)
    probes.signal = packet
    pose = np.zeros(596, "f")
    pose[[4, 243]] = 1.0
    extra = np.zeros(200, "f")
    extra[4] = 0.2
    out = probes.encode(pose, extra)
    physical = torch.tensor([0., 1., 2., 0.7, 0., 1.2, 6., 7., 8.])
    np.testing.assert_array_equal(probes.load(out, packet.numpy()), pose)
    torch.testing.assert_close(probes.apply(physical), torch.tensor([0., 1., 2., 0.14, 0., 1.2, 6., 7., 8.]))
    assert physical[3].item() == pytest.approx(0.7)
    probes.load(pose, packet.numpy())
    assert not packet.any()
    assert torch.equal(probes.apply(physical), physical)
    out[-1] = 0.5
    with pytest.raises(ValueError, match="probe signal"):
        probes.load(out, packet.numpy())
    rig.eyelid_keepabove = {0: torch.tensor([2])}
    with pytest.raises(ValueError, match="sliding"):
        OralProbes(net, 596)


def test_squeeze_is_sided_and_contact_remains_explicit(tmp_path):
    path = tmp_path / "actions.npz"
    old = _controls(path)
    new = _controls(path, squint_open=np.full(200, -0.3, "f"))
    np.testing.assert_allclose(old(squint=1)[0][:200], 0.9)
    np.testing.assert_allclose(new(squint=1)[0][:200], -0.3)
    for sq in np.linspace(0.0, 1.0, 21):
        e = new(squint_l=sq)[0]
        np.testing.assert_allclose(e[:100], sq * (-0.6 + 0.3 * sq), atol=1e-6)
        assert not e[100:].any()
        np.testing.assert_allclose(new(squint=sq, blink=1)[0], old(squint=sq, blink=1)[0], atol=1e-6)
    assert not new()[0].any()


def test_smile_pressure_keeps_jaw_gaze_and_contact(tmp_path):
    path = tmp_path / "actions.npz"
    old = _controls(path)
    new = _controls(path, smile_pressure=np.full(200, -0.75, "f"))
    np.testing.assert_allclose(new(smile=1)[0][:200], -0.39)
    e, g = new(smile=1, jaw=1, gaze_x=13)
    np.testing.assert_allclose(e[:200], -0.75)
    np.testing.assert_array_equal(e[200:], old(smile=1, jaw=1)[0][200:])
    assert e[225] > 0 and g[0] == 13
    for q in (dict(smile=-1), dict(smile=1, pucker=1), dict(smile=1, blink=1)):
        np.testing.assert_allclose(new(q)[0], old(q)[0], atol=1e-6)


@pytest.mark.parametrize("bad", [np.zeros(199, "f"), np.full(200, np.nan)])
def test_reject_invalid_actuator(tmp_path, bad):
    with pytest.raises(ValueError, match="squint_open"):
        _controls(tmp_path / "bad.npz", squint_open=bad)


@pytest.mark.parametrize("prior", [False, True])
def test_guard_includes_entering_children_and_shared_parents(prior):
    rest = torch.zeros(6, 3)
    rest[:, 1] = torch.tensor([-40, -35, -34, -31.5, -20, -17])
    a = SimpleNamespace(cf=rest, foot=torch.ones(6, 1), prior_delta=prior)
    if prior:
        a.rid = torch.tensor([1, 0, 2, 3, 0, 4])
        a.D = SimpleNamespace(w=torch.full((6, 1), 0.8))
    net = SimpleNamespace(A=a, gain=torch.full((6, 1), 0.6))
    protect_transport(net)
    torch.testing.assert_close(a.foot[:, 0], torch.tensor([0, 0, 0, 0.5, 1, 1]))
    torch.testing.assert_close(net.gain, 0.6 * a.foot)
    if prior:
        torch.testing.assert_close(a.D.w[:, 0], torch.tensor([0, 0, 0, 0.4, 0.8, 0.8]))
    with pytest.raises(ValueError, match="already installed"):
        protect_transport(net)


def test_calibration_separates_lid_and_cheek_on_synthetic_geometry(monkeypatch):
    # Vertical modes for upper lid, lower lid, cheek, brow, nose bridge and chin.
    region = torch.arange(6).repeat_interleave(40)
    v = torch.zeros(len(region), 3)
    v[:, 0] = 30
    v[:, 1] = torch.tensor([0, 12, 20, -10, -8, 60], dtype=torch.float32)[region]
    v[:, 2] = -80

    def geometry(e):
        displacement = e[region, None] * torch.tensor([0.0, 1.0, 0.0])
        return displacement, e[:3] * 0.01, e[3:6] * 0.01

    shape = SimpleNamespace(
        V=v, r=SimpleNamespace(G={"skin_exterior": np.ones(len(v), bool)}), geometry=geometry,
        hi=region == 0, lo=region == 1, cheek=region == 2, brow=region == 3,
        inner=region == 4, face=region < 5, keep=region == 5,
    )

    def donor(top, bottom, cheek):
        return np.pad(np.array([top, bottom, cheek], "f"), (0, 197))

    partial, contact = donor(0, -2, -1.5), donor(2.5, -1.4, -1.5)
    grin = donor(0, -1.3, -1.4)
    actions = dict(squint=partial, smile_eye=donor(0.5, -0.3, -0.5), canthus_poses=np.stack([partial, grin]))
    monkeypatch.setattr(eyelids, "squint", lambda *_: (partial, contact))
    for name in ("arc", "follow", "contact"):
        monkeypatch.setattr(eyelids, name, lambda *_: np.zeros(200, "f"))
    result = eyelids._fit_lids(shape, None, actions)
    assert result["cranial_guard"] is True
    assert 0 < result["squint_open"][0] < contact[0]
    assert result["squint_open"][1] < -1
    assert result["smile_pressure"][1] < -1 and result["smile_pressure"][2] < -1
    assert not result["smile_pressure"][3:].any()


def _cheeks():
    # Two 24-vertex patches, a lateral fold on each side, the rim and a non-skin carrier.
    points = [[52, 16, -72]] * 24 + [[-44, 16, -72]] * 24
    points += [[46, -8, -72], [-38, -8, -72], [36, 0, -72], [-28, 0, -72], [52, 16, -72]]
    x = torch.tensor(points, dtype=torch.float32)
    n = len(x)
    part = torch.zeros(n, dtype=torch.long)
    part[-1] = 1
    masks = dict(skin_exterior=part.numpy() == 0, eyes=np.zeros(n, bool), ears=np.zeros(n, bool))
    rig = SimpleNamespace(V_rest=x, G=masks, eye_rim_tensors=[(torch.tensor([50]), torch.tensor([51]))])
    a = SimpleNamespace(x=x, cf=x, r=rig, face=torch.arange(n), part=part, geometry=lambda e, g: e[0] + g[0])

    def correct(value, e):
        shift = value * torch.tensor([0.0, -1.0, 0.0])
        extra = tuple(value.expand(n) if i == 3 else value.expand(n, 3) for i in range(5))
        return x + shift, extra, None, None

    poses = np.zeros((8, 385), "f")
    poses[:6, 0] = 1
    poses[6:, 0] = [1.5, 2.5]
    poses[6:, 383] = 0.5
    return SimpleNamespace(A=a, correct=correct), poses, torch.zeros(4)


def test_canthus_retains_six_pose_actor_and_idle_side():
    net, poses, cmd = _cheeks()
    old = Canthus(net, poses[:6], cmd)
    new = Canthus(net, poses, cmd)
    v, extra, _, _ = net.correct(torch.tensor(0.0), None)
    for command in ([0, 0, 0, 0], [0.8, 0.37, 0, 0], [1, 1, 1, 0], [0, 0, 0, 1]):
        cmd.copy_(torch.tensor(command))
        a, left = old.apply(v, extra)
        b, right = new.apply(v, extra)
        inactive = cmd[2:][(v[:, 0] < 4.0).long()] == 0
        inactive[50:] = True
        assert torch.equal(a[inactive], b[inactive])
        for first, second in zip(left, right):
            assert torch.equal(first[inactive], second[inactive])
    cmd[2:] = 1
    a, legacy = old.apply(v, extra)
    b, pressed = new.apply(v, extra)
    assert torch.all(b[:48, 1] < a[:48, 1])
    assert torch.equal(b[50:], v[50:])
    for first, second in zip(legacy, pressed):
        assert torch.all(first[:48] == torch.tensor(0.965) - 0.095)
        assert not first[48:].any()
        assert torch.all(second[:24] == 2) and torch.all(second[24:48] == 3)
        assert torch.all(second[48:50] > 0) and not second[50:].any()
    cmd.zero_()
    restored, values = new.apply(v, extra)
    assert torch.equal(restored, v)
    assert all(torch.equal(x, y) for x, y in zip(values, extra))


def test_canthus_rejects_unpaired_or_invalid_measurements():
    net, poses, cmd = _cheeks()
    with pytest.raises(ValueError, match="donors"):
        Canthus(net, poses[:7], cmd)
    poses[7, 383] = np.nan
    with pytest.raises(ValueError, match="donors"):
        Canthus(net, poses, cmd)
