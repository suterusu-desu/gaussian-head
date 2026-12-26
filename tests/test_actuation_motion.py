"""Exercise the signed live controller on a synthetic bounded smile/jaw fit."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw import signed_motion
from gaussian_head_actor.raw.actuation_motion import _protect_lips, regularize_jaw
from gaussian_head_actor.raw.lower import _controller
from gaussian_head_actor.volumetric.context import AssetContext
from gaussian_head_actor.volumetric.controls import VolumetricController


def _rig():
    groups = ("upper_lip", "lower_lip", "lower_teeth_and_gums")
    tags = {name: np.arange(15) // 5 == i for i, name in enumerate(groups)}
    x = 4 + np.tile(np.arange(-18, 19, 9), 3)
    mesh = np.column_stack((x, np.repeat([65, 75, 84], 5), np.full(15, -90)))
    basis = torch.zeros(383, 15, 3)
    basis[220, 2, 2] = 1.0
    return SimpleNamespace(B_exp=basis.flatten(1), V_rest_np=mesh, G=tags)


def _actions():
    names = (
        "jaw_mid jaw_full closed teeth grin laugh kiss oh clench curl right left low high "
        "smile_eye wrath squint wide blink squeeze up down"
    )
    data = {key: np.zeros(383, "f") for key in names.split()}
    j = np.array([0.0, 0.25, 0.5, 0.75, 0.9, 1.0])
    s = np.array([0.0, 0.15, 0.5, 0.75, 1.0])
    table = np.zeros((len(j), len(s), 182), "f")
    table[..., 0] = (0.8 + 3.6 * j[:, None] ** 5) * s  # clips during combined action
    table[..., 1] = s
    data.update(
        jaw_from_rest=True,
        signed_effort=True,
        jaw_knots=j,
        smile_knots=s,
        jaw_surface=table,
        jaw_companion=np.zeros(182, "f"),
        xr=np.zeros((68, 383), "f"),
        names=np.arange(68).astype(str),
    )
    data["jaw_mid"][202] = 0.3
    data["jaw_full"][202] = 0.5
    data["jaw_companion"][2] = 0.2
    data["xr"][30, 201] = 0.1
    return data


def test_live_sweeps_keep_extremes_and_reduce_acceleration():
    data = _actions()
    before = _controller(data)
    after = _controller({**data, **regularize_jaw(_rig(), data)})
    axis = np.linspace(0.0, 1.0, 81)
    for j in axis:
        for s in (-0.5, 0.0):
            np.testing.assert_array_equal(before(jaw=j, smile=s)[0], after(jaw=j, smile=s)[0])
    for j in (0.0, 1.0):
        np.testing.assert_allclose(before(jaw=j, smile=1.0)[0], after(jaw=j, smile=1.0)[0], atol=1e-6)

    def acceleration(ctrl, commands):
        poses = [ctrl(jaw=j, smile=s)[0] for j, s in commands]
        return np.linalg.norm(np.diff(poses, n=2, axis=0), axis=1).max()

    for sweep in (
        [(j, 1.0) for j in axis],
        [(1.0, s) for s in axis],
        [(0.5, s) for s in (-0.025, 0.0, 0.025)],
    ):
        assert acceleration(after, sweep) < 0.65 * acceleration(before, sweep)


def test_protects_inward_motion_without_changing_other_modes():
    delta = np.zeros((2, 1, 182))
    delta[:, 0, 0] = 0.1
    delta[1, 0, 20] = 0.4
    corrected = delta - _protect_lips(_rig(), delta)
    np.testing.assert_array_equal(corrected[0], delta[0])
    np.testing.assert_array_equal(corrected[..., 0], delta[..., 0])
    assert abs(corrected[1, 0, 20]) < 0.2


@pytest.mark.parametrize("error", ["signed", "axis", "neutral", "nonfinite"])
def test_rejects_invalid_calibration(error):
    data = _actions()
    if error == "signed":
        data["signed_effort"] = False
    elif error == "axis":
        data["jaw_knots"][2] = data["jaw_knots"][1]
    elif error == "neutral":
        data["jaw_surface"][1, 0, 0] = 1.0
    else:
        data["jaw_surface"][1, 1, 0] = np.nan
    with pytest.raises(ValueError):
        regularize_jaw(_rig(), data)


def test_signed_release_is_opt_in_and_preserves_direct_depressors(tmp_path):
    data = _actions()
    legacy = _controller(data)
    data["signed_release"] = True
    path = tmp_path / "actions.npz"
    np.savez(path, **data)
    live = VolumetricController(path)
    for controls in ({}, {"smile": -1.0}, {"jaw": 1.0}, {"jaw": 1.0, "smile": 1.0}):
        np.testing.assert_array_equal(live(controls)[0], legacy(controls)[0])
    for effort in (-1.0, -0.8, -0.14):
        np.testing.assert_array_equal(live(jaw=1.0, smile=effort)[0], live(jaw=1.0)[0])
    assert legacy(jaw=1.0, smile=-1.0)[0][201] == pytest.approx(0.055)
    for j in np.linspace(0.0, 1.0, 13):
        assert live(jaw=j, smile=-1.0)[0][201] == pytest.approx(0.1 * (1.0 - j))
    # A measured OpenXR depressor, including unilateral effort, remains independent.
    raw = np.zeros(68, "f")
    raw[24], raw[30] = 1.0, 0.77
    np.testing.assert_array_equal(live.openxr(raw)[0], legacy.openxr(raw)[0])


def test_signed_join_crosses_zero_without_a_velocity_step():
    data = _actions()
    data["smile_eye"][17] = -0.8
    live = _controller(dict(data, signed_release=True))
    for j in (0.0, 0.5, 0.85, 1.0):
        rest = live(jaw=j)[0]
        for side in (-1.0, 1.0):
            a, b = (live(jaw=j, smile=side * step)[0] - rest for step in (0.002, 0.001))
            assert np.linalg.norm(b) <= 0.26 * np.linalg.norm(a) + 1e-7


@pytest.mark.parametrize("value", [1.0, np.nan, np.array([True]), "false"])
def test_refuse_malformed_signed_release(tmp_path, value):
    path = tmp_path / "actions.npz"
    np.savez(path, **_actions(), signed_release=value)
    with pytest.raises(ValueError, match="signed_release"):
        VolumetricController(path)


def test_open_grin_gradient_and_gates():
    data = _actions()
    data.update(regularize_jaw(_rig(), data))
    commands = [(0.79, 0.9, 0.0), (0.9, 0.8, 0.1), (1.0, 1.0, 0.0)]
    fields, pose = signed_motion._response(data, commands)
    delta = torch.zeros(182, requires_grad=True)
    updated = fields(torch.ones(182) * 0.3)
    assert np.all(updated["grin_bridge"][[0, -1]] == 0)
    assert updated["grin_bridge"][63, 2] > 0.0
    new = _controller(dict(data, **updated))
    old = _controller(data)
    for q in (
        {}, {"smile": -1.0, "jaw": 1.0}, {"smile": 1.0}, {"jaw": 1.0},
        {"jaw": 0.82, "smile": 1.0, "pucker": 0.7}, {"jaw": 0.82, "smile": 1.0, "tongue": 1.0},
    ):
        np.testing.assert_array_equal(old(q)[0], new(q)[0])
    analytic, = torch.autograd.grad(pose(delta)[:, 202].sum(), delta)
    h = torch.zeros(182)
    h[2] = 0.01
    numeric = (pose(h)[:, 202] - pose(-h)[:, 202]).sum() / 0.02
    assert analytic[2].item() == pytest.approx(numeric.item(), abs=1e-5)
    assert torch.isfinite(analytic).all()


@pytest.mark.parametrize("bad", ["shape", "nonfinite", "endpoint", "knots"])
def test_refuse_malformed_grin_bridge(tmp_path, bad):
    data = _actions()
    bridge = np.zeros((len(data["jaw_knots"]), 182), "f")
    if bad == "shape":
        bridge = bridge[:, :-1]
    elif bad == "nonfinite":
        bridge[3, 0] = np.nan
    elif bad == "endpoint":
        bridge[-1, 0] = 0.1
    else:
        data["jaw_knots"][2] = 0.0
    path = tmp_path / "actions.npz"
    np.savez(path, **data, grin_bridge=bridge)
    with pytest.raises(ValueError, match="grin_bridge"):
        VolumetricController(path)


def _registered(tmp_path, monkeypatch):
    root = tmp_path / "subject"
    folder = root / "controls"
    folder.mkdir(parents=True)
    scene = root / "capture/scene.npz"
    capture = root / "capture.json"
    capture.write_text("{}")
    checkpoint = root / "response.pt"
    checkpoint.write_bytes(b"test")
    data = _actions()
    for key in ("pressure_codes", "fiber_metric", "canthus_poses", "quiet_brow", "lip_pressure"):
        data[key] = np.zeros(1, "f")
    bank = folder / "bank.npz"
    np.savez(bank, **data, extra_field=np.array(["preserve", "me"]))
    actor = folder / "actor.json"
    actor.write_text(json.dumps({
        "asset_root": "..", "actions": "controls/bank.npz", "checkpoint": "response.pt",
        "calibration": {"skin_support": "skin.npz"}, "extra_setting": 3,
    }))
    sequence = SimpleNamespace(check=np.array([False, True, False]), paths=SimpleNamespace(scene_npz=scene))
    cap = SimpleNamespace(sequence=sequence, driver=bank)
    evidence = SimpleNamespace(
        pose={"laugh": np.array([0, 1])}, rows=np.array([0, 2]), take=np.array([0, 0]),
        mean=lambda key: data[key], receipt={"laugh": [["take-1", 0], ["take-1", 2]]},
    )
    monkeypatch.setattr(signed_motion.RegisteredCapture, "from_json", lambda _: cap)
    monkeypatch.setattr(signed_motion, "full_head_evidence", lambda _: evidence)
    return actor, capture, cap, evidence


def test_calibration_preserves_unknown_settings_and_bank_and_relative_paths(tmp_path, monkeypatch):
    actor, capture, _, _ = _registered(tmp_path, monkeypatch)
    out = tmp_path / "test" / "next"
    before = AssetContext.from_json(actor)
    old = before.actions.read_bytes()
    path = signed_motion.calibrate(actor, capture, out, release=True)
    after = AssetContext.from_json(path)
    assert before.actions.read_bytes() == old
    assert before.calibration == after.calibration
    assert before.checkpoint == after.checkpoint
    settings = json.loads(path.read_text())
    assert settings["extra_setting"] == 3
    assert not Path(settings["asset_root"]).is_absolute()
    assert not Path(settings["actions"]).is_absolute()
    with np.load(before.actions) as original, np.load(after.actions) as new:
        assert set(new) == set(original) | {"signed_release"}
        for k in original:
            np.testing.assert_array_equal(original[k], new[k])
    with pytest.raises(FileExistsError):
        signed_motion.calibrate(actor, capture, out, release=True)
    with pytest.raises(ValueError, match="already installed"):
        signed_motion.calibrate(path, capture, tmp_path / "again", release=True)


def test_blink_only_checks_compatibility_and_preserves_mouth(tmp_path, monkeypatch):
    actor, capture, _, _ = _registered(tmp_path, monkeypatch)
    bank = AssetContext.from_json(actor).actions
    with np.load(bank) as data:
        raw = dict(data)
    raw["blink_axis"] = np.array([0., .3, .68, 1.], "f")
    np.savez(bank, **raw, blink_contact=np.zeros(3))
    with pytest.raises(ValueError, match="second contact"):
        signed_motion.calibrate(actor, capture, tmp_path / "invalid", blink=True)
    np.savez(bank, **raw)
    new = signed_motion.calibrate(actor, capture, tmp_path / "lid", blink=True)
    with np.load(AssetContext.from_json(new).actions) as d:
        assert set(d) == set(raw) | {"blink_response"}
        assert d["blink_response"].dtype == np.bool_ and d["blink_response"].item()
        for name, value in raw.items():
            np.testing.assert_array_equal(value, d[name])
    with pytest.raises(ValueError, match="already installed"):
        signed_motion.calibrate(new, capture, tmp_path / "twice", blink=True)


def test_signed_motion_refuses_only_invalidated_bindings(tmp_path, monkeypatch):
    actor, capture, _, _ = _registered(tmp_path, monkeypatch)
    config = json.loads(actor.read_text())
    package = actor.parent.parent / "lining.npz"
    config["calibration"]["oral_field"] = package.name
    actor.write_text(json.dumps(config))
    ctx = AssetContext.from_json(actor)
    np.savez(package, version=2)
    signed_motion._check_bindings(ctx, grin=True, cheek=True)
    np.savez(package, version=1, jaw_surface=np.zeros(1))
    signed_motion._check_bindings(ctx, grin=True, cheek=False)
    with pytest.raises(ValueError, match="oral_field"):
        signed_motion.calibrate(actor, capture, tmp_path / "bad", cheek=True)
    np.savez(package, version=1, jaw_surface=np.zeros(1), jaw_companion=np.zeros(1))
    with pytest.raises(ValueError, match="oral_field"):
        signed_motion.calibrate(actor, capture, tmp_path / "bad", grin=True)
    assert signed_motion.calibrate(actor, capture, tmp_path / "release", release=True).is_file()
    config["calibration"]["joint_effort"] = "effort.npz"
    actor.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="joint_effort"):
        signed_motion.calibrate(actor, capture, tmp_path / "bad", release=True)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("bad", ["held", "donor", "scene", "incomplete", "none"])
def test_calibration_requires_same_training_partition(tmp_path, monkeypatch, bad):
    actor, capture, cap, evidence = _registered(tmp_path, monkeypatch)
    if bad == "held":
        evidence.rows[1] = 1
    elif bad == "donor":
        evidence.mean("laugh")[211] = 0.1
    elif bad == "scene":
        cap.sequence.paths.scene_npz = tmp_path / "other.npz"
    elif bad == "incomplete":
        monkeypatch.setattr(signed_motion, "full_head_evidence", lambda _: None)
    out = tmp_path / "bad"
    with pytest.raises(ValueError):
        signed_motion.calibrate(actor, capture, out, release=bad != "none")
    assert not out.exists()


def test_cheek_uses_the_same_split_and_one_model_after_grin(tmp_path, monkeypatch):
    from gaussian_head_actor.raw import cheek_motion
    from gaussian_head_actor.volumetric import loader

    actor, capture, cap, evidence = _registered(tmp_path, monkeypatch)
    bank = AssetContext.from_json(actor).actions
    with np.load(bank) as data:
        raw = dict(data)
    raw["blink_axis"] = np.array([0., .3, .68, 1.], "f")
    raw["canthus_aligned"] = np.bool_(True)
    np.savez(bank, **raw)
    original = bank.read_bytes()
    events = []
    model = torch.nn.Identity()

    def restore(ctx, device):
        assert device == "cpu"
        events.append("load")
        return model

    def grin(net, d):
        assert net is model
        events.append("grin")
        return {"grin_bridge": np.zeros((len(d["jaw_knots"]), 182), "f")}, {}

    def cheek(net, source, d, rows):
        assert net is model and source is cap and rows is evidence
        assert "grin_bridge" in d and d["signed_release"] and d["blink_response"]
        events.append("cheek")
        return {"canthus_aligned": np.bool_(False)}, {"donors": [["take-1", 0]]}

    monkeypatch.setattr(loader, "restore_volumetric_model", restore)
    monkeypatch.setattr(signed_motion, "fit_grin", grin)
    monkeypatch.setattr(cheek_motion, "fit_cheek", cheek)
    target = tmp_path / "combined"
    path = signed_motion.calibrate(actor, capture, target, release=True, grin=True, cheek=True, blink=True)
    assert events == ["load", "grin", "cheek"]
    assert original == bank.read_bytes()
    with np.load(AssetContext.from_json(path).actions) as d:
        assert not d["canthus_aligned"] and d["blink_response"]
        np.testing.assert_array_equal(raw["extra_field"], d["extra_field"])
    assert json.loads((target / "fit.json").read_text())["cheek"]["donors"] == [["take-1", 0]]
