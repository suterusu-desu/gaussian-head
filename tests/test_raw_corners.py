"""Self-contained CPU contract checks. Requires no footage, checkpoint, or device."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_head_actor.raw import corners
from gaussian_head_actor.raw.corners import observations
from gaussian_head_actor.volumetric.context import AssetContext, file_sha256
from gaussian_head_actor.volumetric.controls import VolumetricController
from gaussian_head_actor.volumetric.corner_motion import (
    actor_hashes,
    add_companion,
    configure,
    corner_command,
    validate_corners,
)


def _actions():
    return {
        "corner_depression": np.asarray([np.ones(150), -np.ones(150)], dtype=np.float32),
        "corner_companion": np.full(200, 0.5, dtype=np.float32),
    }


def test_opt_in_and_endpoints():
    old = np.linspace(-1, 1, 383, dtype=np.float32)
    validate_corners({})
    actions = _actions()
    validate_corners(actions)
    frown = {"smile": -1.0}
    for fields, extra, jaw in [
        ({}, {}, 0.0),
        (actions, {"smile": 0.0}, 0.0),
        (actions, {"smile": 0.1}, 0.2),
        (actions, {}, 1.0),
        (actions, {"pucker": 1.0}, 0.2),
        (actions, {"grit": 1.0}, 0.0),
        (actions, {"snarl": 1.0}, 0.0),
        (actions, {"mouth_x": -1.0}, 0.1),
        (actions, {"jaw_x": 1.0}, 0.1),
        (actions, {"press": 1.0}, 0.3),
        (actions, {"nose": 1.0}, 0.3),
    ]:
        axis, upper = corner_command(fields, old, frown | extra, jaw)
        assert axis is old and upper is None
        assert add_companion(old, upper) is old


def test_calibrated_support_and_overrides():
    actions = _actions()
    old = np.linspace(-1, 1, 383, dtype=np.float32)
    prior = old.copy()
    for blink in np.linspace(0.0, 1.0, 21):
        axis, upper = corner_command(actions, old, {"smile": -1.0, "blink": float(blink)}, 0.0)
        assert np.array_equal(axis[:200], old[:200])
        assert np.all(axis[200:350] == 1.0) and np.array_equal(axis[350:], old[350:])
        assert np.all(upper == 0.5)
    assert np.array_equal(prior, old)
    for channel in ("squint_l", "brow_l", "wide_l"):
        _, upper = corner_command(actions, old, {"smile": -1.0, channel: 1.0}, 0.0)
        assert (upper[:100] == 0.0).all() and (upper[100:] == 0.5).all()
    _, upper = corner_command(actions, old, {"smile": -1.0, "brow_r": -1.0}, 0.0)
    shape = np.full(583, 3.25, dtype=np.float32)
    result = add_companion(shape, upper)
    assert (result[:100] == 3.5).all() and (result[100:] == 3.25).all()
    assert np.array_equal(actions["corner_companion"], _actions()["corner_companion"])


def test_smooth_jaw_falloff_and_reversal():
    actions = _actions()
    old = np.linspace(-1, 1, 383, dtype=np.float32)

    def apply(jaw):
        lower, upper = corner_command(actions, old, {"smile": -0.77}, float(jaw))
        return np.r_[lower, np.zeros_like(old[:200]) if upper is None else upper]

    j = np.linspace(0.0, 1.0, 401)
    v = np.stack([apply(a) for a in j])
    assert np.array_equal(v, np.stack([apply(a) for a in j[::-1]])[::-1])
    assert np.abs(np.diff(v, axis=0)).max() < 0.03
    assert np.abs(v[-1] - v[-2]).max() < 1.0e-4


@pytest.mark.parametrize("field", ["corner_depression", "corner_companion"])
def test_corrupt_action_rejected(field):
    actions = _actions()
    for value in (None, np.zeros(1), actions[field].astype(int), actions[field] * np.nan, actions[field] * 10.0):
        with pytest.raises(ValueError, match=field):
            validate_corners(actions | {field: value})


def _sweep():
    points = np.zeros((80, 478, 2))
    points[:, 33, 0], points[:, 263, 0] = -50.0, 50.0
    points[:, [61, 78], 0] = -25.0
    points[:, [291, 308], 0] = 25.0
    points[:, [145, 374], 1] = 10.0
    points[16:37, [61, 291, 78, 308], 1] = 5.0
    glr = {
        "lm": np.arange(729),
        "xy": np.zeros((80, 729, 2)),
        "sigma": np.ones((80, 729)),
        "ok": np.ones(80, dtype=bool),
    }
    glr["xy"][16:37, :, 1] = 3.0
    gmr = {"keyframes": np.arange(0, 80, 4), "gmr": np.zeros((20, 383)), "K": np.eye(3)}
    gmr["gmr"][4:10, 200] = 1.0
    return glr, gmr, {"xy": points}


def test_unused_cycle_and_neutral_similarity():
    glr, gmr, tracked = _sweep()
    a = observations(glr, gmr, tracked)
    assert a["target"][0] == 5.0 and a["pose"][200] == 1.0
    assert (a["shift"][:, 1] == 3.0).all()
    for array in (tracked["xy"], glr["xy"], glr["sigma"]):
        array[40:] = np.nan
    glr["ok"][40:] = False
    gmr["gmr"][10:] = np.nan
    # Optional fast-transition keys are ranked globally across both cycles.
    gmr["gmr"][1::2] = np.nan
    b = observations(glr, gmr, tracked)
    assert all(np.array_equal(a[key], b[key]) for key in a)
    for array in (tracked["xy"], glr["xy"]):
        array[:40] = array[:40] * 2.0 + np.array([38.0, -120.0])
    glr["sigma"][:40] *= 2.0
    c = observations(glr, gmr, tracked)
    for key in ("target", "rest", "shift", "noise", "pose"):
        assert np.array_equal(a[key], c[key])


def test_missing_capture_support_rejected():
    glr, gmr, tracked = _sweep()
    with pytest.raises(ValueError, match="478-point"):
        observations(glr, gmr, {"xy": tracked["xy"][:-1]})
    with pytest.raises(ValueError, match="key poses"):
        observations(glr, dict(gmr, gmr=gmr["gmr"][:-1]), tracked)
    with pytest.raises(ValueError, match="intrinsics"):
        observations(glr, dict(gmr, K=gmr["K"][None]), tracked)
    glr["ok"][1] = False
    with pytest.raises(ValueError):
        observations(glr, gmr, tracked)
    glr["ok"][1] = True
    tracked["xy"][:, :, 1] = 0.0
    with pytest.raises(ValueError):
        observations(glr, gmr, tracked)


def test_neutral_camera_and_scale():
    rng = np.random.default_rng(65)
    v = rng.normal(size=(729, 3)) * [30.0, 25.0, 9.0]
    skin = np.ones(len(v), dtype=bool)
    rig = SimpleNamespace(V_rest=v, V_rest_np=v, G={"skin_exterior": skin})
    K = np.array([[1400.0, 0.0, 360.0], [0.0, 1400.0, 480.0], [0.0, 0.0, 1.0]])
    t = np.array([-5.0, 12.0, 610.0])
    q = (v + t) @ K.T
    data = {"lm": np.arange(len(v)), "rest": v[:, :2], "span": 240.0, "sigma": np.ones(len(v)), "K": K}
    data["image"] = q[:, :2] / q[:, 2:]
    for scale in (0.87, 1.0):
        rig.V_rest_np = v * scale
        W, found = corners._camera(rig, data)
        np.testing.assert_allclose(W[:3, 3], t * scale, atol=1.0e-6)
        np.testing.assert_allclose(W[:3, :3], np.eye(3), atol=1.0e-6)
        assert np.array_equal(found, K)
    skin[20:] = False
    with pytest.raises(ValueError, match="skin"):
        corners._camera(rig, data)


def _controller(path):
    labels = (
        "jaw_mid jaw_full closed teeth grin laugh kiss oh clench curl right left low high "
        "smile_eye wrath squint wide squeeze blink up down"
    )
    bank = {name: np.zeros(383, "f") for name in labels.split()}
    bank["blink"][:200] = 1.0
    xr = np.zeros((68, 383), "f")
    xr[30, 210] = 0.3
    np.savez(path, **bank, xr=xr, names=np.arange(68).astype(str), signed_effort=True)
    return VolumetricController(path, muscles=True)


def test_mount_and_live_controls(tmp_path):
    old = _controller(tmp_path / "actions.npz")
    control = VolumetricController(old.path, muscles=True)
    subject, rest = tmp_path / "subject", tmp_path / "rest"
    subject.write_bytes(b"subject")
    rest.write_bytes(b"rest")
    ctx = AssetContext(subject=subject, rest_mesh=rest)
    stage = SimpleNamespace(ctx=ctx, control=control)
    configure(stage)
    assert "corner_depression" not in control.d
    path = tmp_path / "corner_motion.npz"
    np.savez(path, **_actions(), **actor_hashes(ctx))
    ctx.calibration["corner_motion"] = path
    configure(stage)
    assert control(smile=-1.0)[0][210] == 1.0
    for b in np.linspace(0.0, 1.0, 21):
        shape, _ = control(smile=-1.0, blink=b)
        base, _ = old(smile=-1.0, blink=b)
        np.testing.assert_allclose(shape[:200] - base[:200], 0.5, atol=1.0e-6)
        assert np.array_equal(shape[350:], base[350:])
    for q in ({}, {"smile": 0.8}, {"smile": -1.0, "jaw": 1.0}, {"smile": -1.0, "mouth_x": 1.0}):
        assert np.array_equal(old(q)[0], control(q)[0])
    assert np.array_equal(old.openxr(np.ones(68))[0], control.openxr(np.ones(68))[0])
    with pytest.raises(ValueError, match="Duplicate"):
        configure(stage)
    subject.write_bytes(b"different")
    with pytest.raises(ValueError, match="subject_sha256"):
        configure(SimpleNamespace(ctx=ctx, control=old))
    assert "corner_depression" not in old.d


def test_study_provenance_and_write_once(tmp_path, monkeypatch):
    from gaussian_head_actor.volumetric import loader

    folder = tmp_path / "sweeps" / "corners"
    folder.mkdir(parents=True)
    actor = tmp_path / "actor.json"
    for key in ("subject", "rest_mesh"):
        (tmp_path / key).write_bytes(key.encode())
    actor.write_text(
        json.dumps(
            {"subject": "subject", "rest_mesh": "rest_mesh", "actions": "actions.npz", "checkpoint": "checkpoint"}
        )
    )
    _controller(tmp_path / "actions.npz")
    ctx = AssetContext.from_json(actor)
    source = tmp_path / "study.mp4"
    source.write_bytes(b"synthetic provenance fixture")
    meta = {"source": {"corners": str(source)}, "sha256": {"corners": file_sha256(source)}, **actor_hashes(ctx)}
    (folder.parent / "inputs.json").write_text(json.dumps(meta))
    np.savez(folder / "tracked.npz", xy=np.zeros((240, 478, 2), "f"))
    np.savez(folder / "glr.npz", ok=np.ones(240, bool))
    np.savez(folder / "gmr.npz", keyframes=np.arange(240))

    def restore(ctx, *, device):
        assert device == "cpu"
        return SimpleNamespace(eval=lambda: SimpleNamespace(requires_grad_=lambda _: object()))

    monkeypatch.setattr(loader, "restore_volumetric_model", restore)
    monkeypatch.setattr(corners, "calibrate", lambda *args: _actions())
    out = tmp_path / "output.npz"
    corners.run(actor, folder, out)
    with np.load(out, allow_pickle=False) as archive:
        assert np.array_equal(archive["corner_depression"], _actions()["corner_depression"])
        assert str(archive["source_sha256"]) == meta["sha256"]["corners"]
    with pytest.raises(FileExistsError):
        corners.run(actor, folder, out)
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="source"):
        corners.run(actor, folder, tmp_path / "other.npz")
