# SPDX-License-Identifier: MIT
"""Synthetic CPU checks for the optional calibrated laugh effort."""

import io
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.joy import observations
from gaussian_head_actor.raw.joy.exposure import expose
from gaussian_head_actor.raw.joy.observations import _prefix, bands, boundary
from gaussian_head_actor.volumetric.joint_effort import (
    Driver,
    Surface,
    configure,
    identify,
    peak,
    validate,
)
from gaussian_head_actor.volumetric.stage import VolumetricStage


class Controls:
    muscles = True

    def __call__(self, q):
        assert "joy" not in q
        pose = np.zeros(596, "f")
        pose[0] = q.get("blink", 0.0)
        pose[593] = q.get("squint", 0.0)
        return pose, np.array([q.get("gaze_x", 0.0), 0.0], "f")

    def openxr(self, q):
        return self(q)


def sample():
    return {
        "format": "joint-effort-1",
        "source": "1" * 64,
        "training": "2" * 64,
        "stop": 20,
        "base": Controls()(peak())[0],
        "axis": np.full(182, 0.5, "f"),
        "passage": np.full((2, 182), 0.22, "f"),
        "combined": np.full((5, 182), 0.13, "f"),
        "skin_indices": np.array([0, 1], np.int64),
        "skin_dx": np.full((2, 3), 0.3, "f"),
        "skin_gradient": np.full((2, 3, 3), 0.1, "f"),
        "skin_periorbit": np.array([0.0, 1.0], "f"),
        "skin_shade": np.array([-0.2, 0.03], "f"),
        "oral_indices": np.array([2, 3], np.int64),
        "oral_change": np.full((2, 3), 0.25, "f"),
    }


def test_effort_is_optional_symmetric_and_reversible():
    d = Driver(Controls(), sample())
    active = dict(peak(), joy=1.0, gaze_x=0.23)
    for change in (
        {"joy": 0},
        {"smile": -1},
        {"jaw": 0},
        {"press": 1},
        {"grit": 0.35},
        {"mouth_x": -1},
        {"pucker": 0.30},
        {"tongue": 0.56},
    ):
        q = active | change
        pose, gaze = d(q)
        q.pop("joy")
        ref, g = Controls()(q)
        np.testing.assert_array_equal(pose[:-6], ref)
        np.testing.assert_array_equal(gaze, g)
        assert not pose[-6:].any()
    assert len(d.openxr({})[0]) == 596
    poses = np.stack([d(active, joy=w)[0] for w in np.linspace(0.0, 1.0, 121)])
    for old, w in zip(poses[::-1], np.linspace(0.0, 1.0, 121)[::-1]):
        np.testing.assert_array_equal(d(active, joy=w)[0], old)
    np.testing.assert_array_equal(poses[-1, 200:382], sample()["axis"])
    assert np.max(abs(np.diff(poses[:, 200]))) < 0.02
    assert np.array_equal(poses[-1, -6:], np.array([1.0, 1.0, 0.68, 0.68, 0.96, 0.96], "f"))
    left = d(active, squint_l=0.0, blink=0.0)[0]
    right = d(active, squint_r=0.0, blink=1.0)[0]
    np.testing.assert_array_equal(left[1:], right[1:])
    assert left[0] == 0 and right[0] == 1 and 0 < left[-5] < 1
    for invalid in (np.nan, np.inf, -1, 1.02, "1", [1], None):
        with pytest.raises(ValueError, match="laugh effort"):
            d(active, joy=invalid)


def test_effort_packet_keeps_camera_and_torso_and_resets_for_legacy_pose():
    st = VolumetricStage.__new__(VolumetricStage)
    st.control = Driver(Controls(), sample())
    st.arc = st.pressure = st.cheek = st.quiet = st.lips = st.torso = True
    st.joy_slot = 614
    st.native = torch.zeros(626)
    st.buf = torch.zeros_like(st.native)
    st.arr = st.buf.numpy()
    pose, gaze = st.control(peak(), joy=1.0, gaze_x=0.5)
    W = np.eye(4, dtype="f")
    torso = np.arange(6, dtype="f")
    st.load(pose, gaze, W, torso)
    np.testing.assert_array_equal(st.native[383:385], gaze)
    np.testing.assert_array_equal(st.native[385:401], W.ravel())
    np.testing.assert_array_equal(st.native[614:620], pose[-6:])
    np.testing.assert_array_equal(st.native[-6:], torso)
    for width in (596, 383):
        st.load(pose[:width], gaze, W)
        assert not st.native[614:].any()
    pose[-1] = np.nan
    with pytest.raises(ValueError, match="laugh effort"):
        st.load(pose, gaze, W)


def test_local_transport_preserves_rigid_arch_and_disabled_field():
    gain = torch.zeros(6)
    f = Surface(sample(), gain)
    field = torch.zeros(6, 3), torch.eye(3).repeat(6, 1, 1), torch.ones(6), torch.full((6, 3), 0.5)
    assert all(torch.equal(a, b) for a, b in zip(field, f(field)))
    gain[0] = 1.0
    x, cov, opacity, color = f(field)
    assert x[0].any() and not x[1:].any()
    assert torch.equal(cov[1:], field[1][1:]) and torch.linalg.eigvalsh(cov).min() > 0.0
    assert torch.equal(opacity, field[2])
    assert color[0, 0] < 0.5 and color[1, 0] == 0.5
    assert (color[2:4] == 0.75).all() and (color[4:] == 0.5).all()
    gain[1] = 1.0
    assert f(field)[0][1].any()
    gain.zero_()
    assert all(torch.equal(a, b) for a, b in zip(field, f(field)))


def test_archive_rejects_wrong_actor_stale_actions_bad_tags_and_coefficients(tmp_path):
    parts = np.array([0, 0, 4, 9, 10, 9])
    oral = SimpleNamespace(profile=True, index=torch.tensor([2, 3, 4]), rigid=torch.tensor([1, 2]))
    assets = SimpleNamespace(
        part=torch.as_tensor(parts), x=torch.zeros(6, 3), r=SimpleNamespace(V_rest_np=np.ones((3, 3)))
    )
    paths = {k: tmp_path / k for k in ("oral_field", "actions", "joint_effort.npz")}
    for k in ("oral_field", "actions"):
        paths[k].write_bytes(k.encode())
    ctx = SimpleNamespace(calibration=paths, resolve_calibration=lambda k: paths[k + ".npz"])
    st = SimpleNamespace(
        A=assets, ctx=ctx, net=SimpleNamespace(), control=Controls(), _fitted_oral=(oral, None)
    )
    st.control.path = paths["actions"]
    binding = identify(st)
    data = sample() | binding
    base = data["base"]
    validate(data, parts, base, binding)
    for change in (
        {"subject": "a" * 64},
        {"actions": "0" * 64},
        {"dental": "1" * 64},
        {"stop": 0},
        {"base": base + 0.22},
        {"axis": data["axis"].astype("d")},
        {"passage": data["passage"][:1]},
        {"skin_indices": np.array([1, 1])},
        {"oral_indices": np.array([2, 4])},
        {"oral_change": data["oral_change"] * np.nan},
        {"skin_gradient": data["skin_gradient"] * 4},
        {"skin_periorbit": -data["skin_periorbit"]},
        {"unsupported": True},
    ):
        with pytest.raises(ValueError):
            validate(data | change, parts, base, binding)
    gain = torch.zeros(6)
    np.savez(paths["joint_effort.npz"], **(data | {"oral_indices": np.array([2, 5])}))
    with pytest.raises(ValueError, match="rigid"):
        configure(st, gain)
    assert not hasattr(st.net, "joint_effort") and not hasattr(oral, "coexist")
    np.savez(paths["joint_effort.npz"], **data)
    configure(st, gain)
    gain[3] = 0.9
    assert isinstance(st.control, Driver) and oral.coexist[1] == gain[3]


def test_development_boundary_and_prefix_exclude_reserved_values(tmp_path):
    assert boundary(tmp_path, 40, None) == 20
    manifest = tmp_path / "scope.json"
    manifest.write_text(json.dumps({"partition": "0..21 development, 22..39 reserve"}))
    assert boundary(tmp_path, 40, None) == 22
    assert boundary(tmp_path, 40, 17) == 17
    for invalid in (23, 40, -1, 1.5):
        with pytest.raises(ValueError):
            boundary(tmp_path, 40, invalid)
    manifest.write_text(json.dumps({"partition": "0..22 development, 22..39 reserve"}))
    with pytest.raises(ValueError):
        boundary(tmp_path, 40, None)
    values = np.arange(80, dtype="f").reshape(40, 2)
    buf = io.BytesIO()
    np.save(buf, values)
    path = tmp_path / "data.npz"
    with ZipFile(path, "w") as archive:
        # Remove the reserve entirely, while retaining the original header.
        archive.writestr("xy.npy", buf.getvalue()[: -values[22:].nbytes])
    np.testing.assert_array_equal(_prefix(path, "xy", values.shape, 22, "f"), values[:22])
    for shape, kind, stop in [((40, 3), "f", 22), (values.shape, "i", 22), (values.shape, "f", 23)]:
        with pytest.raises(ValueError):
            _prefix(path, "xy", shape, stop, kind)


def test_observe_never_admits_a_second_hold(tmp_path, monkeypatch):
    raw = np.lib.format.open_memmap(tmp_path / "raw.npy", mode="w+", dtype=np.uint8, shape=(24, 960, 720, 3))
    raw[6:12, 69:77, 65:95] = 225
    raw[6:12, 106:112, 65:95] = 180
    del raw
    p = np.zeros((24, 478, 2), "f")
    p[:, [33, 263, 61, 291]] = [[30, 90], [130, 90], [53, 90], [107, 90]]
    p[:6, [145, 374], 1] = 6
    p[6:, [13, 82, 312]] = [80, 65]
    p[6:, [14, 87, 317]] = [80, 115]
    p[12:] = np.nan
    np.savez(tmp_path / "tracked.npz", xy=p)
    sd = np.ones((24, 729), "f")
    sd[12:] = np.nan
    np.savez(
        tmp_path / "glr.npz",
        lm=np.arange(729),
        xy=np.stack((sd, sd), axis=2),
        sigma=sd,
        ok=np.arange(24) < 12,
    )
    e = np.repeat(np.array([0, 0, 1, 1, np.nan], "f")[:, None], 383, axis=1)
    np.savez(tmp_path / "gmr.npz", keyframes=[0, 4, 6, 9, 12], gmr=e, K=np.eye(3))
    monkeypatch.setattr(observations, "_register", lambda *args: {})
    result, prefix = observations.observe(tmp_path, None, np.zeros((729, 3)), None)
    assert len(prefix) == 12
    np.testing.assert_array_equal(result["seed"], np.ones(383))
    np.testing.assert_array_equal(result["enamel"][:, 0], np.arange(6, 12))


def test_both_arch_measurement_and_depth_order():
    p = np.zeros((478, 2))
    p[[33, 263, 13, 14]] = [[30, 90], [130, 90], [80, 65], [80, 115]]
    rgb = np.zeros((160, 160, 3), np.uint8)
    rgb[69:77, 65:95] = 225
    assert np.isnan(bands(rgb, p)).all()
    rgb[106:112, 65:95] = 180
    np.testing.assert_allclose(bands(rgb, p)[:4], [43, 8, 29, 6], atol=0.55)
    field = ([[0, 0, 6], [0, 0, 3]], np.tile(np.eye(3), (2, 1, 1)), [0.5, 0.8], [[0, 1], [1, 0]])
    K = np.array([[9, 0, 4.5], [0, 9, 4.5], [0, 0, 1]])
    image, visible = expose(field, np.eye(4), K, 0.3, 9)
    np.testing.assert_allclose(image[4, 4], [0.8, 0.1, 0.9], atol=1e-6)
    assert visible[1] > visible[0]
    small, mass = expose(field, np.eye(4), K, 0.3, 9, budget=1)
    np.testing.assert_allclose(small, image, atol=1e-6)
    np.testing.assert_allclose(mass, visible, atol=1e-6)
