# SPDX-License-Identifier: MIT
"""CPU-only synthetic observations of registration, circulation, depth and optical stress."""

import json
from pathlib import Path

import numpy as np
import pytest

from gaussian_head_actor.raw import (
    upper_basis,
    upper_cheek,
    upper_motion,
    upper_solve,
    upper_tracks,
)
from gaussian_head_actor.volumetric.context import AssetContext, file_sha256


def test_press_limits_compression_without_displacing_the_cheeks_or_lid_margin():
    y = np.arange(-90, 45, dtype="f")
    raw = np.zeros((135, 4, 3), "f")
    raw[:, :, 1] = (4.9 * np.exp(-(((y + 13) / 3.9) ** 2)))[:, None]
    raw[:, :, 0] = 0.64 * raw[:, :, 1]
    raw[:, :, 2] = -0.15 * raw[:, :, 1]
    raw[100:120] = 0.8
    saved = raw.copy()
    smooth = upper_cheek.compress(raw)
    assert np.diff(raw[:87, :, 1], axis=0).min() < -0.9
    assert np.diff(smooth[:87, :, 1], axis=0).min() >= -0.48001
    assert 2 < smooth[:87, :, 1].max() < raw[:87, :, 1].max()
    np.testing.assert_array_equal(smooth[87:], saved[87:])
    np.testing.assert_array_equal(raw, saved)


def test_reject_flip_clipped_hold_and_short_studies():
    upper_solve.spans(96, [18, 36], [44, 62])
    for a, b in [
        ([0, 20], [44, 62]),
        ([18, 36], [44, 92]),
        ([18, 29], [44, 62]),
        ([18, 36], [34, 62]),
        ([44, 62], [18, 36]),
    ]:
        with pytest.raises(ValueError):
            upper_solve.spans(96, a, b)


def test_reject_border_contamination_on_an_intermediate_frame(monkeypatch):
    from gaussian_head_actor.raw import prepare

    def movie(path, count):
        for frame in range(count):
            photo = np.full((720, 720, 3), 200, np.uint8)
            if frame == 7:
                photo[0, 298] = 50
            yield photo

    monkeypatch.setattr(prepare, "decode_video", movie)
    with pytest.raises(ValueError, match="frame 7"):
        list(upper_motion.photos(Path("source"), 12))


def test_displacement_requires_visible_support_on_both_sides():
    x = np.linspace(260.0, 460.0, 120)
    points = np.c_[x, np.full(len(x), 251.0)]
    weights = np.ones((96, len(x)))
    observed = np.zeros((*weights.shape, 2))
    observed[18:36, :, 1] = -17.0
    observed[44:62, :, 1] = 9.0

    def solve():
        return upper_solve.movement(observed, weights, points, points[:, 1], [18, 36], [44, 62])

    assert solve() == [[0.0, -17.0, 9.0, 0.0]] * 2
    weights[:, :60] = 0.0
    with pytest.raises(ValueError, match="optical support"):
        solve()
    weights[:] = 1.0
    observed *= -1.0
    with pytest.raises(ValueError, match="upward"):
        solve()


def test_sightline_compensates_camera_parallax_and_pixel_centres():
    x, y = np.meshgrid(np.arange(-25.0, 26.0), np.arange(-10.0, 11.0))
    points = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    pose = np.eye(4)
    pose[2, 3] = 1000.0
    motion = np.repeat(pose[None], 3, axis=0)
    motion[1, 0, 3] = 4.0
    motion[2, 1, 3] = -2.0
    k = np.array([[2000.0, 0.0, 360.0], [0.0, 2000.0, 360.0], [0.0, 0.0, 1.0]])
    sensor = np.array([[335.5, 346.5], [380.5, 371.5]])
    xyz, base = upper_tracks.sightlines(sensor, points, pose, k, motion)
    np.testing.assert_allclose(xyz[:, :2], (sensor - 360.0) / 2.0)
    np.testing.assert_allclose(xyz[:, 2], 0.0)
    np.testing.assert_allclose(base, np.array([sensor, sensor + [8, 0], sensor + [0, -4]]) - 0.5)


def test_bidirectional_trajectory_returns_to_neutral():
    rng = np.random.default_rng(11)
    raw = rng.integers(30, 225, size=(112, 112, 3), dtype=np.uint8)
    x, y = np.meshgrid(np.arange(28, 84, 4), np.arange(28, 84, 4))
    points = np.stack([x.ravel(), y.ravel()], 1)
    shifts = np.array([0, -1, -2, -3, -2, -1, 0], "f")
    movie = [np.roll(raw, int(step), axis=0) for step in shifts]
    guess = np.broadcast_to(points, (len(movie), *points.shape)).copy().astype("f")
    actual, q, cycle = upper_tracks.integrate(movie, points, guess, x.shape)
    assert np.median(q) > 0.8 and np.percentile(cycle, 90) < 0.1
    np.testing.assert_allclose(np.median(actual[:, :, 1] - points[:, 1], axis=1), shifts, atol=0.05)


def test_reconstruct_material_motion_in_mm_with_untrusted_outliers():
    x, y = np.meshgrid(np.arange(-63.0, 64.0, 2.0), np.arange(-67.0, 3.0, 2.0))
    pts = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], 1)
    weight = np.ones((6, len(pts)))
    delta = np.tile(np.array([0.0, -14.0]), (*weight.shape, 1))
    delta[:, ::4] = 1000.0
    weight[:, ::4] = 0.0
    w = np.eye(4)
    w[2, 3] = 1000.0
    k = np.diag([2000.0, 2000.0, 1.0])
    v = upper_basis.velocity(pts, np.zeros(3), w, k, delta, weight)
    assert v.shape == (2 * 67 + 1, 161, 3)
    np.testing.assert_allclose(v[55, 80], [0.0, -7.0, 0.0], atol=0.2)
    assert np.max(abs(v[:, :, 2])) < 1.0e-6
    assert not v[[0, -1]].any() and not v[:, [0, -1]].any()


@pytest.mark.parametrize("lifting", [False, True])
def test_fold_inverse_restores_measurable_detail_without_amplifying_noise(lifting):
    x = (np.arange(160) + 0.5) * np.pi / 160
    tone = np.cos(x * 29)
    noise = np.cos(x * 152)
    plate = np.tile(0.08 + 0.61 * tone + noise, (45, 1))
    result = upper_basis.resolve_folds(plate, lifting)
    assert np.allclose(np.mean(result, axis=1), 0.08)
    assert np.all(abs(result @ noise / 80) < 0.01)
    assert np.all((result @ tone / 80) > 0.82)
    assert np.all((result @ tone / 80) < 1.1)


def test_split_hold_rejects_disagreeing_contrast():
    x, y = np.meshgrid(np.arange(-25.0, 26.0), np.arange(-43.0, -11.0))
    points = np.stack([x, y, np.zeros_like(x)], 2)
    light = np.full((36, *x.shape), 5.23, "f")
    weight = np.ones_like(light)
    signal = np.sin(y * 0.9) * 0.14
    light[12:] += signal
    stable, rho = upper_basis.irradiance(points, light, weight, 12, 36, True)
    assert rho > 0.99 and abs(stable).max() > 0.03
    light[24:] -= signal * 2
    opposed, rho = upper_basis.irradiance(points, light, weight, 12, 36, True)
    assert rho < -0.99 and np.count_nonzero(opposed) == 0


def test_cheek_inversion_uses_metric_motion_and_excludes_the_globe():
    x, y = np.meshgrid(np.arange(-65, 66, 2), np.arange(-10, 45, 2))
    pts = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], 1)
    change = np.zeros((3, len(pts), 2))
    change[:, :, 0] = -np.sign(pts[:, 0]) * 3
    change[:, :, 1] = -2
    w = np.eye(4)
    w[2, 3] = 1000.0
    flow = upper_basis.velocity(
        pts, np.zeros(3), w, np.diag([2000.0, 2000.0, 1.0]), change, np.ones(change.shape[:2]), cheek=True
    )
    np.testing.assert_allclose(flow[110, 112], [-1.5, -1.0, 0.0], atol=0.06)
    np.testing.assert_allclose(flow[110, 48], [1.5, -1.0, 0.0], atol=0.06)
    assert not np.any(flow[:91]) and not np.any(flow[130:]) and not np.any(flow[:, 80])


def test_shadow_only_on_previously_exposed_skin_with_observations():
    x, y = np.meshgrid(np.arange(-44, 44, 0.5), np.arange(-35, 37, 0.5))
    pts = np.stack([x, y, x * 0], axis=2)
    weight = np.ones((40, *x.shape), "f")
    log = weight * np.log(195.0)
    log[15:] -= 0.34
    value = upper_cheek.shelf((pts, log, weight), 15, 40)
    assert value[146, 150] < -0.22
    assert abs(value[225, 150]) < 0.0001
    for gray, wt in [(log - 1.4, weight), (log, 0 * weight)]:
        assert not np.any(upper_cheek.shelf((pts, gray, wt), 15, 40))
        assert not np.any(upper_cheek.reflected((pts, gray, wt), 15, 40))


def test_independent_lid_motion_in_metric_units():
    eyes = np.array([[30.0, 0.0, 0.0], [-30.0, 0.0, 0.0]])
    x = np.linspace(-12.0, 12.0, 16)
    xyz = np.vstack(
        [eye + np.c_[x, np.full_like(x, y), np.zeros_like(x)] for eye in eyes for y in [-3.0, 6.0]]
    )
    uv = xyz[:, :2] * 2.0 + 360.0
    delta = np.zeros((96, len(uv), 2))
    delta[18:36, :, 1] = np.where(xyz[:, 1] < 0.0, -2.0, 1.0)
    delta[44:62, :, 1] = np.where(xyz[:, 1] < 0.0, 1.0, -2.0)
    pose = np.eye(4)
    pose[2, 3] = 1000.0
    k = np.diag([2000.0, 2000.0, 1.0])

    def measure():
        return upper_solve.lid_travel((xyz, uv, delta), eyes, pose, k, [18, 36], [44, 62])

    np.testing.assert_allclose(measure(), [[[-1.0, 0.5]] * 2, [[0.5, -1.0]] * 2])
    delta[18:36, :, 1] = 17.0
    with pytest.raises(ValueError, match="steady"):
        measure()


def test_sealed_fit_keeps_manifest_verification_and_source_untouched(tmp_path):
    source = tmp_path / "sealed"
    source.mkdir()
    links = tmp_path / "external"
    links.mkdir()
    checkpoint = source / "checkpoint.pt"
    checkpoint.write_bytes(b"synthetic")
    groups = links / "groups"
    groups.mkdir()
    np.savez(groups / "test.npz", ids=[1, 2])
    model = links / "gnm_head.npz"
    np.savez(model, value=[1.0, 2.0])
    record = {
        "asset_root": ".",
        "checkpoint": checkpoint.name,
        "gnm_model": str(model),
        "vertex_groups_dir": str(groups),
        "gnm_hash": file_sha256(model),
        "vertex_group_hashes": {"test.npz": file_sha256(groups / "test.npz")},
        "asset_hashes": {checkpoint.name: file_sha256(checkpoint)},
        "asset_roles": {"checkpoint": checkpoint.name},
        "capture_scene_sha256": "a" * 64,
    }
    manifest = source / "actor.json"
    manifest.write_text(json.dumps(record))
    config = AssetContext.from_json(manifest)
    dest = upper_solve.publish(config, manifest, tmp_path / "new", {"sample": np.array(1)}, {})
    ctx = AssetContext.from_json(dest)
    assert ctx.checkpoint.parent == dest.parent and ctx.capture_scene_sha256 == "a" * 64
    assert not config.calibration and not (source / "upper-motion.npz").exists()
    assert json.loads(manifest.read_text()) == record
    ctx.calibration["upper_motion"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        AssetContext.from_json(dest)
