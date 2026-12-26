"""Synthetic spatial checks on a short groom and simple image features."""

import numpy as np
import pytest

pytest.importorskip("gaussian_hair")

from gaussian_head.mesh.fiber_finish import (
    arc_length,
    brow_axis,
    brows,
    fan_lashes,
    feather,
    fine_shafts,
    read_control,
    trim_chin,
    whiskers,
)
from gaussian_head.mesh.fibers import retreat_lashes


def test_curved_brow_follows_ridge_and_discards_unconnected_dark_feature():
    x, y = np.meshgrid(np.arange(7, 45, 0.45), np.arange(-15, -5, 0.45))
    x = np.r_[x.ravel(), -x.ravel(), 20.0]
    y = np.r_[y.ravel(), y.ravel(), -5.0]
    arc = -10.0 - 0.06 * (abs(x) - 15.0)
    count = len(x)
    target = abs(y - arc) < 1.4
    target[-1] = True
    rgb = np.where(target, 40.0, 229.0)[:, None] * np.ones((1, 3))
    p = np.column_stack((x, y, np.full(count, -90.0)))
    samples = (
        p,
        np.arange(count),
        np.tile([0.3, 0.3, 0.4], (count, 1)),
        np.tile([0.0, 0.0, -1.0], (count, 1)),
        np.ones(count),
        rgb,
        np.tile([1.0, 0.0, 0.0], (count, 1)),
        np.ones(count),
        target.astype(float),
        np.ones(count),
    )
    groom = brows(samples, 0, np.random.default_rng(1))
    assert count - 1 not in groom["host"]
    assert np.all(target[groom["host"]])
    path = groom["points"]
    assert len(path) > 100
    assert np.all((path[:, -1, 0] - path[:, 0, 0]) * path[:, 0, 0] > 0)
    assert np.all(path[:, 1, 2] < path[:, 0, 2])
    assert np.all(np.diff(groom["radii"], axis=1) < 0)
    with pytest.raises(ValueError, match="evidence"):
        brow_axis(x, y, np.zeros(count))


def test_fine_shafts_respect_roots_lower_lashes_and_contrast():
    points = np.arange(105.0).reshape(5, 7, 3)
    data = {
        "group": np.array(["upper", "lower", "brow", "stubble", "stubble"]),
        "points": points.copy(),
        "radii": np.ones((5, 7)),
        "support": np.array([0.1, 0.3, 0.9, 0.1, 0.97]),
    }
    fine_shafts(data)
    np.testing.assert_array_equal(data["points"][:, 0], points[:, 0])
    np.testing.assert_array_equal(data["points"][:3], points[:3])
    np.testing.assert_array_equal(data["radii"][1:3], 1)
    assert data["radii"][0, 0] > data["radii"][0, 6] > 0
    lengths = arc_length(data["points"])
    assert 0 < lengths[3] < lengths[4] < lengths[0]
    assert np.all((data["radii"][3] < data["radii"][4]) & (data["radii"][3] > 0))


def test_chin_trims_only_visible_weak_stubble_and_preserves_real_spots():
    class Scene:
        @staticmethod
        def exposed(xyz, toward):
            return xyz[:, 0] < 2

    y, x = np.indices((160, 160), dtype="f")
    reg = {
        "xy": np.dstack((x + 0.5, y + 0.5)),
        "W": np.eye(4),
        "K": np.array([[1000, 0, 80.5], [0, 1000, 10.5], [0, 0, 1]]),
        "confidence": np.ones_like(x),
    }
    image = np.full((160, 160, 3), 167, "u1")
    image[110, 80] = 93
    points = np.zeros((7, 7, 3))
    points[:, :, 2] = 100
    points[:, :, 1] = 10
    points[:, :, 0] = np.array([0, 0.2, 1, 1.1, 2, 2.1, 0.2])[:, None]
    data = {
        "points": points,
        "group": np.array(["stubble"] * 6 + ["upper"]),
        "support": np.zeros(7),
        "host": np.arange(7),
        "radii": np.ones((7, 7)),
    }
    cut = trim_chin(data, 0, 0, 20, reg, image, Scene())
    np.testing.assert_array_equal(cut["host"], [0, 2, 4, 5, 6])
    np.testing.assert_array_equal(cut["radii"][[0, 2, 3, 4]], 1)
    np.testing.assert_allclose(cut["radii"][1], 0.65)
    with pytest.raises(ValueError, match="mouth width"):
        trim_chin(data, 0, 0, 0, reg, image, Scene())


def test_clipped_stubble_support_from_spot_avoids_uniform_skin_and_philtrum():
    xx = np.arange(-20, 21, 2.0)
    p = np.column_stack((xx, np.full(len(xx), 1.0), np.full(len(xx), 100.0)))
    img = np.full((80, 80, 3), 160, "u1")
    img[41, 40 + xx[::2].astype(int)] = 70
    y, x = np.indices((80, 80), dtype="f")
    reg = {
        "xy": np.dstack((x + 0.5, y + 0.5)),
        "W": np.eye(4),
        "K": np.array([[100, 0, 40.5], [0, 100, 40.5], [0, 0, 1]]),
    }
    rgb = img[41, 40 + xx.astype(int)].astype(float)
    n = len(p)
    samples = (
        p,
        np.arange(n),
        np.tile([0.3, 0.3, 0.4], (n, 1)),
        np.tile([0.0, 0.0, -1.0], (n, 1)),
        np.ones(n),
        rgb,
        np.tile([0.0, 1.0, 0.0], (n, 1)),
        np.ones(n),
        np.zeros(n),
        np.full(n, 0.22),
    )
    beard = whiskers(samples, 0, 12.0, reg, img, np.random.default_rng(0))
    with pytest.raises(ValueError, match="support"):
        whiskers(samples, 0, 12.0, reg, np.zeros_like(img), np.random.default_rng(0))
    chosen = beard["host"]
    assert len(chosen) >= 4
    assert np.all(xx[chosen] != 0)
    assert (chosen % 2 == 0).all()
    np.testing.assert_allclose(beard["radii"][:, -1] / beard["radii"][:, 0], 0.65)


def test_lash_variation_preserves_roots_and_seeded_reproducibility():
    roots = np.tile(np.linspace(-3.0, 3.0, 10), 2)
    p = np.zeros((20, 7, 3))
    p[:, :, 0] = roots[:, None]
    p[:, :, 2] = -np.linspace(0, 4, 7)
    baseline = {
        "points": p,
        "group": np.repeat(["upper", "lower"], 10),
        "radii": np.full((20, 7), 0.04),
        "colors": np.full((20, 3), 0.004),
    }
    sets = []
    for _ in range(2):
        data = {k: x.copy() for k, x in baseline.items()}
        fan_lashes(data, 0, np.random.default_rng(12))
        np.testing.assert_array_equal(p[:, 0], data["points"][:, 0])
        assert np.all(data["points"][:, -1, 2] < 0)
        assert np.std(arc_length(data["points"])) > 0.15
        sets.append(data)
    baseline["group"][:] = "upper"
    with pytest.raises(ValueError, match="bank"):
        fan_lashes(baseline, 0, np.random.default_rng(12))
    for key in baseline:
        np.testing.assert_array_equal(sets[0][key], sets[1][key])


def test_control_reseats_after_small_host_change_and_rejects_wrong_mesh(tmp_path):
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    tri = np.array([[0, 1, 2]])
    p = np.zeros((7, 3))
    p[:, 0] = 0.5
    p[:, 2] = np.linspace(0, 1, 7)
    src = tmp_path / "control.npz"
    np.savez(
        src,
        group=["upper"],
        host=[0],
        bary=[[0.5, 0.5, 0]],
        points=p,
        colors=[[0.01, 0.01, 0.01]],
        offsets=[0, 7],
        source=[0],
        support=[1.0],
        ridge_extent_mm=[1.0],
        radii=np.full(7, 0.04),
    )
    data = read_control(src, vertices + 0.1, tri)
    np.testing.assert_allclose(data["points"][0], p + 0.1)
    with pytest.raises(ValueError, match="registered"):
        read_control(src, vertices + 2, tri)
    with np.load(src) as stored:
        corrupt = dict(stored)
    corrupt["colors"][0, 0] = np.nan
    np.savez(src, **corrupt)
    with pytest.raises(ValueError, match="attachments"):
        read_control(src, vertices, tri)


def test_feather_preserves_lash_fans_and_uses_local_whisker_support():
    x = np.arange(-18, 19, 0.12)
    roots = np.column_stack((x, np.full(len(x), -7.0), np.full(len(x), 100.0)))
    roots = np.vstack(([[0, -16, 100], [0, -11, 100], [0, -4, 100]], roots))
    n = len(roots)
    v = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    p = roots[:, None] + np.linspace(0, 1, 7)[None, :, None] * np.array(
        [1.0, 0.0, -0.2]
    )
    data = {
        "points": p.copy(),
        "group": np.array(["brow", "brow", "upper"] + ["stubble"] * (n - 3)),
        "host": np.zeros(n, int),
        "colors": np.full((n, 3), 0.01),
        "radii": np.full((n, 7), 0.04),
        "support": np.where(roots[:, 0] > 0, 1.0, 0.1),
    }
    y, x = np.indices((80, 80), dtype="f")
    reg = {
        "xy": np.dstack((x + 0.5, y + 0.5)),
        "W": np.eye(4),
        "K": np.array([[100, 0, 40.5], [0, 100, 40.5], [0, 0, 1]]),
    }
    result = feather(
        data,
        v,
        np.array([[0, 1, 2]]),
        0.0,
        5.0,
        np.random.default_rng(5),
        reg,
        np.full((80, 80, 3), 180, "u1"),
    )
    # Existing roots stay anchored even when some clipped hairs drop out.
    np.testing.assert_array_equal(result["points"][2], p[2])
    np.testing.assert_array_equal(result["radii"][2], np.full(7, 0.04))
    np.testing.assert_array_equal(result["points"][:3, 0], p[:3, 0])
    assert result["radii"][0, 0] < result["radii"][1, 0]
    assert 3 < len(result["points"]) < n
    x = result["points"][:, 0, 0]
    assert np.isin(x, roots[:, 0]).all()
    assert np.mean(result["radii"][x > 8]) > np.mean(result["radii"][x < -8])


def test_combined_blinks_compare_against_matching_open_and_neutral():
    groups = np.array(["upper", "lower", "brow"])
    neutral = np.array([[[0.0, 0.0, 0.0], [0.0, 1.0, -1.0], [0.0, 2.0, -2.0]]] * 3)
    samples = {
        "neutral": neutral.copy(),
        "blink": neutral + [0.0, 0.0, 1.15],
        "gaze": neutral + [0.0, 0.0, 0.30],
        "gaze_blink": neutral + [0.0, 3.0, -0.25],
        "tongue_out": neutral + [0.0, 0.0, -0.15],
        "tongue_blink": neutral + [0.0, 3.0, -0.25],
    }
    original = {k: x.copy() for k, x in samples.items()}
    retreat_lashes(samples, groups)
    for name in ["neutral", "gaze", "tongue_out", "blink"]:
        np.testing.assert_array_equal(samples[name], original[name])
    for closed, opened in [("gaze_blink", "gaze"), ("tongue_blink", "tongue_out")]:
        p = samples[closed]
        np.testing.assert_array_equal(p[-1], original[closed][-1])
        np.testing.assert_array_equal(p[:, 0], original[closed][:, 0])
        np.testing.assert_allclose(arc_length(p), arc_length(original[closed]))
        expected = np.maximum(samples[opened][:2, -1, 2], neutral[:2, -1, 2]) + 0.002
        np.testing.assert_allclose(p[:2, -1, 2], expected)


def test_two_depth_axes_correct_missed_tip_lift_in_sweeps_and_combined_blinks():
    groups = np.array(["upper", "lower", "brow"])
    ref = np.array([[[0.0, 0.0, 0.0], [0.1, 0.5, -1.3], [0.9, 2.0, -3.0]]] * 3)
    axes = np.array([[0.0, 0.0, 1.0], [0.04, -0.14, np.sqrt(1 - 0.04**2 - 0.14**2)]])
    # First bank moves back in camera coordinates but advances in the
    # tilted skull frame. Second bank has the opposite failure.
    delta = np.array([[0.0, 2.0, 0.07], [0.0, -2.0, -0.06], [0.0, 0.0, 0.0]])[
        :, None, :
    ]
    assert (delta[0, 0] @ axes[0]) > 0 > (delta[0, 0] @ axes[1])
    assert (delta[1, 0] @ axes[0]) < 0 < (delta[1, 0] @ axes[1])
    samples = {
        "neutral": ref.copy(),
        "blink25": ref + delta,
        "blink": ref + 1.8 * delta,
        "gaze": ref + [0, 1.0, 0.10],
        "gaze_blink": ref + delta,
        "tongue_out": ref + [0, -1.0, -0.06],
        "tongue_blink": ref + delta,
    }
    old = {k: v.copy() for k, v in samples.items()}
    retreat_lashes(samples, groups, cranial=axes[1])
    for tag in ("neutral", "gaze", "tongue_out"):
        np.testing.assert_array_equal(samples[tag], old[tag])
    for pose, control in (
        ("blink25", "neutral"),
        ("blink", "blink25"),
        ("gaze_blink", "gaze"),
        ("tongue_blink", "tongue_out"),
    ):
        p = samples[pose]
        np.testing.assert_array_equal(p[:, 0], old[pose][:, 0])
        np.testing.assert_array_equal(p[2], old[pose][2])
        np.testing.assert_array_equal(p[..., 0], old[pose][..., 0])
        np.testing.assert_allclose(arc_length(p), arc_length(old[pose]))
        limits = np.maximum(samples[control][:2, -1] @ axes.T, ref[:2, -1] @ axes.T)
        gain = p[:2, -1] @ axes.T - limits
        assert np.all(gain >= 0.002 - 1e-10)
        np.testing.assert_allclose(gain.min(1), 0.002, atol=1e-10)
    with pytest.raises(ValueError, match="cranial"):
        retreat_lashes(samples, groups, cranial=np.array([0.0, 1.0, 0.0]))


def test_cranial_pitch_is_rechecked_at_float32_capture_scale():
    groups = np.array(["upper", "lower"])
    root = np.array([[[20.0, 3.0, -91.5]], [[21.0, 11.0, -89.2]]], dtype="f4")
    neutral = root + np.array(
        [[[0.0, 0.0, 0.0], [0.3, 0.8, -2.6], [1.4, 1.65, -4.7]]], dtype="f4"
    )
    closed = neutral + np.array([[[0, 5, 0.02]], [[0, -0.9, -0.08]]], dtype="f4")
    before = closed.copy()
    axis = np.array([0.0213, -0.06155, 0.99788])
    axis /= np.linalg.norm(axis)
    retreat_lashes({"neutral": neutral, "blink": closed}, groups, cranial=axis)
    np.testing.assert_array_equal(closed[:, 0], before[:, 0])
    movement = closed[:, -1] - neutral[:, -1]
    assert np.min(movement[:, 2]) > 0.00199
    assert np.min(movement @ axis) > 0.00199
    np.testing.assert_allclose(arc_length(closed), arc_length(before), atol=2e-5)


def test_curved_lash_retreats_at_every_station_even_when_both_endpoints_pass():
    axis = np.array([0, -0.06, np.sqrt(1 - 0.06**2)])
    groups = np.array(["upper", "lower", "brow"])
    ref = np.zeros((3, 7, 3), "f4")
    ref[..., 1] = [0, 0.5, 1.1, 1.5, 1.9, 2.0, 1.6]
    ref[..., 2] = -np.linspace(0, 3, 7)
    closed = ref.copy()
    y, z = ref[0, :, 1], ref[0, :, 2]
    c, s = np.cos(-0.08), np.sin(-0.08)
    closed[0, :, 1] = y * c - z * s + 1.6
    closed[0, :, 2] = z * c + y * s + 0.22
    closed[1, :, 2] += 0.2
    dz = (closed[0] - ref[0]) @ axis
    assert dz[0] > 0 and dz[-1] > 0.002 and dz[5] < 0
    assert (closed[0, :, 2] > ref[0, :, 2]).all()
    samples = {
        "neutral": ref - np.array([0, 0, 0.3], "f4"),
        "blink25": ref.copy(),
        "blink50": closed.copy(),
        "gaze": ref.copy(),
        "gaze_blink": closed.copy(),
    }
    original = {k: v.copy() for k, v in samples.items()}
    retreat_lashes(samples, groups, cranial=axis)
    for key, value in samples.items():
        np.testing.assert_array_equal(value, original[key])
    retreat_lashes(samples, groups, cranial=axis, all_stations=True)
    for key in ("neutral", "blink25", "gaze"):
        np.testing.assert_array_equal(samples[key], original[key])
    for key in ("blink50", "gaze_blink"):
        p = samples[key]
        np.testing.assert_array_equal(p[:, 0], closed[:, 0])
        np.testing.assert_array_equal(p[1:], closed[1:])
        np.testing.assert_array_equal(p[..., 0], closed[..., 0])
        assert np.all(p[:2, :, 2] > ref[:2, :, 2])
        assert np.all((p[:2] - ref[:2]) @ axis > 0)

        def chords(q):
            return np.linalg.norm(q[:, None] - q[None], axis=-1)

        np.testing.assert_allclose(chords(p[0]), chords(closed[0]), atol=1e-6)
    with pytest.raises(ValueError, match="Attached root"):
        retreat_lashes(
            {"neutral": ref, "blink": ref.copy()},
            groups,
            cranial=axis,
            all_stations=True,
        )
