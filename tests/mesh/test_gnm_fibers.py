"""Synthetic native-pixel, attachment and collision tests. No actor files."""

import numpy as np
import pytest

pytest.importorskip("gaussian_hair")

from gaussian_head.mesh.fibers import (
    archive,
    contact_intervals,
    posed_points,
    retreat_lashes,
    spaced,
    trace_view,
)


def test_native_dark_ridge_lift_rejects_an_isolated_pore():
    class Visible:
        @staticmethod
        def exposed(points, direction):
            return np.ones(len(points), bool)

    image = np.full((80, 80, 3), 160, "u1")
    image[15:66, 39:42] = 45
    image[40, 60] = 45
    y, x = np.indices((80, 80), dtype="f4")
    reg = {
        "xy": np.dstack((x + 0.5, y + 0.5)),
        "confidence": np.ones((80, 80), "f4"),
        "W": np.eye(4),
        "K": np.array([[500, 0, 40.5], [0, 500, 40.5], [0, 0, 1]]),
    }
    xyz = np.array([[0, 0, 100], [4, 0, 100]])
    axes = np.stack([np.diag([1, -1, -1])] * 2)
    idx, _, _, direction, _, support, extent = trace_view(
        reg, image, xyz, axes, Visible()
    )
    np.testing.assert_array_equal(idx, [0, 1])
    np.testing.assert_allclose(abs(direction[0]), [0, 1, 0], atol=1e-5)
    assert support[0] > 0.9 and support[1] == 0
    assert extent[0] > extent[1]


def test_shared_root_and_lash_hinge_follow_both_lids_without_anterior_lift():
    roots = np.array(
        [[-10.0, 0, 0], [10.0, 0, 0], [-10.0, 8, 0], [10.0, 8, 0], [0.0, -10.0, 0]]
    )
    rest = (roots[:, None] + [[0, 0, 0], [0, 1, 0], [1, 0, 0]]).reshape(-1, 3)
    tri = np.arange(15).reshape(-1, 3)
    arc = np.array([[0.0, 0, 0], [0.1, -0.1, -1.5], [0.2, -0.35, -3.0]])
    data = {
        "points": roots[:, None] + arc,
        "bary": np.tile([1.0, 0, 0], (5, 1)),
        "host": np.arange(5),
        "group": np.array(["upper", "upper", "lower", "lower", "brow"]),
        "radii": np.tile([0.03, 0.016, 0.005], (5, 1)),
        "colors": np.full((5, 3), 0.015),
    }
    last = data["points"]
    for weight in (0, 0.25, 0.5, 0.75, 1):
        posed = rest.copy()
        posed[:6, 1] += 7.2 * weight
        posed[:6, 2] -= 0.5 * np.sin(np.pi * weight)
        points = posed_points(data, rest, posed, tri)
        np.testing.assert_allclose(points[:, 0], posed[::3], atol=1e-6)
        np.testing.assert_allclose(
            np.linalg.norm(np.diff(points, axis=1), axis=2),
            np.linalg.norm(np.diff(data["points"], axis=1), axis=2),
            atol=2e-6,
        )
        assert (points[:2, -1, 2] >= data["points"][:2, -1, 2] - 1e-6).all()
        assert (points[:2, -1, 1] >= last[:2, -1, 1] - 1e-6).all()
        last = points
    out = archive(data, last, np.array([True, True, False, False, True]))
    np.testing.assert_array_equal(out["offsets"], [0, 3, 6, 9])
    np.testing.assert_array_equal(out["host"], [0, 1, 4])
    assert out["points"].shape == (9, 3) and out["radii"].shape == (9,)
    with pytest.raises(ValueError, match="registered"):
        posed_points(data, rest, posed[:8], tri)


def test_contact_intervals_catch_returns_inside_follicle_and_buried_tips():
    class Probe:
        @staticmethod
        def seat_contacts(v, t, e, r, *, intervals):
            # Five two-segment strands: clear, lifted, re-entering, buried,
            # and a second contact occurring inside a single edge.
            stops = np.array([0.5, -1, -1, -1, 0.25, 0.1, 1, 1, 0.5, -1])
            again = np.arange(10) == 8
            return stops >= 0, again, np.column_stack((stops, np.where(again, 0.6, -1)))

        @staticmethod
        def query(v, t, p, r, *, seated):
            assert seated is False and len(t) == 1
            return np.zeros((len(p), 2), bool)

    points = np.zeros((5, 3, 3))
    points[:, :, 0] = np.arange(3) * 0.0001
    result = contact_intervals(
        Probe(),
        None,
        np.array([[0, 1, 2], [3, 4, 5]]),
        np.array([False, True]),
        points,
        np.full((5, 3), 0.000025),
    )
    assert result["shaft_returns"] == 2
    assert result["detached"] == 1
    assert result["buried"] == 1
    assert result["max_seat_mm"] == pytest.approx(0.2)


def test_shared_multiview_duplicate_keeps_stronger_source():
    points = np.array([[1, 0, 0], [1.1, 0, 0], [2.0, 0, 0]])
    np.testing.assert_array_equal(
        spaced(points, np.array([0.55, 0.77, 0.22]), 0.3), [False, True, True]
    )


def test_dense_brow_roots_share_shorter_exclusion_radius_than_wisps():
    points = np.array([[1, 0, 0], [1.4, 0, 0], [2.0, 0, 0], [2.4, 0, 0]])
    priority = np.array([0.99, 0.92, 0.75, 0.61])
    gaps = np.array([0.33, 0.33, 0.52, 0.52])
    np.testing.assert_array_equal(
        spaced(points, priority, gaps), [True, True, True, False]
    )


def test_profile_hinge_carries_both_lash_fans_through_late_lid_roll():
    groups = np.array(["upper", "lower", "brow"])
    rest = np.array([[[0.0, 0, 0], [0.2, 1.0, -1.0], [0.4, 1.7, -2.0]]] * 3)
    samples = {
        "neutral": rest.copy(),
        "blink75": rest + [0, 1.0, 0.4],
        "blink": rest + [0, 2.0, -0.2],
    }
    before = {k: v.copy() for k, v in samples.items()}
    retreat_lashes(samples, groups)
    for name, q in samples.items():
        np.testing.assert_array_equal(q[-1], before[name][-1])
        np.testing.assert_array_equal(q[:, 0], before[name][:, 0])
        np.testing.assert_allclose(
            np.linalg.norm(np.diff(q, axis=1), axis=2),
            np.linalg.norm(np.diff(rest, axis=1), axis=2),
        )
    np.testing.assert_array_equal(samples["blink75"], before["blink75"])
    assert (samples["blink75"][:2, -1, 2] < samples["blink"][:2, -1, 2]).all()
    samples["blink"] = rest - [0.0, 0.0, 6.0]
    with pytest.raises(ValueError, match="cannot reach"):
        retreat_lashes(samples, groups)
