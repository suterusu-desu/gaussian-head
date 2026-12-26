from types import SimpleNamespace

import numpy as np

from gaussian_head_actor.raw.upper import cranial_weights, witnesses


def test_witnesses_ignore_excluded_frames_and_variable_hold_counts():
    ranges = [
        (0, 192),
        (192, 432),
        (432, 672),
        (672, 912),
        (912, 1152),
        (1152, 1229),
        (1229, 1285),
        (1285, 1349),
        (1349, 1391),
    ]
    n = ranges[-1][1]
    skip = np.arange(n) % 8 == 3
    seq = SimpleNamespace(ranges=ranges, check=skip, observed={"eye_closed": np.zeros((n, 2), bool)})
    rng = np.random.default_rng(19)
    cap = SimpleNamespace(sequence=seq, e=rng.normal(size=(n, 383)).astype("f"), g=rng.normal(size=(n, 2)))
    data = witnesses(cap)
    assert data["fiber_metric"].shape == (2, 100, 100)
    assert data["canthus_poses"].shape == (8, 385)

    def donor(take, start, stop):
        lo, hi = ranges[take - 1]
        ids = np.arange(lo + start, min(lo + stop, hi))
        ids = ids[~skip[ids]]
        e = cap.e[ids]
        weights = 1 / (0.75 + np.linalg.norm(e - np.median(e, axis=0), axis=1))
        return np.average(np.column_stack((e, cap.g[ids])), axis=0, weights=weights)

    expected = [
        donor(1, 96, 113), donor(7, 0, 1000), donor(2, 79, 84), donor(2, 66, 74), donor(3, 177, 189),
        0.76 * donor(2, 178, 185) + 0.24 * donor(4, 190, 195), donor(4, 95, 110), donor(3, 108, 125),
    ]
    np.testing.assert_array_equal(data["canthus_poses"], np.asarray(expected, dtype="f"))
    assert not data["gaze_follow"][:, 200:].any()
    cap.e[skip] = np.nan
    cap.g[skip] = np.nan
    again = witnesses(cap)
    for key in data:
        np.testing.assert_array_equal(data[key], again[key])


def test_dark_fringe_acts_across_binding_boundary():
    points = np.array([[0, -34, -90], [0, -35, -90], [0, -22, -90], [0, -24, -90], [54, -8, -35]], "f")
    colors = np.repeat(np.asarray([0.27, 0.14, 0.63, 0.59, 0.34])[:, None], 3, axis=1)
    result = cranial_weights(points, colors, np.array([True, False, True, True, True]), 0)
    assert np.array_equal(result["lock_indices"], [0, 4])
    assert np.all((result["lock_mix"] > 0) & (result["lock_mix"] <= 1))
