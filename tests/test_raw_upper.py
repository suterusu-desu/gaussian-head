from types import SimpleNamespace

import numpy as np

from gaussian_head.raw.upper import cranial_weights, witnesses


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
    cap = SimpleNamespace(sequence=seq, e=rng.normal(size=(n, 383)).astype("f"), g=np.zeros((n, 2)))
    data = witnesses(cap)
    assert data["fiber_metric"].shape == (2, 100, 100)
    assert data["canthus_poses"].shape == (6, 385)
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
