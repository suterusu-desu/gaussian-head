# SPDX-License-Identifier: MIT
"""Synthetic lip tracks and bank tests, independent of private scans."""

import numpy as np
import pytest

from gaussian_head.mesh.vermilion import closure_weight, correct, fit_track, profile


def test_multiview_track_ignores_outlier_and_rejects_weak_input():
    t = np.linspace(-4, 4, 161)
    x = np.linspace(-21, 22, 216)
    y = -0.85 * np.exp(-(((abs(x) - 7) / 3.5) ** 2))
    signal = 1.0 - 0.8 * np.exp(-(((t[:, None] - y) / 0.42) ** 2))
    scans = np.repeat(signal[None], 6, axis=0)
    scans[1] = np.roll(signal, 32, axis=0)
    confidence = np.ones_like(scans[:3])
    confidence[1] = 0.0
    fitted, raw = fit_track(scans, confidence, t)
    assert np.isnan(raw[2]).all()
    assert np.max(np.abs(fitted - y)) < 0.11
    with pytest.raises(ValueError, match="Insufficient"):
        fit_track(scans, confidence * 0, t)
    with pytest.raises(ValueError, match="Insufficient"):
        fit_track(np.ones_like(scans), confidence, t)


def test_pairing_orders_curves_and_releases_open_poses():
    p = np.array([[1, 1, 0], [-1, -1, 0], [-1, 0, 4], [1, 2, 4]], float)
    q, gap = profile(p, (np.array([0, 1]), np.array([2, 3])), np.array([-1.0, 0, 1]))
    np.testing.assert_allclose(q[:, 1:], [[-0.5, 2], [0.5, 2], [1.5, 2]])
    assert closure_weight(gap * 0.05) == 1.0
    assert 0 < closure_weight(gap) < 1
    assert closure_weight(gap * 3) == 0.0
    with pytest.raises(ValueError):
        closure_weight(np.array([np.nan]))


def test_banks_slide_past_each_other_in_projection_without_welding():
    p = np.array(
        [[7, -0.04, -2], [7, 0.04, 0], [7, 0, 1], [8, 0, 0], [7, 7, 0], [40, 0, 0]]
    )
    local = np.column_stack([p[:, 0], np.zeros((len(p), 2))])
    skin = np.arange(len(p)) != 3
    x = np.array([-20, 0, 7, 20], float)
    curve = np.array([0.15, 0.1, -0.85, 0.15])
    result = correct(p, skin, local, x, curve, 1.0)
    assert result[0, 1] > result[1, 1] > result[2, 1]
    np.testing.assert_array_equal(result[3:], p[3:])
    np.testing.assert_array_equal(result[:, 0], p[:, 0])
    np.testing.assert_array_equal(correct(p, skin, local, x, curve, 0.0), p)
    with pytest.raises(ValueError):
        correct(p, skin, local, x, curve, 2.0)


def test_closed_profile_changes_fold_direction_when_lower_bank_leads():
    from gaussian_head.mesh.vermilion import lower_lead

    x = np.linspace(-15, 15, 9)
    pair = (np.arange(len(x)), np.arange(len(x), len(x) * 2))
    p = np.column_stack(
        [
            np.tile(x, 2),
            np.repeat([-0.04, 0.04], len(x)),
            np.repeat([0.5, -0.5], len(x)),
        ]
    )
    assert lower_lead(p, pair) == 0.0
    p[:, 2] *= 2.0
    assert lower_lead(p, pair) == 1.0
    q = correct(
        p, np.ones(len(p), bool), np.zeros_like(p), x, np.zeros_like(x), 1.0, 1.0
    )
    assert np.all(q[pair[0], 1] > q[pair[1], 1])
    assert np.all(q[pair[0], 2] > q[pair[1], 2])
