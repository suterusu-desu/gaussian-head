"""Synthetic contracts for the neutral-relative registration and temporal calibration."""

from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_head.volumetric.train.registration_calibration import (
    centered_expressions, estimate_correction, merge_registration,
)


def test_identity_offset_cancels_per_take_without_suppressing_mouth_motion():
    sequence = SimpleNamespace(
        dyn_size=12,
        split=SimpleNamespace(segments=((0, 6), (6, 12))),
        raw={"e": np.zeros((12, 383), dtype="f")},
        ranges=((0, 6), (6, 12), (12, 14)),
        fits=[None, {"u": np.ones(385)}],
    )
    fitted = np.full((14, 383), 1.3, dtype="f")
    fitted[6:12] -= 2
    fitted[[5, 11], 234] += 1
    before = fitted.copy()
    result = centered_expressions(sequence, fitted)
    np.testing.assert_allclose(result[[0, 6], :350], 0, atol=1e-6)
    np.testing.assert_allclose(result[[5, 11], 234], 0.48, atol=1e-6)
    np.testing.assert_array_equal(result[:6, 350:], 0)
    np.testing.assert_array_equal(result[6:, 350:], fitted[6:, 350:])
    np.testing.assert_array_equal(result[12:, :350], 1)
    np.testing.assert_array_equal(fitted, before)


def test_correction_ignores_excluded_targets_and_keeps_source_events():
    x = np.zeros((10, 2))
    valid = np.arange(10) % 2 == 0
    delta = np.full((10, 2), 2.0)
    delta[~valid] = 1e6
    np.testing.assert_allclose(estimate_correction(delta, x, valid, 1, 2), 2)
    with pytest.raises(ValueError, match="calibration frame"):
        estimate_correction(delta, x, ~np.ones_like(valid), 1, 2)

    seq = SimpleNamespace(ranges=((0, 5), (5, 10)), check=~valid,
                          split=SimpleNamespace(segments=((0, 5), (5, 10))))
    ref = dict(e=np.zeros((10, 383)), g=np.zeros((10, 2)), W=np.tile(np.eye(4), (10, 1, 1)),
               K=np.tile(np.eye(3), (10, 1, 1)))
    ref["g"][3, 0] = 20
    photo = {k: v.copy() for k, v in ref.items()}
    photo["e"][:5, :200] += .4
    photo["e"][~valid] = 8
    photo["W"][:5, 0, 3] += 2
    calibrated = merge_registration(seq, photo, ref)
    np.testing.assert_allclose(calibrated["e"][:5, :200], .4)
    np.testing.assert_allclose(calibrated["e"][5:], 0)
    np.testing.assert_allclose(calibrated["g"], ref["g"])
    np.testing.assert_allclose(calibrated["W"][:5, 0, 3], 2)
    np.testing.assert_allclose(calibrated["W"][5:], ref["W"][5:])
