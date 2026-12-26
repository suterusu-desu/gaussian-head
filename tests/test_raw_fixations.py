"""Raw-only gaze calibration with variable hold timing."""

from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_head_actor.raw.fixations import fixations
from gaussian_head_actor.raw.upper import measured_follow


def sequence():
    p = np.zeros((55, 478, 2))
    p[:, [33, 133, 362, 263], 0] = [-100, -40, 40, 100]
    p[:, [468, 473], 0] = [-70, 70]
    p[:, [145, 374], 1] = 10
    p[:, [159, 386], 1] = -10
    p[6:18, [468, 473], 1] -= 9
    p[18:21, [159, 386], 1] = 10  # completely closed, with a bogus iris
    p[21:31, [468, 473], 1] += 7
    p[31:48, [468, 473], 0] -= 14
    p[48:, [468, 473], 0] += 14
    return p


def test_stable_regions_are_not_frame_presets_or_blinks():
    p = sequence()
    f = np.arange(len(p)) * 3
    a = fixations(p, f)
    assert [(s, t) for s, t, _ in a] == [(0, 15), (18, 51), (63, 90), (93, 141), (144, 162)]
    assert a[1][2][1] < -15 and a[2][2][1] > 12 and a[3][2][0] < -25 and a[4][2][0] > 25
    angle = np.linspace(-0.3, 0.4, len(p))
    c, s = np.cos(angle), np.sin(angle)
    rot = np.stack([c, s, -s, c], 1).reshape(-1, 2, 2)
    changed = (p @ rot) * np.linspace(0.75, 1.25, len(p))[:, None, None] + [290, 235]
    b = fixations(changed, f)
    np.testing.assert_allclose([z[2] for z in a], [z[2] for z in b])
    with pytest.raises(ValueError, match="Need a direct fixation"):
        fixations(np.repeat(p[:1], len(p), 0), f)
    with pytest.raises(ValueError, match="ordered"):
        fixations(p, f[::-1])


def test_follow_is_conditioned_on_gaze_and_excludes_checks_and_closure():
    g = np.repeat(np.array([[-40., 0], [35., 0], [0, -29.], [0., 24.]]), [10, 10, 7, 8], 0)
    n = len(g)
    skip = np.arange(n) % 8 == 3
    blink = np.zeros((n, 2), bool)
    blink[5, 1] = True

    def training(take):
        return np.flatnonzero(((np.arange(n) < 20) == (take == 5)) & ~skip)

    seq = SimpleNamespace(training=training, observed={"eye_closed": blink}, check=skip)
    e = np.zeros((n, 383))
    e[:, :2] = g / 40
    for a in (e, g):
        a[skip | blink.any(1)] = np.nan
    out = measured_follow(seq, e, g)
    assert out.shape == (6, 383) and np.isfinite(out).all()
    assert out[0, 1] < -0.64 and out[1, 1] > 0.54 and out[2, 0] < -0.90 and out[3, 0] > 0.79
    assert out[4, 0] < 0 and out[4, 1] > 0 and out[5, 0] > 0 and out[5, 1] > 0
    assert not out[:, 2:].any()
    blink[20:] = True
    with pytest.raises(ValueError, match="evidence"):
        measured_follow(seq, e, g)
