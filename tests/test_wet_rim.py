import numpy as np
import pytest

from gaussian_head_actor.raw.wet_rim import lip_samples, margins, visible


def test_folded_corner_does_not_interleave_hidden_mucosa():
    x = np.array([9, 4, 12, 20, 27, 35, 42, 41])
    y = np.array([101, 25, 23, 23, 23, 23, 25, 99])
    p = np.column_stack([x, y])
    np.testing.assert_array_equal(visible(p, np.ones(len(p))), p[1:-1])
    assert visible(p, np.full(len(p), 25.0)) is None


def test_inner_rim_contract_is_topological():
    pytest.importorskip("torch")
    from gaussian_head_actor.volumetric.base_rig import STICKY_LOWER_LIP_GRID, STICKY_UPPER_LIP_GRID

    top = np.array(STICKY_UPPER_LIP_GRID).reshape(5, 19)[2, 1::2]
    bottom = np.array(STICKY_LOWER_LIP_GRID).reshape(5, 19)[2, ::-2]
    lm = np.concatenate([top[::-1], bottom, [-2]])
    u, l = lip_samples(lm)
    np.testing.assert_array_equal(lm[u], top)
    np.testing.assert_array_equal(lm[l], bottom)


def test_enamel_to_lip_transition_and_non_measurements():
    rgb = np.full((112, 112, 3), [151, 69, 77], dtype=np.uint8)
    rgb[26:77] = [201, 188, 167]
    rgb[26:28] = [91, 52, 43]
    x = np.linspace(10, 98, 9)
    arc = np.column_stack([x, np.full_like(x, 28)])
    lower = arc + [0, 47]
    xy = np.concatenate([arc, lower])
    indices = np.arange(18).reshape(2, 9)
    sd = np.full(len(xy), 1.2)
    found = margins(rgb, xy, sd, indices, 1.0)
    assert found.shape == (2, 25, 2)
    np.testing.assert_array_equal(found[0, :, 0], found[1, :, 0])
    assert np.max(abs(found[0, :, 1] - 26)) < 2.0
    assert np.max(abs(found[1, :, 1] - 77)) < 2.0
    assert margins(rgb, np.tile(arc, (2, 1)), sd, indices, 1.0) is None
    assert margins(rgb, xy, sd * 20, indices, 1.0) is None
    assert margins(rgb, xy + [-50, 0], sd, indices, 1.0) is None
