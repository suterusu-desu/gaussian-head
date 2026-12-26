"""Anatomical sampling and photograph-based oral radiance."""

from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_head_actor.raw.field_mouth import lip_color, mouth_color, mouth_samples


def _rig():
    # A shared lip/sock edge, one remote skin triangle and five inner surfaces.
    v = [[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 1]]
    f = [[0, 1, 2], [0, 1, 3]]
    for j in range(6):
        a = len(v)
        x = 15.0 + 4.0 * j
        v.extend([[x, 0.0, 0.0], [x + 2.0, 0.0, 0.0], [x, 1.0, 0.0]])
        f.append([a, a + 1, a + 2])
    f = np.array(f)
    g = {
        key: np.zeros(len(v), bool)
        for key in (
            "skin_exterior",
            "mouth_sock",
            "upper_teeth_and_gums",
            "lower_teeth_and_gums",
            "teeth",
            "tongue",
        )
    }
    g["skin_exterior"][f[[0, 2]]] = True
    g["mouth_sock"][3] = True
    g["upper_teeth_and_gums"][f[3:5]] = True
    g["lower_teeth_and_gums"][f[5:7]] = True
    g["teeth"][f[[3, 5], :2]] = True
    g["teeth"][f[[4, 6], 0]] = True
    g["tongue"][f[7]] = True
    return SimpleNamespace(V_rest_np=np.array(v, "f"), F_np=f, G=g)


def test_exterior_bank_and_dental_materials_cross_both_arch_regions():
    rig = _rig()
    roll, interior = mouth_samples(rig, np.random.default_rng(2))
    for row, expected, tag, radius, opacity in zip(
        [roll, *interior],
        [{0}, {1}, {3, 5}, {4, 6}, {7}],
        [2, 5, 6, 7, 8],
        [0.29, 0.71, 0.44, 0.65, 0.58],
        [0.22, 0.69, 0.88, 0.84, 0.90],
        strict=True,
    ):
        face, bary, kind, s, o = row
        assert set(face) == expected and (kind == tag).all()
        np.testing.assert_allclose(bary.sum(axis=1), 1.0, atol=2.0e-7)
        np.testing.assert_allclose(s, radius)
        np.testing.assert_allclose(o, opacity)
        assert (bary >= 0).all()
    rig.G["mouth_sock"][:] = False
    with pytest.raises(ValueError, match="vermilion"):
        mouth_samples(rig, np.random.default_rng(2))


def test_hidden_arch_is_attenuated_without_mixing_in_gum_or_lip_color():
    kind = np.repeat([5, 6, 7, 8], 2)
    x = np.zeros((8, 3), "f")
    x[:, 2] = np.tile([-94.0, -48.0], 4)
    measured = np.array([[0.09, 0.04, 0.03], [0.78, 0.75, 0.63], [0.54, 0.23, 0.29], [0.61, 0.32, 0.33]], "f")
    obs = np.full((2, 8, 3), np.nan, "f")
    obs[:, ::2] = measured
    out = mouth_color(x, kind, obs)
    np.testing.assert_allclose(out[::2], measured)
    np.testing.assert_allclose(out[3:7:2], measured[1:3] * 0.1)
    assert 0.0 < out[-1, 0] < 0.01
    obs[:, 2:4] = np.nan
    with pytest.raises(ValueError, match="Missing measured"):
        mouth_color(x, kind, obs)


def test_original_rim_distances_select_corrected_exterior_faces():
    rig = _rig()
    shell = rig.V_rest_np.copy()
    shell[1, 0] = 15.0
    roll, _ = mouth_samples(rig, np.random.default_rng(3), shell=shell)
    assert set(roll[0]) == {0, 2}
    assert len(roll[0]) in (22, 23, 24)
    with pytest.raises(ValueError, match="lip shell"):
        mouth_samples(rig, np.random.default_rng(3), shell=shell[:3])


def test_lip_uses_observed_neutral_views_and_excludes_regression_frames():
    W = np.tile(np.eye(4, dtype="f"), (32, 1, 1))
    W[:-1, 2, 2] = 0.9
    K = np.eye(3, dtype="f")
    rgb = np.tile(np.array([164, 80, 56], "u1"), (32, 4, 4, 1))
    rgb[31] = 255
    color = lip_color(np.array([[1.0, 1.0, 1.0], [9.0, 9.0, 1.0]], "f"), W, K, rgb)
    np.testing.assert_allclose(color, np.tile(rgb[0, 0, 0] / 255.0, (2, 1)), atol=1e-6)
