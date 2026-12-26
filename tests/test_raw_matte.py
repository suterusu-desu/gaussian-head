"""Synthetic coverage fixtures, including closed and edge-connected negative space."""

import numpy as np

from gaussian_head_actor.raw.prepare import BACKGROUND, matte


def test_filled_head_preserves_forelock_pocket_sheen_and_enamel():
    rgb = np.full((180, 180, 3), 210, np.uint8)
    rgb[14:165, 24:156] = [178, 116, 90]
    rgb[14:78, 24:156] = [21, 19, 22]
    rgb[37:47, 69:115] = [85, 86, 92]
    rgb[67:105, 40:52] = [25, 25, 25]
    rgb[75:98, 52:81] = [94, 93, 89]
    rgb[117:142, 76:149] = [40, 15, 18]
    rgb[119:134, 81:146] = [210, 210, 210]
    expected = rgb.copy()
    result = matte(rgb)
    np.testing.assert_array_equal(rgb, expected)
    np.testing.assert_array_equal(result[30:149, 39:149], expected[30:149, 39:149])
    np.testing.assert_array_equal(result[1, 90], BACKGROUND)


def test_exterior_rim_unmixes_skin_and_respects_the_bottom_crop():
    rgb = np.full((144, 144, 3), 210, np.uint8)
    skin = np.array([130, 86, 62], np.uint8)
    rgb[16:139, 20:124] = skin
    rgb[139, 20:124] = (skin.astype(float) + 210) / 2
    # Simulate color bleed on the plate side of a subsampled edge.
    rgb[140, 20:124] = [211, 205, 193]
    result = matte(rgb)
    np.testing.assert_array_equal(result[138, 70], skin)
    np.testing.assert_allclose(result[139, 70], 0.5 * (BACKGROUND + skin), atol=2)
    assert np.max(result[140, 70].astype(float) - BACKGROUND) < 16
    np.testing.assert_array_equal(result[-1, 70], BACKGROUND)


def test_closed_curl_keeps_the_background_between_strands():
    rgb = np.full((160, 160, 3), 211, np.uint8)
    rgb[9:133, 38:136] = [26, 20, 24]
    rgb[54:94, 10:40] = 20
    rgb[57:91, 13:38] = 211
    result = matte(rgb)
    np.testing.assert_array_equal(result[75, 27], BACKGROUND)
    assert np.all(result[75, 11] < BACKGROUND)


def test_fine_hair_transmits_plate_without_dulling_isolated_sheen():
    tracks = []
    for level in (209, 206, 212, 207, 210):
        rgb = np.full((196, 192, 3), level, "u1")
        rgb[25:143, 36:164] = [23, 19, 20]
        rgb[90:171, 50:150] = [157, 110, 89]
        rgb[62, 64:136] = [95, 97, 101]
        # A loose curl crosses a window of backdrop, with two fine strands.
        rgb[52:89, 14:38] = 23
        rgb[55:86, 16:36] = level
        transmission = np.array([0.37, 0.66])[:, None]
        rgb[56:86, 19:21] = np.rint(14 + transmission * (level - 14))
        result = matte(rgb)
        np.testing.assert_array_equal(result[62, 64:136], rgb[62, 64:136])
        np.testing.assert_allclose(result[71, 19:21], 14 + transmission * (BACKGROUND - 14), atol=2)
        np.testing.assert_array_equal(result[71, 25], BACKGROUND)
        tracks.append(result[71, 19:21])
    assert np.ptp(np.stack(tracks), axis=0).max() <= 1


def test_macro_preserves_full_bleed_and_processes_even_a_thin_strip():
    rgb = np.full((172, 172, 3), [178, 116, 90], np.uint8)
    rgb[83:91, 65:97] = 209
    np.testing.assert_array_equal(matte(rgb, macro=True), rgb)
    rgb[145:, :7] = 209
    result = matte(rgb, macro=True)
    np.testing.assert_array_equal(result[159, 0], BACKGROUND)
    np.testing.assert_array_equal(result[:120], rgb[:120])
