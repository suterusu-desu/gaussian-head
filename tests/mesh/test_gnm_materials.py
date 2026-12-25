# SPDX-License-Identifier: MIT
"""Analytic controls for the intrinsic fit, eye markers and tile encoder."""

import cv2
import numpy as np
import pytest

from gaussian_head.mesh.bake import (
    bake_tile,
    padding,
    photo_detail,
    signed,
    slopes,
    unsigned,
)
from gaussian_head.mesh.evidence import band_stats
from gaussian_head.mesh.iris import optical_frame, polar_stroma
from gaussian_head.mesh.materials import encode, illumination_fit, linear, scattered
from gaussian_head.mesh.photos import detail_channels
from gaussian_head.mesh.relight import measure, passes_reversal, validate_pair
from gaussian_head.mesh.surface import Surface, unit


def test_signed_height_roundtrip_and_range():
    h = np.linspace(-4.0, 3.9998, 801)
    code = signed(h)
    np.testing.assert_allclose((code.astype(float) - 32768) / 8192, h, atol=0.5 / 8192)
    assert signed(np.array([0.0]))[0] == 32768
    assert unsigned(np.array([1.0]))[0] == 65535
    for invalid in (4.0, -4.001, np.nan):
        with pytest.raises(ValueError):
            signed(np.array([invalid]))


def test_slope_sign_and_padding():
    m = np.ones((20, 20, 3), "f4")
    m[:, :, 1] = 0
    inside = np.zeros((20, 20), bool)
    inside[4:16, 4:16] = True
    y, x = np.mgrid[:20, :20]
    h = (0.1 * x + 0.2 * y).astype("f4") * inside
    pad = padding(inside, 2)
    pad(h)
    assert h[6, 3] == h[6, 4] and not h[0, 0]
    normal = slopes(h, m, inside)
    np.testing.assert_allclose(
        normal[10, 10], unit(np.array([-0.1, 0.2, 1.0])), atol=1e-6
    )
    with pytest.raises(ValueError):
        padding(~np.ones((8, 8), bool), 2)


def test_separate_pigment_and_single_source_micro():
    ids = np.array([[0, 1, 2]])
    bc = np.array([[0.15, 0.4, 0.45]])

    def camera(data, weight):
        return (
            np.tile(data, (3, 3, 1)).astype("f4"),
            np.tile([1.5, 1.5, weight], (3, 1)),
            1.0,
        )

    p = camera([0.12, 1, 0.03], 0.8)
    q = camera([-0.13, 1, -0.01], 0.60)
    fine, winner, dye = photo_detail([p, q], ids, bc)
    np.testing.assert_allclose(fine, 0.12)
    assert winner[0] == 1
    np.testing.assert_allclose(dye, (0.03 * 0.8 - 0.01 * 0.60) / 1.4, atol=1e-7)
    zeros = photo_detail([], ids, bc)
    assert not np.any(zeros)


def test_scanline_bake_preserves_signed_dynamic_channels(tmp_path):
    q = np.arange(4)[None]
    local = np.array([[[0.02, 0.02], [0.98, 0.02], [0.98, 0.98], [0.02, 0.98]]], "f4")
    surface = Surface(
        np.c_[local[0], np.zeros(4)],
        q,
        local,
        np.array([1001]),
        np.array(["plate"]),
        np.zeros(1, int),
        np.array(["field"]),
        np.ones((1, 4)),
    )
    maps = {
        "albedo": np.tile([0.36, 0.22, 0.12], (4, 1)),
        "support": np.ones(4),
        "roughness": np.full(4, 0.5),
        "specular": np.full(4, 0.6),
        "wet": np.zeros(4),
    }
    heights = np.zeros((4, 12), "f4")
    heights[:, 0] = [0.11, 0.19, 0.13, 0.17]
    heights[:, 2] = 0.25
    heights[:, 3] = -0.0625
    heights[:, 11] = 0.125
    folders = []
    for rows in (128, 37):
        folder = tmp_path / str(rows)
        folder.mkdir()
        result = bake_tile(
            surface, maps, heights, 1001, 128, [], folder, strip_rows=rows
        )
        assert result["observed_texels"] > 14000
        folders.append(folder)
    for path in folders[0].glob("*.png"):
        original = cv2.imread(str(path), -1)
        revised = cv2.imread(str(folders[1] / path.name), -1)
        np.testing.assert_array_equal(original, revised)

    def read(name):
        return cv2.imread(str(folders[0] / f"{name}.1001.png"), -1)[50, 50].astype(
            float
        )

    assert (read("blink") - 32768) / 8192 == 0.1875
    np.testing.assert_allclose(
        (read("creases-A")[::-1] - 32768) / 8192, [-0.0625, 0, 0]
    )
    np.testing.assert_allclose((read("creases-B")[::-1] - 32768) / 8192, [0, 0.125, 0])
    np.testing.assert_allclose(
        linear(read("albedo")[::-1] / 65535), maps["albedo"][0], atol=2e-5
    )


def test_radiometry_and_robust_shading():
    a = np.linspace(0, 1, 513)
    np.testing.assert_allclose(linear(encode(a)), a, atol=3e-7)
    rng = np.random.default_rng(907)
    n = unit(rng.normal(size=(1400, 3)))
    log = 0.44 * n[:, 0] - 0.16 * n[:, 1]
    rgb = np.exp(log[:, None]) * [0.37, 0.26, 0.19]
    rgb[::14] = 0.95
    w = np.ones(len(n))
    fit, coeff = illumination_fit(n, n * 30, rgb, w)
    assert np.corrcoef(fit, log)[0, 1] > 0.999
    assert np.std(fit - log) < 0.015 and np.isfinite(coeff).all()
    with pytest.raises(ValueError):
        illumination_fit(n, n, rgb, w * 0)
    value, support = scattered(n[:4], n[:1], rgb[:1], w[:1], 0.1)
    np.testing.assert_allclose(value[0], rgb[0])
    assert support[0] == 1 and support[-1] == 0


def test_iris_frame_follows_joint_and_rejects_degenerate():
    rng = np.random.default_rng(563)
    p = unit(rng.normal(size=(120, 3))) * 0.012
    iris = np.array([[0.0, 0.0, -0.011], [0.001, 0.0, -0.011], [-0.001, 0.0, -0.011]])
    guide = np.array([1.0, 0.0, 0.0])
    origin, frame = optical_frame(iris, p, guide)
    theta = np.deg2rad(17)
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    translation = np.array([0.45, 0.35, -0.27])
    offset, transformed = optical_frame(
        iris @ rotation + translation, p @ rotation + translation, guide @ rotation
    )
    np.testing.assert_allclose(transformed, frame @ rotation, atol=1e-10)
    np.testing.assert_allclose(offset, origin @ rotation + translation, atol=1e-10)
    with pytest.raises(ValueError):
        optical_frame(iris, p * 0, guide)


@pytest.mark.parametrize("iris", [(79, 44, 36), (61, 104, 154), (75, 122, 78)])
def test_mask_pupil_catchlight(iris):
    y, x = np.mgrid[-100:100, -100:100]
    r = np.hypot(x, y)
    image = np.full((200, 200, 3), 175, "u1")
    image[r < 70] = iris
    image[r < 23] = [10, 9, 8]
    image[(x - 30) ** 2 + (y + 20) ** 2 < 100] = 255
    band, ratio, coverage = polar_stroma(image, np.array([100.5, 100.5]), 70.0)
    assert 0.28 < ratio < 0.38 and coverage > 0.35
    assert np.max(abs(band)) < 0.10
    assert detail_channels(image)[80, 130, 1] == 0
    image[r < 70] = 255
    with pytest.raises(ValueError, match="exposure"):
        polar_stroma(image, np.array([100.5, 100.5]), 70.0)


def test_band_statistics_reject_empty_support():
    v = np.linspace(-1, 1, 10)
    result = band_stats(v, v, np.ones_like(v))
    assert result["rmse"] == 0 and abs(result["correlation"] - 1) < 1e-8
    with pytest.raises(ValueError):
        band_stats(v, v, v * 0)


def test_key_reversal_checks_matching_controls_and_frozen_glint():
    base = {
        "view": "front",
        "pose": "neutral",
        "projection": {},
        "actor_to_world": [],
        "pixels": [96, 96],
        "crop": None,
        "samples": 4,
        "seed": 0,
        "denoise": False,
        "ev": 0,
        "look": "AgX",
        "scalp": True,
        "curves": {},
        "materials": [],
        "maps": {},
        "passes": True,
        "source": "fixture.blend",
        "blend_sha256": "0" * 64,
        "inputs_sha256": "1" * 64,
        "neutral_sha256": "2" * 64,
        "illumination": [{"shape": "DISK"}],
        "camera_world": np.eye(4).tolist(),
        "camera_span": 0.5,
        "transform": "AgX",
        "frame": 1,
    }
    a = dict(**base, lighting="left", lights={"Reversed key": [[1, -1, 1], 10]})
    b = dict(**base, lighting="right", lights={"Reversed key": [[1, 1, 1], 10]})
    validate_pair(a, b)
    for missing in (
        "source",
        "illumination",
        "blend_sha256",
        "inputs_sha256",
        "neutral_sha256",
    ):
        with pytest.raises(ValueError, match=missing):
            validate_pair(
                {k: v for k, v in a.items() if k != missing},
                {k: v for k, v in b.items() if k != missing},
            )
    with pytest.raises(ValueError, match="seed"):
        validate_pair(a, {**b, "seed": 41})
    with pytest.raises(ValueError, match="energies"):
        validate_pair(a, {**b, "lights": a["lights"]})
    left = np.indices((96, 96))[1] < 48
    groups = {"right_cheek_region": left, "left_cheek_region": ~left}

    def frame(mask):
        f = np.where(mask, 0.75, 0.25).astype("f4")
        return {
            "pigment": np.full((96, 96, 3), 0.4, "f4"),
            "roughness": np.full((96, 96), 0.44),
            "display": f,
            "direct": f,
            "specular": left * 0.1,
        }

    result = measure(frame(left), frame(~left), groups, 96)
    assert result["direct"]["reversed"] and not result["specular"]["reversed"]
    assert result["pigment_mae"] == 0
    assert not passes_reversal(result)
