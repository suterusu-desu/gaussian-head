"""Synthetic probes for the measured portrait signal, encoding and publication."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from gaussian_head.mesh.bake import (
    FineBands,
    bake,
    cheek_support,
    nasal_detail,
    photo_detail,
    regional_channels,
)
from gaussian_head.mesh.evidence import gradient_test
from gaussian_head.mesh.fit_maps import _read, encode_mm, map_tile, split_delta
from gaussian_head.mesh.iris import scatter_calibration
from gaussian_head.mesh.marks import absorption, components, consensus, unproject
from gaussian_head.mesh.native_audit import check_film_fields, film_inputs
from gaussian_head.mesh.native_film import load_fields
from gaussian_head.mesh.photos import (
    lip_furrows,
    orientation,
    redness,
    wrinkle_gain,
    wrinkle_height,
)
from gaussian_head.mesh.plates import compare_sensor, save_row
from gaussian_head.mesh.relight import measure_direction
from gaussian_head.mesh.studio import camera_matrix, profile
from gaussian_head.mesh.surface import Surface, unit
from gaussian_head.mesh.tissue import (
    lip_film,
    lower_bank,
    pore_signal,
    spectral_direction,
    tear_support,
)


def test_vermilion_contact_and_roll_are_local_to_the_bind():
    points = np.column_stack((np.ones(7), [0, 0.2, 2, 4, 7, 10, 4], np.zeros(7)))
    upper = np.array([1, 0, 0, 0, 0, 0, 0])
    lower = 1 - upper
    exposed = np.ones(7)
    exposed[-1] = 0
    weights = (upper, lower, np.ones(7), exposed)
    seam, roll = lower_bank(points, *weights)
    np.testing.assert_allclose(seam[[0, 1, 3, 6]], [0, 1, 0, 0])
    np.testing.assert_allclose(roll[[0, 1, 3, 5, 6]], [0, 0, 1, 0, 0])
    assert 0 < roll[2] < 1 and 0 < roll[4] < 1
    shifted = 1.23 * points[:, [2, 0, 1]] + [85, -7, 14]
    np.testing.assert_allclose(lower_bank(shifted, *weights), (seam, roll))
    with pytest.raises(ValueError, match="Collapsed"):
        lower_bank(np.ones_like(points), *weights)
    with pytest.raises(ValueError, match="exterior"):
        lower_bank(points, upper * 0, *weights[1:])
    with pytest.raises(ValueError, match="finite"):
        lower_bank(points * np.nan, *weights)


def test_film_geometry_uses_poles_and_survives_similarity(tmp_path):
    poles = np.array([[[-3, -1, 0], [-3, 1, 0]], [[3, -1, 0], [3, 1, 0]]], float)
    points = np.array(
        [
            [-3, 0.3, -1],
            [-3, -0.4, -1],
            [-2, 0, -0.1],
            [2, 0, -0.1],
            [3, 0.5, -1],
            [4, 0, -0.1],
            [-3, 12, 0],
        ]
    )
    skin = np.ones(len(points))
    skin[4] = 0
    center, lower, medial = tear_support(points, poles, skin)
    t = 0.015 / 0.17
    np.testing.assert_allclose(lower, [1, 0, 1, 1, 0, t * t * (3 - 2 * t), 0])
    np.testing.assert_allclose(medial, [0, 0, 1, 1, 0, 0, 0])

    def move(a):
        return 2.3 * a[..., [1, 2, 0]] + [21, 16, -15]

    other, a, b = tear_support(move(points), move(poles), skin)
    np.testing.assert_allclose(other, move(center))
    np.testing.assert_allclose([a, b], [lower, medial])
    with pytest.raises(ValueError):
        tear_support(points, np.zeros_like(poles), skin)
    path = tmp_path / "film.npz"
    np.savez(
        path, profile=np.zeros((7, 4)), center=center, support=lower, medial=medial
    )
    np.testing.assert_array_equal(load_fields(path, np.eye(4), 7)[1], center)
    matrix = np.diag([0.001, -0.001, -0.001, 1.0])
    matrix[:3, 3] = [-0.1, 0.05, 0.2]
    expected = film_inputs(path, matrix, 7)
    np.testing.assert_allclose(
        expected["Tear globe center"],
        move_back := center @ matrix[:3, :3].T + matrix[:3, 3],
    )
    assert len(expected) == 7

    class Data(list):
        def foreach_get(self, prop, target):
            assert prop == ("vector" if np.ndim(self) == 2 else "value")
            target[:] = np.ravel(self)

    mesh = SimpleNamespace(
        attributes={
            name: SimpleNamespace(
                domain="POINT",
                data_type="FLOAT_VECTOR" if field.ndim == 2 else "FLOAT",
                data=Data(field.copy()),
            )
            for name, field in expected.items()
        }
    )
    check_film_fields(mesh, expected)
    mesh.attributes["Tear globe center"].data = Data(move_back + 1e-5)
    with pytest.raises(ValueError, match="Changed film field"):
        check_film_fields(mesh, expected)
    mesh.attributes.pop("Saliva weight")
    with pytest.raises(ValueError, match="Missing film field"):
        check_film_fields(mesh, expected)
    with pytest.raises(ValueError):
        load_fields(path, np.eye(4), 6)


def test_lip_film_scales_in_height_but_does_not_expand_the_mouth():
    xy = np.array([0.0, 0.15, 0.27, 0.55, 0.75, 1, 1.2])
    points = np.column_stack([xy, xy * 0, xy * 0])
    upper = (xy == 0).astype(float)
    masks = {
        "upper_lip": upper,
        "lower_lip": 1 - upper,
        "skin_exterior": (xy <= 1),
        "skin": np.ones(len(xy)),
    }
    fields = {
        "lip": np.ones(len(xy)),
        "albedo": np.ones((len(xy), 3)) * 0.25,
        "specular": np.full_like(xy, 0.5),
        "roughness": np.full_like(xy, 0.3),
    }
    surface = SimpleNamespace(vertices=points.copy(), group=masks.get)
    values, data = lip_film(surface, fields)
    np.testing.assert_array_equal(surface.vertices, points)
    np.testing.assert_array_equal(fields["albedo"], 0.25)
    assert data[1, 0] < 0 < data[4, 0]
    assert data[1, 2] < 0 < data[3, 2]
    assert values["specular"][1] < 0.5 < values["specular"][3]
    assert values["roughness"][1] > 0.3 > values["roughness"][3]
    assert values["albedo"][3, 0] > values["albedo"][3, 1]
    np.testing.assert_array_equal(data[-1], 0)
    surface.vertices = points * 2.0
    _, doubled = lip_film(surface, fields)
    np.testing.assert_allclose(doubled, data * [2.0, 1.0, 1.0, 1.0])


def test_specular_shift_distinguishes_a_frozen_highlight():
    y, x = np.indices((40, 120))
    key = np.exp(-((x - 12) ** 2 + (y - 18) ** 2) / 9)
    mask = np.ones_like(key, dtype=bool)
    shift = measure_direction(mask, key, key[:, ::-1])
    assert shift["travel_px"] == pytest.approx(95)
    assert shift["top_percent_iou"] == 0
    fixed = measure_direction(mask, key, key * 2)
    assert fixed["travel_px"] == 0 and fixed["top_percent_iou"] == 1
    with pytest.raises(ValueError):
        measure_direction(mask, key, np.zeros_like(key))


def test_gradient_sensitivity_and_exposure_invariance():
    lamp = np.linspace(-0.7, 0.65, 512)
    for power in (0, 0.17, 0.25, 1):
        for base in (0.1, 0.5):
            assert gradient_test(lamp, base * np.exp(power * lamp))[
                "slope"
            ] == pytest.approx(power)
    for bad in (np.zeros(len(lamp)), np.array([1.0, 1.0]), lamp):
        with pytest.raises(ValueError):
            gradient_test(lamp, bad)


def test_local_mark_and_reject_an_elongated_shadow():
    y, x = np.indices((160, 160))
    light = np.full((160, 160), 173, "u1")
    light[(x - 42) ** 2 + (y - 75) ** 2 < 25] = 46
    light[102:105, 20:130] = 49
    rows = list(components(light, 10))
    assert len(rows) == 1
    np.testing.assert_allclose(rows[0][:2], [42.5, 75.5], atol=0.01)
    assert 0.35 < rows[0][2] < 0.7 and rows[0][3] > 1
    with pytest.raises(ValueError):
        list(components(light, 0))


def test_invert_cell_centres_and_refuse_fold():
    y, x = np.indices((50, 50))
    centers = np.stack((x, y), axis=-1).astype("f4") + 0.5
    flow = centers @ np.array([[1.01, 0.1], [-0.01, 0.89]]) + [3.5, 1.2]
    confidence = np.full_like(x, 0.8, dtype="f4")
    targets = np.array([flow[6, 22], flow[19, 27]]) * 2
    sample, score = unproject(targets, flow, confidence, 2)
    np.testing.assert_allclose(sample, [[22.5, 6.5], [27.5, 19.5]])
    np.testing.assert_allclose(score, 0.8)
    _, bad = unproject(targets, flow[:, ::-1], confidence, 2)
    assert not bad.any()


def test_compact_marks_require_separate_cameras_without_overdraw():
    a = {
        "camera": "a",
        "xyz": [0, 0, 0],
        "confidence": 0.8,
        "radius_mm": 0.51,
        "absorbance": 4.1,
    }
    assert not consensus([a, a.copy()])
    assert not consensus([a, dict(a, camera="b", xyz=[4, 0, 0])])
    marks = consensus([a, a.copy(), dict(a, camera="b", xyz=[0.1, 0.2, 0.3])])
    assert len(marks) == 1 and len(marks[0]["observations"]) == 2
    xyz = np.array([[0.05, 0.1, 0.15], [0.25, 0.13, 0.25], [2, 0, 0]])
    thickness = absorption(xyz, marks)
    assert thickness[0] == pytest.approx(2.9) and 0 < thickness[1] < thickness[0]
    assert thickness[-1] == 0
    np.testing.assert_array_equal(thickness, absorption(xyz, marks * 2))
    with pytest.raises(ValueError):
        absorption(xyz, [dict(a, radius_mm=-1)])


def test_blended_relief_and_redness_cancel_shading():
    y, x = np.indices((300, 300))
    skin = np.full((300, 300, 3), 100, dtype="f4")
    skin[130:170, 135:165, 0] = 115
    gain = 0.55 + 0.4 * np.sin(x / 21) ** 2 + 0.25 * y / 300
    band = redness(skin)
    np.testing.assert_allclose(band, redness(skin * gain[:, :, None]), atol=1e-6)
    assert band.max() > 0.08 and band.min() >= -0.05501
    basis = spectral_direction()
    assert basis[0] - basis[1] == pytest.approx(1)
    lookup = np.tile([1.5, 1.5, 1.0], (3, 1)).astype("f4")
    bank = [
        (np.tile([v, 1.0, 0.01, 0.017], (3, 3, 1)).astype("f4"), lookup, 1.0)
        for v in (0.2, -0.1)
    ]
    ids = np.array([[0, 1, 2]])
    bc = np.array([[0.3, 0.3, 0.4]])
    mixed, _, dye, tint = photo_detail(bank, ids, bc, spectral=True)
    np.testing.assert_allclose([mixed, dye, tint], [[0.05], [0.01], [0.017]])
    reverse = photo_detail(bank[::-1], ids, bc, spectral=True)
    for i, want in zip((0, 2, 3), (mixed, dye, tint), strict=True):
        np.testing.assert_allclose(reverse[i], want)
    h = pore_signal(np.array([-50, 0, 50]), np.ones(3))
    np.testing.assert_allclose(h, [-0.047, 0, 0.028])


def test_regional_redness_is_compact_shading_invariant_and_bounded():
    _, x = np.indices((1024, 128))
    skin = np.full((1024, 128, 3), 100, dtype="f4")
    skin[:, 40:43, 0] = 220
    band = redness(skin, fine=True)
    lit = skin * (0.75 + 0.22 * np.sin(x / 33))[:, :, None]
    np.testing.assert_allclose(band, redness(lit, fine=True), atol=1e-6)
    assert band.max() == pytest.approx(0.12)
    assert band.min() == pytest.approx(-0.08)
    np.testing.assert_allclose(band[:, 54:], 0, atol=1e-6)


def test_regional_bank_prioritizes_registered_support_and_preserves_fold_channels():
    ids = np.array([[0, 1, 2]])
    bc = np.array([[0.3, 0.3, 0.4]])
    lookup = np.tile([1.5, 1.5, 1], (3, 1)).astype("f4")

    def view(v, trust):
        return (
            np.tile([v, 1, 0, 0, v, 0.65, -v, 2 * v], (3, 3, 1)).astype("f4"),
            lookup,
            trust,
        )

    bank = [view(0.02, 1), view(-0.02, 0.5)]
    args = {"spectral": True, "folds": True}
    old = photo_detail(bank, ids, bc, **args)
    merged = photo_detail(bank, ids, bc, regional=True, **args)
    reverse = photo_detail(bank[::-1], ids, bc, regional=True, **args)
    np.testing.assert_array_equal(old, merged[:7])
    np.testing.assert_allclose(merged[7].redness, [0.04 * 63 / 65], atol=1e-7)
    np.testing.assert_allclose(merged[7].contrast, [0.02 * 63 / 65], atol=1e-7)
    np.testing.assert_array_equal(merged[7], reverse[7])
    weak = photo_detail(bank[1:], ids, bc, regional=True, **args)
    assert weak[7].precise[0] == 0
    lookup[:, 2] = 0
    unseen = photo_detail(bank, ids, bc, regional=True, **args)
    for band in (unseen[7].redness, unseen[7].contrast, unseen[7].precise):
        np.testing.assert_array_equal(band, 0)
    with pytest.raises(ValueError, match="Regional"):
        photo_detail(bank, ids, bc, regional=True)


def test_short_cheek_signal_uses_signed_runner_up_and_distinct_view_support():
    lookup = np.tile([1, 1, 1], (3, 1)).astype("f4")

    def view(v, score=1):
        channels = np.tile([v, score, 0.01, v, 0, 1, 0, v], (3, 3, 1)).astype("f4")
        return channels, lookup, 1.0

    def fusion(*bank):
        return photo_detail(
            bank,
            np.array([[0, 1, 2]]),
            np.array([[0.0, 1.0, 0.0]]),
            spectral=True,
            folds=True,
            regional=True,
        )[8]

    a, b, c, d = map(view, [0.08, -0.09, 0.03, -0.02])
    assert fusion(a).support[0] == 0
    assert fusion(a, view(0.02, 0.29)).support[0] == 0
    np.testing.assert_allclose(fusion(a, b).chroma, 0, atol=1e-8)
    np.testing.assert_allclose(fusion(a, b, c).chroma, 0.17 * 0.03, atol=1e-8)
    np.testing.assert_allclose(fusion(d, b, a).chroma, -0.17 * 0.02, atol=1e-8)
    result = fusion(a, b, c, d)
    np.testing.assert_allclose(fusion(d, b, a, c), result, atol=1e-8)
    np.testing.assert_allclose(result.chroma, 0.17 * 0.01, atol=1e-8)
    np.testing.assert_allclose(result.high, -0.01, atol=1e-8)
    masks = [1, 0, 0, 0, 0, 1]
    assert cheek_support(*masks) == 1
    for i in range(6):
        modified = masks.copy()
        modified[i] = 1 - masks[i]
        assert cheek_support(*modified) == 0


def test_regional_increments_are_zero_without_tissue_support():
    ids = np.array([[0, 1, 2]])
    bc = np.array([[0, 1, 0]], dtype=float)
    view = (
        np.tile([-0.12, 1, 0.02, 0.04, 0, 1, 0, 0.03], (3, 3, 1)).astype("f4"),
        np.tile([1, 1, 1], (3, 1)).astype("f4"),
        1.0,
    )
    obs = photo_detail([view, view], ids, bc, spectral=True, folds=True, regional=True)
    exposed = regional_channels(obs, 1, 0, 0, 0, 0, 1)
    assert exposed.chroma[0] > 0 and exposed.high[0] < 0
    np.testing.assert_allclose(exposed.chroma, 0.10 * (0.04 - 0.03) + 0.17 * 0.03)
    np.testing.assert_allclose(exposed.high, 0.70 * (-0.12 - 0.02))
    assert exposed.absorption[0] == 0
    nasal = regional_channels(obs, 1, 1, 0, 0, 0, 1)
    assert nasal.absorption[0] > 0 and nasal.high[0] == 0
    for n in (0, 0.5, 1):
        hidden = regional_channels(obs, 1, n, 0, 0, 0, 0)
        np.testing.assert_array_equal(hidden[:3], 0)


def test_nasal_absorption_requires_both_redness_and_darkness():
    unit = np.ones(5)
    fine = FineBands(
        np.array([0.09, -0.08, 0.07, 0, 0.08]),
        np.array([-0.12, -0.13, 0.20, -0.15, 0.0]),
        unit,
        unit,
        unit,
    )
    pigment, dark, height = nasal_detail(fine)
    np.testing.assert_allclose(dark, [0.115, 0, 0, 0, 0])
    assert np.all((pigment >= -0.024) & (pigment <= 0.17))
    assert height[0] < height[1] < 0 < height[2]
    low = nasal_detail(fine._replace(confirmation=unit * 0.34))
    np.testing.assert_allclose(low[1], 0.34 * dark)
    np.testing.assert_allclose(low[2], height)


def test_regional_detail_rejects_unconfirmed_views_before_loading(tmp_path):
    for views in [(), ("front",), ("front", "front")]:
        with pytest.raises(ValueError, match="distinct registered"):
            bake(
                None,
                None,
                None,
                tmp_path,
                registration=tmp_path,
                views=views,
                tissue=True,
                regional_detail=True,
            )


def test_stroma_adjustment_only_changes_warm_dark_eyes():
    for native in [(0.28, 0.12, 0.03), (0.03, 0.03, 0.03), (0.01, 0.02, 0.05)]:
        np.testing.assert_allclose(scatter_calibration(native), 1.72)
    np.testing.assert_allclose(
        scatter_calibration((0.03, 0.009, 0.006)), [1.15, 1.22, 0.94]
    )


def test_wrinkle_slope_prior_tracks_reversed_incidence():
    rng = np.random.default_rng(399)
    normal = unit(rng.normal(size=(4096, 3)))
    normal[:, 2] = -abs(normal[:, 2])
    observed = normal @ [-0.3, -0.5, -0.15] + 0.73
    observed[::40] += 4
    axis = orientation(normal, observed, np.ones(len(normal)))
    np.testing.assert_allclose(
        axis / np.linalg.norm(axis), [-0.5145, -0.8575], atol=0.015
    )
    np.testing.assert_array_equal(
        orientation(normal, observed, np.zeros(len(normal))), 0
    )
    grid = np.linspace(-1, 1, 520)
    x, y = np.meshgrid(grid, grid)
    depth = -np.exp(-(x**2 + y**2) / 0.013**2)
    for side in (-1, 1):
        signal = (-np.gradient(depth, axis=1) * 0.10 * side).astype("f4")
        relief = wrinkle_height(signal, [side, 0])
        centre = relief[259:261, 259:261]
        assert np.max(centre) < -0.002
        assert np.max(abs(relief)) < 0.081
    np.testing.assert_allclose(
        wrinkle_height(np.full((220, 220), 0.5, "f4"), axis), 0, atol=1e-6
    )
    with pytest.raises(ValueError):
        wrinkle_height(signal, [1.1, 0])


def test_furrows_follow_bank_ignore_seam_and_preserve_weak_patch_slopes():
    yy, xx = np.indices((320, 320))
    pos = (
        np.column_stack((xx[140:181, 55:266].ravel(), yy[140:181, 55:266].ravel()))
        + 0.5
    )
    seam = -np.exp(-(((yy - 135) / 3.1) ** 2)).astype("f4")
    np.testing.assert_allclose(lip_furrows(seam, pos), 0, atol=1e-6)
    groove = seam - 0.32 * np.exp(-(((xx - 148) / 2.7) ** 2)).astype("f4")
    cue = lip_furrows(groove, pos)
    assert -0.0711 < cue[160, 148] < -0.028 and 0 < cue.max() < 0.0221
    np.testing.assert_allclose(cue.T, lip_furrows(groove.T, pos[:, ::-1]), atol=2e-6)
    np.testing.assert_array_equal(lip_furrows(groove, pos[:15]), 0)
    np.testing.assert_array_equal(lip_furrows(groove, np.full_like(pos, 10)), 0)
    strong = np.where(xx < 160, 0.011, 0.032).astype("f4")
    t = wrinkle_gain(strong)
    assert t[120, 100] == 1 and 0.53 < t[120, 210] < 0.6


def test_fold_bank_mixes_registered_local_signals_by_confidence():
    ids = np.array([[0, 1, 2]])
    bc = np.array([[0.3, 0.3, 0.4]])
    lookup = np.tile([1.5, 1.5, 1], (3, 1)).astype("f4")

    def view(v):
        return (np.tile([0, 1, 0, 0, v, 0.65, -v], (3, 3, 1)).astype("f4"), lookup, 1)

    bank = [view(0.02), view(0.04)]
    *_, fold, gain, furrow = photo_detail(bank, ids, bc, spectral=True, folds=True)
    np.testing.assert_allclose([fold, gain, furrow], [[0.03], [0.65], [-0.03]])
    lookup[:, 2] = 0
    *_, fold, gain, furrow = photo_detail(bank, ids, bc, spectral=True, folds=True)
    np.testing.assert_array_equal([fold, gain, furrow], [[0], [1], [0]])


def test_oblique_pigment_has_reduced_gain_without_corroboration():
    ids = np.array([[0, 1, 2]])
    bc = np.array([[0.3, 0.3, 0.4]])
    lookup = np.tile([1.5, 1.5, 1.0], (3, 1)).astype("f4")
    channels = np.tile([0.01, 1.0, 0.04, -0.02], (3, 3, 1)).astype("f4")
    bank = [(channels, lookup, 2.0)]
    one = photo_detail(bank, ids, bc, spectral=True)
    # A high-confidence first image cannot confirm its own pigment.
    values = [
        photo_detail([*bank, (channels, lookup, trust)], ids, bc, spectral=True)
        for trust in (0.0, 0.12, 0.6)
    ]
    for i in (0, 2, 3):
        np.testing.assert_allclose(one[i], values[0][i])
    assert abs(one[2]) < abs(values[1][2]) < abs(values[2][2])
    assert abs(one[3]) < abs(values[1][3]) < abs(values[2][3])
    np.testing.assert_allclose(one[0], values[2][0])


def test_geometry_has_signed_and_tangential_motion_after_storage(tmp_path):
    local = np.array([[[0.03, 0.03], [0.97, 0.03], [0.97, 0.97], [0.03, 0.97]]])
    rest = np.c_[local[0], np.zeros(4)]
    normal = np.tile([0.0, 0.0, 1.0], (4, 1))
    final = rest + [0.25, 0.0, -1.125]
    height, tangent = split_delta(rest, normal, final)
    np.testing.assert_allclose(rest + tangent + height[:, None] * normal, final)
    surface = Surface(
        final,
        np.arange(4)[None],
        local,
        np.array([1006]),
        np.array(["test"]),
        np.zeros(1, int),
        np.array(["test"]),
        np.ones((1, 4)),
    )
    stats = map_tile(surface, rest, normal, normal, 1006, 64, tmp_path)
    assert stats["signed_nonzero"] == stats["covered"] > 3000
    np.testing.assert_array_equal(
        _read(tmp_path / "vector.1006.png")[32, 32], [32768 + 256, 32768, 32768 - 1152]
    )
    assert _read(tmp_path / "height.1006.png")[32, 32] == 32768 - 1152
    for bad in (32, -33, np.inf):
        with pytest.raises(ValueError):
            encode_mm(np.array([bad]))


def test_whole_sensor_proof_checks_pixels_and_controls(tmp_path):
    projection = profile(90)
    base = {"samples": 128, "exposure": -0.42, "cameras": {"strict-left": projection}}
    sensor = {
        "projection": projection,
        "samples": 128,
        "ev": -0.42,
        "pixels": [640, 640],
    }
    meta = dict(
        sensor,
        pose="neutral",
        view="strict-left",
        active_keys={},
        lighting="studio",
        camera_world=camera_matrix(projection),
        camera_span=projection["span"],
        source="a",
        scalp=True,
        denoise=False,
        crop=None,
        lights=["Card"],
        passes=False,
        transform="AgX",
        look="AgX - Medium High Contrast",
    )
    assert compare_sensor(base, sensor, meta, "strict-left") == 640
    for bad in (
        {"ev": 0.0},
        {"crop": [0, 0, 640, 640]},
        {"denoise": True},
        {"camera_world": np.eye(4)},
        {"active_keys": {"jaw": 1}},
        {"lighting": "left"},
        {"pixels": [512, 512]},
    ):
        with pytest.raises(ValueError):
            compare_sensor(base, sensor, {**meta, **bad}, "strict-left")
    images = [Image.new("RGB", (640, 72), color=t) for t in ("#df0134", "#33ff80")]
    row = save_row(images, [("A", "First", "1"), ("B", "Last", "2")], tmp_path, "pair")
    pixels = np.asarray(Image.open(tmp_path / "pair.png"))
    np.testing.assert_array_equal(
        pixels[row["top"] :], np.concatenate([np.asarray(i) for i in images], axis=1)
    )
