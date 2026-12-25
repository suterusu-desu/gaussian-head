# SPDX-License-Identifier: MIT
"""Purely synthetic chart, camera, displacement and registration controls."""

from dataclasses import replace

import numpy as np
import pytest

from gaussian_head.mesh.deform import evaluate, expression_mix
from gaussian_head.mesh.evidence import normal_distance
from gaussian_head.mesh.measure import _profile, normal_residual
from gaussian_head.mesh.photos import closest, correspondences
from gaussian_head.mesh.projection import Rays, interpolate, project, sample, texels
from gaussian_head.mesh.relief import fair_height, neighborhood, robust_offset
from gaussian_head.mesh.studio import camera_matrix, profile, similarity
from gaussian_head.mesh.surface import Refinement, Surface, normals, unit


@pytest.fixture
def charts():
    q = np.array([[0, 1, 2, 3], [1, 4, 5, 2]])
    xyz = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]], float
    )
    local = np.array(
        [
            [[0.04, 0.04], [0.46, 0.04], [0.46, 0.96], [0.04, 0.96]],
            [[0.54, 0.04], [0.96, 0.04], [0.96, 0.96], [0.54, 0.96]],
        ],
        "f4",
    )
    return Surface(
        xyz,
        q,
        local,
        np.array([1001, 1001]),
        np.array(["plate"]),
        np.zeros(2, int),
        np.array(["active"]),
        np.ones((1, 6), "f4"),
    )


def test_welded_geometry_independent_mari_corners(charts, tmp_path):
    ref = Refinement(charts)
    result = ref.build()
    result.validate()
    assert len(result.quads) == 32
    assert np.all(result.quad_uvs[:16, :, 0] < 0.5)
    assert np.all(result.quad_uvs[16:, :, 0] > 0.5)
    shared = np.intersect1d(result.quads[:16], result.quads[16:])
    assert len(shared) == 5
    assert np.allclose(result.group("active"), 1)
    shift = np.array([0.1, 0.2, -0.3])
    np.testing.assert_allclose(
        ref.evaluate(charts.vertices + shift), result.vertices + shift, atol=1e-12
    )
    path = tmp_path / "sample.npz"
    result.save(path)
    np.testing.assert_array_equal(Surface.load(path).uv, result.uv)
    result.save(path)
    with np.load(path) as z:
        data = dict(z)
    data["quad_uvs_udim"][0, 0, 0] += 1
    np.savez(path, **data)
    with pytest.raises(ValueError, match="coordinates"):
        Surface.load(path)


def test_bad_chart_or_merged_tiles_fail(charts):
    with pytest.raises(ValueError, match="separately"):
        _ = replace(charts, quad_udim_tiles=np.array([1001, 1002])).tile
    with pytest.raises(ValueError, match="quad"):
        replace(charts, quads=charts.quads * 0).validate()
    with pytest.raises(ValueError, match="UV"):
        replace(charts, quad_uvs=charts.quad_uvs + 1).validate()
    with pytest.raises(ValueError, match="semantic"):
        replace(charts, groups=charts.groups * np.nan).validate()
    with pytest.raises(ValueError):
        Refinement(charts, 4)


def test_texel_projection_has_two_sided_gutter(charts):
    sensor = np.full((64, 64), np.nan)
    for index, triangle, bc, _ in texels(charts, 1001, 64, rows=13):
        np.testing.assert_allclose(bc.sum(1), 1, atol=1e-6)
        sensor[index] = interpolate(charts.vertices, triangle, bc)[:, 0]
    assert np.isnan(sensor[:, 31:33]).all()
    assert np.nanmax(sensor[:, :32]) < 1 < np.nanmin(sensor[:, 32:])
    assert np.isfinite(sensor[32, 10])
    with pytest.raises(ValueError):
        list(texels(charts, 1002, 20))


def test_signed_normal_ray_reports_misses(charts):
    scene = Rays(charts.vertices, charts.tri)
    points = np.array([[0.6, 0.1, -1], [1.6, 0.9, 0.5], [11, 12, 0.1]])
    n = np.tile([0.0, 0.0, 1.0], (len(points), 1))
    distances = normal_distance(points, n, scene)
    np.testing.assert_allclose(distances[:2], [1, -0.5])
    assert np.isnan(distances[2])
    assert np.isnan(normal_distance(points, n, scene, limit=0.2)).all()
    with pytest.raises(ValueError):
        normal_distance(points, n * 0.2, scene)


def test_camera_rays_sign_and_rejection():
    w = np.eye(4)
    k = np.array([[10.0, 0.0, 5.5], [0.0, 10.0, 6.5], [0.0, 0.0, 1.0]])
    points = np.array([[1, 0, 10.0], [0, 1, 10.0]])
    xy, z, d = project(points, w, k)
    np.testing.assert_allclose(xy, [[6.5, 6.5], [5.5, 7.5]])
    np.testing.assert_allclose(d, -unit(points))
    sensor = np.arange(144, dtype="f4").reshape(12, 12)
    np.testing.assert_allclose(sample(sensor, xy), [78, 89])
    np.testing.assert_allclose(sample(sensor, np.repeat(xy[:1], 98304, axis=0)), 78)
    nz = np.tile([0.0, 0.0, -1.0], (2, 1))
    np.testing.assert_allclose(
        normal_residual(z, np.array([9.0, 11.0]), d, nz, w), [1, -1]
    )
    with pytest.raises(ValueError):
        project(points, np.diag([-1, 1, 1, 1]), k)


def test_hair_hides_contour_constraint():
    w = np.eye(4)
    k = np.array([[60.0, 0, 32.5], [0, 60, 32.5], [0, 0, 1.0]])
    pos = np.array([[0.0, 0.0, 10.0]])
    xy = project(pos, w, k)[0]
    alpha = np.zeros((64, 64), "f4")
    alpha[:, :35] = 1
    slope = np.array([[1.0, 0.0, 0.0]])
    err, support = _profile(alpha, alpha * 0, xy, pos, slope, w, k, np.zeros(1))
    assert 0 < err[0] < 1 and support[0] > 0.99
    _, blocked = _profile(alpha, alpha, xy, pos, slope, w, k, np.zeros(1))
    assert not blocked[0]


def test_signed_outlier_and_locked_anchor(charts):
    z = np.array([[0.2, 0.22, 60.0], [-0.4, -0.4, 10.0], [4.0, -8.0, 3.0]])
    weight = np.ones_like(z)
    weight[2] = 0
    result, mass, count = robust_offset(z, weight)
    np.testing.assert_allclose(result, [0.21, -0.4, 0], atol=0.015)
    assert count[2] == 0 and mass[2] == 0
    with pytest.raises(ValueError):
        robust_offset(z, -weight)
    n = normals(charts.vertices, charts.tri)
    a = neighborhood(charts)
    np.testing.assert_allclose(a @ np.ones(len(n)), 1, atol=1e-6)
    gate = np.ones(len(n))
    gate[0] = 0
    smooth = fair_height(charts, n, np.ones(len(n)), np.ones(len(n)), gate, 0.7)
    assert smooth[0] == 0
    assert np.all((smooth[1:] > 0) & (smooth[1:] <= 1))


def test_expression_residuals_move_along_normal(charts):
    assert expression_mix("neutral") == {}
    assert expression_mix("blink75") == {"blink": 0.75}
    assert expression_mix("jaw_smile50") == {"jaw": 0.7, "smile": 0.35}
    assert expression_mix("jaw_frown") == {"jaw": 0.7, "frown": 1}
    with pytest.raises(ValueError):
        expression_mix("unsupported")
    h = np.ones(len(charts.vertices)) * 0.1
    out = evaluate(charts.vertices, charts.tri, h, [(0.5, -h)])
    np.testing.assert_allclose(out, charts.vertices + [0, 0, 0.05])
    with pytest.raises(ValueError):
        evaluate(charts.vertices, charts.tri, h, [(1.2, h)])


def test_registration_inverts_sensor_axes():
    rng = np.random.default_rng(32)
    rgb = rng.integers(0, 256, (96, 96, 3), dtype="u1")
    xy, confidence, info = correspondences(rgb, rgb.copy())
    np.testing.assert_allclose(xy[40, 46], [46.5, 40.5], atol=0.02)
    assert confidence[40, 46] > 0.99 and info["luma_mae_after"] < 1
    view = profile(0)
    idx, deg = closest(np.stack([np.eye(4)]), view["frame"])
    assert idx == 0 and abs(deg) < 1e-6
    np.testing.assert_allclose(camera_matrix(view)[:3, 2], [1, 0, 0])
    np.testing.assert_allclose(camera_matrix(profile(90))[:3, 2], [0, 1, 0], atol=1e-8)
    flip = profile(0)
    flip["frame"][2][2] = -1
    with pytest.raises(ValueError):
        camera_matrix(flip)
    m = similarity(np.array([4, 8, 11]))
    np.testing.assert_allclose(
        m @ np.array([5.0, 10.0, 8.0, 1.0]), [0.003, 0.001, -0.002, 1.0]
    )
