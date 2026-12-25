# SPDX-License-Identifier: MIT
"""Synthetic registration, camera and pose-bound shading contracts."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_head.mesh.bake import sensor_pigment
from gaussian_head.mesh.guide_fit import Planes, fit_cage, stencil
from gaussian_head.mesh.provenance import digest
from gaussian_head.mesh.skin_motion import channels, load
from gaussian_head.mesh.studio import camera_matrix, pinhole, similarity
from gaussian_head.mesh.surface import Refinement, Surface
from gaussian_head.mesh.tissue import calibrated_response


@pytest.fixture
def grid():
    i, j = np.indices((4, 4))
    points = np.c_[i.ravel(), j.ravel(), np.zeros(i.size)]
    a = np.arange(16).reshape(4, 4)[:-1, :-1].ravel()
    quads = a[:, None] + [0, 4, 5, 1]
    return Refinement(
        Surface(
            points,
            quads,
            points[quads, :2] * 0.25,
            np.full(len(a), 1001),
            np.array(["sheet"]),
            np.zeros(len(a), int),
            np.array(["all"]),
            np.ones((1, len(points)), "f4"),
        )
    )


def samples(ref):
    rest = ref.evaluate(ref.source.vertices)
    n = np.broadcast_to([0.0, 0.0, 1.0], rest.shape)
    return Planes(np.arange(len(rest)), rest, rest + n * 0.52, n, np.ones(len(n)))


def test_sparse_refinement_tracks_geometry_and_boundary(grid):
    B = stencil(grid)
    p = grid.source.vertices
    trial = p + np.random.default_rng(17).normal(size=p.shape)
    np.testing.assert_allclose(B @ trial, grid.evaluate(trial), atol=1.0e-11)
    np.testing.assert_allclose(B.sum(axis=1).A1, 1, atol=1.0e-11)


def test_robust_fit_pins_rows_and_ignores_normal_sign(grid):
    obs = samples(grid)
    fixed = grid.source.vertices[:, 0] == 0
    noisy = replace(
        obs,
        target_mm=obs.target_mm + 18 * obs.normal,
        confidence_area=obs.confidence_area * 0.18,
    )
    options = {"width_mm": 0.27, "scale_mm": 0.12, "iterations": 6}
    d = fit_cage(grid, [obs, noisy], fixed, **options)
    reverse = fit_cage(
        grid, [replace(obs, normal=-obs.normal), noisy], fixed, **options
    )
    np.testing.assert_allclose(d, reverse, atol=1.0e-9)
    assert not d[fixed].any() and not d[:, :2].any()
    # The observations are on the refined surface. Near the fixed edge
    # the cage itself must overshoot to place the samples on the plane.
    interior = obs.rest_mm[:, 0] > 1.0
    result = grid.evaluate(d)[interior, 2]
    assert np.median(result) == pytest.approx(0.52, abs=0.04)
    assert np.mean(np.abs(result - 0.52)) < 0.045
    smooth = fit_cage(
        grid, [obs], fixed, reference_cage_mm=grid.source.vertices, **options
    )
    assert np.isfinite(smooth).all()


def test_refuse_unregistered_stale_or_degenerate_observations(grid):
    a = samples(grid)
    fixed = np.zeros(len(grid.source.vertices), bool)
    for bad in (
        replace(a, rest_mm=a.rest_mm + 0.1),
        replace(a, indices=a.indices + 1),
        replace(a, target_mm=a.target_mm * np.nan),
        replace(a, normal=a.normal * 2),
        replace(a, confidence_area=-a.confidence_area),
        replace(a, indices=a.indices.astype(float)),
    ):
        with pytest.raises(ValueError):
            fit_cage(grid, [bad], fixed)
    for bad in (
        {"iterations": False},
        {"width_mm": -1},
        {"scale_mm": 0},
        {"reference_cage_mm": a.rest_mm},
        {"anchor": np.nan},
    ):
        with pytest.raises(ValueError):
            fit_cage(grid, [a], fixed, **bad)
    with pytest.raises(ValueError):
        fit_cage(grid, [a], ~fixed)


def test_perspective_matches_shifted_real_rays_with_nonzero_pivot():
    W = np.array(
        [[0.8, 0, 0.6, -5], [0, 1, 0, 8], [-0.6, 0, 0.8, 1900], [0, 0, 0, 1.0]]
    )
    K = np.array([[3000, 0, 282], [0, 3000, 329], [0, 0, 1.0]])
    o = np.array([11.0, -13.0, 8.0])
    pts = np.array([[1.0, 2.0, 7.0], [-50.0, 15.0, -90.0], [14.0, -42.0, -68.0]])
    camera = pinhole(W, K, o, 640)
    mat = camera_matrix(camera)
    world = similarity(o)
    p = pts @ world[:3, :3].T + world[:3, 3]
    local = (p - mat[:3, 3]) @ mat[:3, :3]
    projection = (
        local[:, :2]
        / (-local[:, 2:])
        * [1.0, -1.0]
        * camera["distance"]
        / camera["span"]
    )
    projection += 0.5 + np.array(camera["shift"]) * [-1, 1]
    target = (pts @ W[:3, :3].T + W[:3, 3]) @ K.T
    np.testing.assert_allclose(
        640 * projection, target[:, :2] / target[:, 2:], atol=1.0e-8
    )
    for bad in ({"distance": 0}, {"shift": [2, 0]}, {"shift": [0, np.nan]}):
        with pytest.raises(ValueError):
            camera_matrix(camera | bad)
    K[1, 1] *= 0.9
    with pytest.raises(ValueError):
        pinhole(W, K, o, 640)


def test_shared_sensor_mid_band_and_independent_sharp_sample():
    ones = np.ones(4)
    fine = SimpleNamespace(precise=np.array([0.0, 1.0, 0.0, 1.0]), redness=0.18 * ones)
    skin = SimpleNamespace(support=np.array([0.0, 0.0, 1.0, 0.0]), high=-0.1 * ones)
    samples = [None, None, ones * 0.16, ones * 0.2, None, None, None, fine, skin]
    dye, red = sensor_pigment(samples, np.array([0.0, 0.0, 0.0, 1.0]), ones * 0, ones)
    assert dye[0] == red[0] == 0
    assert -0.26 < dye[1] < dye[3] < 0 < dye[2] < 0.115
    assert (np.abs(red) <= 0.088).all()


def test_pigment_and_lip_response_do_not_repaint_other_tissues():
    skin = np.array([True, False, True])
    fields = {"albedo": np.full((3, 3), 0.4, "f4"), "wrinkle": np.ones(3, "f4")}
    color = np.zeros((3, 3), "f4")
    color[0, 1] = np.log(0.5)
    config = {"pigment_log": color, "furrow_gain": np.array([0.2, 1.0, 0.0])}
    after = calibrated_response(fields, config, skin)
    assert after["albedo"][0, 1] == pytest.approx(0.2)
    np.testing.assert_array_equal(after["albedo"][1], fields["albedo"][1])
    np.testing.assert_array_equal(after["wrinkle"], fields["wrinkle"])
    assert after["furrow"][-1] == 0
    for key, value in (
        ("pigment_log", np.ones((3, 3))),
        ("furrow_gain", np.zeros(3)),
        ("wrinkle_gain", np.full(3, np.nan)),
        ("wet_delta", np.ones(5)),
    ):
        with pytest.raises(ValueError):
            calibrated_response(fields, {key: value}, skin)


def test_motion_channels_and_signed_independence():
    w = channels([-0.6, 0, 0, 0, 1, 0], [0.5, 0.9])
    assert w["blink_left"] == 1 and w["blink"] == w["blink_right"] == 0
    assert w["press"] == 0.3 and w["frown"] == 0 and w["smile"] == 0.9
    assert channels([0] * 6, [0, -0.7])["frown"] == 0.7
    with pytest.raises(ValueError):
        channels([0, 0, 0, 0, np.nan, 0], [0, 0])


def test_pose_hashes_and_sparse_skin_validation(tmp_path):
    file = tmp_path / "skin-motion.npz"
    ids = np.array([1, 3])
    names = ["neutral", "press"]
    values = {
        "names": names,
        "poses": ["n", "p"],
        "neutral": "a",
        "upper": np.array([[0.0] * 6, [-0.7, 0, 0, 0, 0, 0]]),
        "lower": np.zeros((2, 2)),
        "indices": ids,
        "occlusion": np.array([[0.0, 0.0], [0.3, 0.1]]),
    }

    def read(**change):
        np.savez(file, **(values | change))
        return load(
            file,
            {
                "skin-motion.npz": digest(file),
                "neutral.npz": "a",
                "poses/neutral.npz": "n",
                "poses/press.npz": "p",
            },
            names,
            4,
        )

    motion = read()
    skin = np.array([False, True, False, True])
    shade = dict(motion.fields(skin))
    assert list(shade) == ["press"]
    np.testing.assert_allclose(shade["press"], [0, 0.3, 0, 0.1])
    with pytest.raises(ValueError):
        dict(motion.fields(~skin))
    for bad in (
        {"indices": ids[::-1]},
        {"indices": ids + 1},
        {"indices": [1, 1]},
        {"neutral": "stale"},
        {"names": names[::-1]},
        {"poses": ["n", "stale"]},
        {"occlusion": values["occlusion"] + 0.1},
        {"upper": np.ones((2, 6))},
    ):
        with pytest.raises(ValueError):
            read(**bad)
