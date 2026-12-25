# SPDX-License-Identifier: MIT
"""Exercise the shared tongue calibration without models, downloads or scans."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from gaussian_head.mesh.deform import recorded_mix
from gaussian_head.mesh.oral_bind import scale_tongue
from gaussian_head.mesh.provenance import digest
from gaussian_head.mesh.tongue import (
    CHANNELS,
    SWEEP,
    calibrate,
    controls,
    incisor_midpoint,
    interval,
    lift,
    sweep_sources,
)


def test_explicit_tongue_contract():
    data = controls([{"tongue_up": 0.5}, {"jaw_drop": 1, "tongue_right": 0.25}])
    assert data.shape == (2, 6)
    assert data[0, CHANNELS.index("tongue_up")] == 0.5
    assert data[1, CHANNELS.index("tongue_right")] == 0.25
    assert data[1, 0] == 1 and np.count_nonzero(data) == 3
    for bad in (
        [],
        {},
        [{}],
        [None],
        [{"smile": 1}],
        [{"tongue_out": v} for v in (0.2, 1.1)],
    ):
        with pytest.raises(ValueError):
            controls(bad)
    for value in (-1, np.nan, np.inf, "0.2", True):
        with pytest.raises(ValueError):
            controls([{"jaw_drop": value}])


def test_lift_checks_all_slots_and_uses_a_bounded_one_ring():
    average = csr_matrix([[0, 1, 0], [0.5, 0, 0.5], [0, 1, 0]])
    bounds = np.array([[[-6, -5, -4], [1, 4, 4]], [[-5, -6, -3], [-1, 4, 4]]], float)
    result = lift(average, bounds)
    np.testing.assert_array_equal(lift(average, bounds[::-1]), result)
    assert result[0] == -1.8 and result[0] < result[1] < result[2] < 0
    np.testing.assert_array_equal(lift(average, bounds[:1]), 0)
    with pytest.raises(ValueError, match="interval"):
        lift(average, np.full((1, 2, 3), np.nan))
    bounds[0, 0, 0] = -1.75
    with pytest.raises(ValueError, match="clearance"):
        lift(average, bounds)


def cavity():
    p = np.array([[-12, -4, -30], [12, -4, -30], [0, -4, 30]], dtype=float)
    vertices = np.vstack((p, p + [0, 9, 0], [[-1, 4.8, 0], [1, 3, 0], [0, 2.5, 1]]))
    faces = np.arange(9).reshape(3, 3)
    upper, lower, tongue = (np.arange(9) // 3 == k for k in range(3))
    return vertices, faces, upper, lower, tongue


def test_first_vertical_ray_hits_exclude_tongue_triangles():
    vertices, faces, upper, lower, tongue = cavity()
    seed = incisor_midpoint(vertices, upper, lower)
    assert seed == 0.5
    offsets = interval(vertices, faces, tongue, seed)
    np.testing.assert_allclose(
        offsets + vertices[tongue, 1], [[-4] * 3, [5] * 3], atol=2e-6
    )
    faces[0, 0] = 7
    with pytest.raises(ValueError, match="component"):
        interval(vertices, faces, tongue, seed)
    with pytest.raises(ValueError, match="opening"):
        incisor_midpoint(vertices, lower, upper)


def test_calibration_keeps_one_static_bind_and_rolls_back_unresolved_shapes():
    vertices, faces, upper, lower, tongue = cavity()
    previous = np.zeros_like(vertices)
    solved = []

    def solve(points, **_):
        solved.append(points + fit.oral_delta)
        if len(solved) == 4:
            raise ValueError("Unresolved cage contact")

    fit = SimpleNamespace(
        rest=vertices,
        groups={
            "upper_teeth_and_gums": upper,
            "lower_teeth_and_gums": lower,
            "tongue": tongue,
        },
        average=csr_matrix(np.ones((9, 9)) / 3),
        triangles=faces,
        oral_delta=previous,
        solve=solve,
        _oral=lambda points, jaw, smile: None,
    )
    step = tongue[:, None] * np.array([0.5, 1.2, 0.0])
    rig = SimpleNamespace(
        contact=fit,
        control=lambda channels: channels["tongue_left"],
        registration=SimpleNamespace(upright=lambda p: p),
        registered_pose=lambda x, turn: (vertices + step * x, 0),
    )
    observations = controls([{"jaw_drop": 0.7}, {"jaw_drop": 0.7, "tongue_left": 0.4}])
    change = calibrate(rig, observations)
    np.testing.assert_allclose(solved[1] - solved[0], 0.4 * step, atol=1e-12)
    assert change[0] < -1 and np.max(solved[1][tongue, 1]) <= 4.20001
    np.testing.assert_array_equal(fit.oral_delta[~tongue], 0)
    np.testing.assert_array_equal(fit.oral_delta[:, [0, 2]], 0)
    fit.oral_delta = previous
    with pytest.raises(ValueError, match="Unresolved"):
        calibrate(rig, observations)
    assert fit.oral_delta is previous
    np.testing.assert_array_equal(previous, 0)


def test_steering_is_bound_to_actor_and_actual_residual(tmp_path):
    rest = tmp_path / "rest.npz"
    np.savez(rest, actor=2)
    table = {}
    for i, name in enumerate(SWEEP):
        path = tmp_path / f"{name}.npz"
        np.savez(path, motion=i)
        vector = {"jaw_drop": 0.72}
        if i:
            vector["tongue_out"] = 0.5
        if i > 1:
            vector[f"tongue_{name}"] = 0.33
        table[name] = {
            "rest_sha256": digest(rest),
            "sha256": digest(path),
            "controls": vector,
        }
    record = tmp_path / "tongue.json"
    record.write_text(json.dumps(table), encoding="utf8")
    samples = sweep_sources(tmp_path, rest)
    assert len(samples) == 6
    for name, (source, amplitude, manifest) in samples.items():
        assert name == f"steer_{source.stem}" and manifest == record
        mix = recorded_mix(name, {"weights": {"jaw": amplitude}})
        assert mix == {"jaw": 0.72}
    for invalid in ({"jaw": 0}, {"jaw": np.nan}, {"jaw": 1, "smile": 1}):
        with pytest.raises(ValueError):
            recorded_mix("steer_up", {"weights": invalid})
    with pytest.raises(ValueError, match="Stale"):
        sweep_sources(tmp_path, tmp_path / "out.npz")
    table["left"]["controls"]["jaw_drop"] = 0.3
    record.write_text(json.dumps(table), encoding="utf8")
    with pytest.raises(ValueError, match="Inconsistent"):
        sweep_sources(tmp_path, rest)
    table["left"]["controls"]["jaw_drop"] = 0.72
    record.write_text(json.dumps(table), encoding="utf8")
    np.savez(tmp_path / "up.npz", motion=2)
    with pytest.raises(ValueError, match="Stale"):
        sweep_sources(tmp_path, rest)


def test_tongue_retraction_is_a_single_rest_edit():
    rng = np.random.default_rng(89)
    base, bind, motion = rng.normal(size=(3, 48, 3))
    active = np.arange(48) % 3 == 0
    limited = scale_tongue(bind, active, -0.25)
    np.testing.assert_array_equal(limited[active], -0.25 * bind[active])
    np.testing.assert_array_equal(limited[~active], bind[~active])
    np.testing.assert_allclose((base + motion + limited) - (base + limited), motion)
    for value in (-0.51, 1.1, True, np.inf, np.nan):
        with pytest.raises(ValueError):
            scale_tongue(bind, active, value)
    with pytest.raises(ValueError):
        scale_tongue(bind, active.astype(float), 0)
