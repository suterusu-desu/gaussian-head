"""Synthetic CPU measurements of expression and illumination, and stage boundary guards."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.appearance import _validate_model, schedule
from gaussian_head_actor.raw.appearance_calibration import (
    crease_profile,
    estimate_specular,
    find_glint,
    measure_lighting,
)
from gaussian_head_actor.raw.appearance_eyes import reflected_moments


def test_crease_profile_suppresses_uniform_tone_and_horizontal_gradient():
    values = np.tile(np.linspace(120, 203, 120)[None, :, None], (100, 1, 3))
    baseline = crease_profile(values)
    np.testing.assert_allclose(baseline, 0., atol=1e-4)
    values[51:54] -= 22.
    crease = crease_profile(values)
    assert np.argmax(crease.mean(1)) == 52
    assert crease[52].min() > 10.


def _reflection_fixture():
    frame = np.full((720, 720, 3), 32, dtype=np.uint8)
    axis = np.arange(720) + .5
    Y, X = np.meshgrid(axis, axis, indexing="ij")
    for col in (300, 420):
        dist = np.hypot(X - col, Y - 360)
        light = np.exp(-.5 * (dist / 1.35) ** 2)
        frame += (light[..., None] * [158, 190, 220]).astype(np.uint8)
    edges = []
    for col in (300, 420):
        x = np.linspace(col - 35, col + 35, 19)
        edges.append(np.stack([np.stack([x, np.full_like(x, y)], -1) for y in (346, 374)]))
    return frame, np.array(edges)


def test_capture_reflections_and_moment_gradients_exclude_check_poses():
    frame, edges = _reflection_fixture()
    detected, confidence = find_glint(frame, edges[0], 2.)
    np.testing.assert_allclose(detected, [300., 360.], atol=.1)
    assert confidence > .7
    n = 8
    W = np.repeat(np.eye(4)[None], n, axis=0)
    W[:, 2, 3] = 2000.
    K = np.repeat(np.array([[[4000., 0, 360], [0, 4000., 360], [0, 0, 1]]]), n, axis=0)
    obs = {
        "eye_xy": np.repeat(edges[None], n, axis=0),
        "glint_xy": np.full((n, 2, 2), np.nan), "glint_conf": np.zeros((n, 2)),
        "eye_closed": np.zeros((n, 2), dtype=bool),
    }
    obs["eye_closed"][1] = True
    check = np.arange(n) == 6

    def image(i):
        assert not check[i] and i != 1
        return frame

    seq = SimpleNamespace(check=check, observed=obs, image=image)
    cap = SimpleNamespace(W=W, K=K, sequence=seq)
    axes = np.tile([0., 0., -1.], (n, 2, 1))
    centers = np.tile([[-30., 0., 8.], [30., 0., 8.]], (n, 1, 1))
    geometry = (axes, centers, np.full((1, 2, 1), 8.), np.zeros((1, 2, 1)), axes, np.full(n, 2.))
    spec = estimate_specular(cap, geometry)
    assert spec["x"].shape == (13,) and spec["selected"].sum() == 12
    np.testing.assert_allclose(spec["pred"][0], [[300, 360], [420, 360]], atol=.1)
    light, witnesses = measure_lighting(cap, spec)
    assert set(witnesses) == {0, 2, 3, 4, 5, 7}
    assert light.shape == (1, 3, 36, 36)
    assert np.isfinite(light).all() and light[..., 17, 17].min() > light[..., 0, 0].max()
    flux = torch.zeros(720, 720, 3, requires_grad=True)
    cost = reflected_moments(witnesses[0][0], flux, torch.zeros_like(flux))
    cost.backward()
    assert cost.item() > 0 and flux.grad.abs().sum() > 0
    assert torch.isfinite(flux.grad).all()


def test_schedule_resumes_exact_boundary_and_enforces_topology():
    assert schedule("surface", "jaw", 51, {"strain": 220}) == {"surface": 51, "strain": 220, "jaw": 51}
    assert "light" not in schedule(lens_only=True)
    for kwargs in ({"start": "strain", "through": "lens"}, {"steps": 0}, {"counts": {"extra": 10}}):
        with pytest.raises(ValueError):
            schedule(**kwargs)
    parent = {"refined": True, "articulate": True, "dental": True, "aperture": True, "lens": True}
    _validate_model(parent, "light")
    _validate_model(parent, "surface", lens_only=True)
    with pytest.raises(ValueError, match="angular_integral"):
        _validate_model(parent, "surface")
    with pytest.raises(ValueError, match="later-stage"):
        _validate_model(parent, "articulate")
    actor = dict(parent, finish="skin", strain=10, jaw_material={"anchor": True})
    _validate_model(actor, "cervical", lens_only=True)
    actor["jaw_material"]["anchor"] = False
    with pytest.raises(ValueError, match="anchored"):
        _validate_model(actor, "cervical", lens_only=True)
