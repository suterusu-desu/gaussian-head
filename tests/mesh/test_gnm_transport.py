"""Negative controls for the eye, dental and lid transport contracts."""

import numpy as np
import pytest
from scipy.sparse import eye
from scipy.spatial.transform import Rotation

from gaussian_head.mesh.aperture import (
    evert,
    observe_fold,
    posed_center,
    posterior_envelope,
    seat_envelope,
)
from gaussian_head.mesh.native_audit import optical_transport
from gaussian_head.mesh.rig_contact import (
    ContactFit,
    blink_controls,
    common_bind,
    graph,
)
from gaussian_head.mesh.studio import optical_aperture


def test_openxr_lids_do_not_imply_an_inactive_mouth():
    assert blink_controls(0.25) == (0.25, 0.25)
    assert blink_controls([0.4, 0]) == (0.4, 0)
    for bad in (np.nan, (0,), (0, 1.01), (0, -0.1), [0, 0, 0]):
        with pytest.raises(ValueError):
            blink_controls(bad)
    fit = ContactFit.__new__(ContactFit)
    steps = []
    fit._orbit = lambda p, s, b: steps.append((s, b))
    fit._oral = lambda p, jaw, smile: steps.append((jaw, smile))
    fit._relax = lambda p: 0
    # No populated fit fields for a seal or blink isolation. Guessing either
    # based on the inactive jaw would fail or wipe the unrelated expression.
    raw = np.arange(30, dtype=float).reshape(-1, 3)
    fitted, _ = fit.solve(raw, jaw=0, smile=0, blink=(0.71, 0.23))
    np.testing.assert_array_equal(fitted, raw)
    assert fitted is not raw
    assert steps == [("left", 0.71), ("right", 0.23), (0, 0)]
    with pytest.raises(ValueError, match="pure blink"):
        fit.solve(raw, jaw=0, smile=0.1, blink=1, isolate_blink=True)
    with pytest.raises(ValueError, match="closed seam"):
        fit.solve(raw, jaw=0.7, smile=0, blink=0.6, seal_lips=True)


def test_oral_profile_adds_bind_correction_without_replacing_pca():
    # Eight square section loops plus three independent, asymmetric sets of
    # dental and lingual landmarks. Exercise the actual profile without a GNM.
    tube = np.arange(64).reshape(8, 8)
    quads = np.stack(
        (tube[:-1], np.roll(tube[:-1], -1, 1), np.roll(tube[1:], -1, 1), tube[1:]),
        axis=2,
    ).reshape(-1, 4)
    xyz = np.random.default_rng(14).normal(size=(76, 3))
    phi = np.arange(8) * (np.pi / 4)
    xyz[:8] = np.stack([20 * np.cos(phi), 10 * np.sin(phi), 0 * phi], axis=1)
    xyz[64:68, 2] = [-30, -10, 10, 30]
    ids = np.arange(len(xyz))
    fit = ContactFit.__new__(ContactFit)
    fit.rest = xyz
    fit.edges = graph(quads, len(xyz))
    fit.average = eye(len(xyz))
    fit.groups = {
        "skin_exterior": ids < 8,
        "mouth_sock": (ids >= 8) & (ids < 64),
        "upper_teeth_and_gums": (ids >= 64) & (ids < 68),
        "lower_teeth_and_gums": (ids >= 68) & (ids < 72),
        "tongue": ids >= 72,
        "lower_lip": ids < 4,
    }
    gesture = np.zeros_like(xyz)
    gesture[64:68] += [0.01, 0.02, 0.03]
    gesture[68:72] += [0.3, -2.1, 1.3]
    gesture[72:] = [[0, 0, -18], [1, 2, -9], [0, 3, -4], [0, 2, 2]]
    for scale in (0.73, 1.25):
        fit.rest = xyz * scale + [9, 12, -8]
        neutral = fit.rest.copy()
        posed = neutral + gesture * scale
        fit._oral(neutral, 0, 0)
        fit._oral(posed, 0, 0.75)
        np.testing.assert_allclose(
            (posed - neutral)[64:], gesture[64:] * scale, atol=1e-12
        )


def test_one_bind_repairs_a_moving_fold_without_editing_the_motion():
    from gaussian_head.mesh._support.untangle import find_self_intersections

    # Two nonadjacent triangles in one folded component, the last vertex
    # is a support outside these faces. Only the moving pose is in contact.
    points = np.array(
        [
            [-2, -1, 0],
            [2, -1, 0],
            [0, 2, 0],
            [-1, 0, -2],
            [1, 0, -2],
            [0, 1, -0.5],
            [0, 1, -2],
        ],
        float,
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    shift = np.zeros_like(points)
    shift[5, 2] = 1
    adj = np.eye(7)
    adj[5, :] = adj[6, :]
    same = np.zeros(7, int)
    samples = [np.zeros_like(shift), shift]
    assert find_self_intersections(points + shift, faces)["count"] == 1
    saved = points.copy()
    correction = common_bind(points, faces, adj, same, samples)
    np.testing.assert_array_equal(points, saved)
    assert correction[5, 2] < -0.5
    before, after = (points + delta + correction for delta in samples)
    for pose in (before, after):
        assert find_self_intersections(pose, faces)["count"] == 0
    np.testing.assert_allclose(after - before, shift, atol=1e-12)
    with pytest.raises(ValueError, match="Inter-component"):
        common_bind(points, faces, adj, np.arange(7) >= 3, samples)
    with pytest.raises(ValueError, match="No common"):
        common_bind(points, faces, np.eye(7), same, samples)


def test_optics_follow_an_independent_inner_globe_even_under_roll():
    axis = np.concatenate([np.eye(3), -np.eye(3)])
    rest = np.vstack((axis * 0.010, axis * 0.012))
    rest[6, 0] += 0.001
    inner, outer = np.arange(6), np.arange(6, 12)
    rot = Rotation.from_euler("zyx", [12, -7, 3], degrees=True)
    posed = rot.apply(rest) + [0.01, 0.002, 0.003]
    pivot = np.array([0.00035, -0.001, 0])
    np.testing.assert_allclose(
        posed_center(rest, posed, pivot), rot.apply(pivot) + [0.01, 0.002, 0.003]
    )
    with pytest.raises(ValueError):
        posed_center(rest, posed * 2, pivot)
    stats = optical_transport(rest, posed, inner, outer, axis, rot.apply(axis))
    assert stats["rotation_deg"] > 11 and stats["normal_deg"] < 1e-6
    with pytest.raises(ValueError, match="normal"):
        optical_transport(rest, posed, inner, outer, axis, axis)
    smaller = rest.copy()
    smaller[inner] *= 0.5
    with pytest.raises(ValueError, match="Inner eye"):
        optical_transport(rest, smaller, inner, outer, axis, axis)
    posed[6, 0] -= 0.0003
    with pytest.raises(ValueError, match="Wet shell"):
        optical_transport(rest, posed, inner, outer, axis, rot.apply(axis))
    aperture = optical_aperture(rest[outer] * 1000, 5.0)
    np.testing.assert_array_equal(aperture, [1, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="radius"):
        optical_aperture(rest, 0)


def test_fold_requires_a_photographic_signal():
    y, x = np.indices((260, 360))
    u, v = (x - 180) / 65, (y - 150) / 65
    trace = -1.08 + 0.12 * u**2 - 0.09 * u
    gray = (
        180
        - 100 * np.exp(-(((v - trace) / 0.025) ** 2))
        - 115 * np.exp(-(((v - trace - 0.4) / 0.04) ** 2))
    )
    track = observe_fold(gray.astype("f4"), [180, 150], 65, 1)
    assert track["visible_fraction"] > 0.9
    np.testing.assert_allclose(
        track["coefficients"], [0, 0.12, -0.09, -1.08], atol=0.01
    )
    with pytest.raises(ValueError, match="reliable fold"):
        observe_fold(np.full_like(gray, 180, dtype="f4"), [180, 150], 65, 1)
    with pytest.raises(ValueError, match="framing"):
        observe_fold(gray, [180, 150], 5, 1)
    pole = np.tile([0, 0, 0.5], (10, 1))
    pole[-1, 0] = 2
    open_lid = evert(pole, np.arange(10) < 9, 0)
    np.testing.assert_allclose(evert(pole, np.arange(10) < 9, 1), 0.45 * open_lid)
    assert open_lid[0, 2] > 0 and not open_lid[-1].any()


def test_seat_correction_is_local_and_keeps_full_closure_fixed():
    points = np.zeros((5, 4, 3))
    points[:, :, 0] = [0, 0.3, 0.2, 12]
    points[:, 0, 2] = [0.20, 0.10, 0.22, 0.15, 0.18]
    points[:, 1, 1] = np.arange(5) * 0.2
    ids = np.array([0, 1])
    skin = np.array([1, 1, 0, 1.0])
    dz, travel = posterior_envelope(points, ids, skin)
    assert travel.min() >= 0.0079 and not dz[-1].any() and not dz[:, 2:].any()
    camera = np.array([0, 0, 1.0])
    skull = np.array([0, -0.28, 0.96])
    shift = seat_envelope(points, ids, skin, skull, camera)
    adjusted = points - shift[:, :, None] * camera
    assert not shift[-1].any() and not shift[:, 2:].any()
    for axis in (skull, camera):
        assert (np.diff(adjusted[:, ids], axis=0) @ axis).min() >= 0.012 - 1e-12
    with pytest.raises(ValueError, match="incompatible"):
        seat_envelope(points, ids, skin, -skull, camera)
    points[0, 0, 2] += 2
    with pytest.raises(ValueError, match="exceeds"):
        seat_envelope(points, ids, skin, skull, camera)
