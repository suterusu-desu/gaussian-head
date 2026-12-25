# SPDX-License-Identifier: MIT
"""Synthetic calibration and preservation checks for the neutral lip banks."""

import hashlib
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gaussian_head.mesh import lip_form
from gaussian_head.mesh.rig import Registration
from gaussian_head.mesh.surface import Refinement, Surface
from gaussian_head.mesh.vermilion import tracks


def _fixture(frame, scale):
    # An annular region on a flat disk, with a separate mock upper arch
    # behind it. Rings 0--2 represent the lining, cut and outer lip track.
    n = 24
    angle = np.arange(n) * 2 * np.pi / n
    points = []
    quads = []
    for row, (rx, ry) in enumerate(
        ((14, 0.2), (17, 0.4), (18, 0.6), (21, 7), (72, 60))
    ):
        points.extend(zip(rx * np.cos(angle), ry * np.sin(angle), [-55] * n))
        if row:
            for j in range(n):
                a, b = row * n + j, row * n + (j + 1) % n
                quads.append([a - n, a, b, b - n])
    center = len(points)
    points.append([0, 0, -55])
    for j in range(0, n, 2):
        quads.append([center, j, j + 1, (j + 2) % n])
    points.extend(
        [[-2, -4.25, -51.25], [2, -4.25, -51.25], [2, -4.25, 8.75], [-2, -4.25, 8.75]]
    )
    quads.append(list(range(center + 1, center + 5)))
    points = np.array(points)
    ids = np.arange(len(points))
    groups = {
        "skin": ids <= center,
        "skin_exterior": (ids >= n) & (ids < center),
        "mouth_sock": (ids < n) | (ids == center),
        "upper_lip": (ids // n == 2) & (points[:, 1] <= 0),
        "lower_lip": (ids // n == 2) & (points[:, 1] > 0),
        "upper_teeth_and_gums": ids > center,
    }
    mesh = Surface(
        frame.from_upright(scale * points),
        np.array(quads),
        np.zeros((len(quads), 4, 2)),
        np.full(len(quads), 1001),
        np.array(["skin"]),
        np.zeros(len(quads), int),
        np.array(list(groups)),
        np.array(list(groups.values()), float),
    )
    return mesh, Refinement(mesh, 2).build()


def _probe(path, frame, scale, yaw, delta):
    # Project a parallel offset plane into a rotated pinhole camera.
    rotation = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
    w = np.eye(4)
    w[:3, :3] = rotation @ frame.upright_axes.T
    translation = np.array([0, 0, 250.0]) * scale
    w[:3, 3] = translation - w[:3, :3] @ frame.from_upright(np.zeros(3))
    k = np.array([[420.0, 0, 160], [0, 420, 160], [0, 0, 1]])
    pixels = np.stack(np.mgrid[:320, :320][::-1], -1) + 0.5
    directions = np.dstack([pixels, np.ones(pixels.shape[:2])]) @ np.linalg.inv(k).T
    axis = rotation[:, 2]
    depth = ((-55 + delta) * scale + axis @ translation) / (directions @ axis)
    full = np.ones_like(depth, dtype="f4")
    np.savez(
        path,
        W=w,
        K=k,
        depth=depth.astype("f4"),
        alpha=full,
        skin=full,
        sigma=0.2 * full * scale,
    )


@pytest.mark.parametrize("scale,angle", [(1.0, 0.0), (1.26, 32.0)])
def test_lip_form_registered_and_scaled(tmp_path, scale, angle):
    rotation = Rotation.from_euler("z", angle, degrees=True).as_matrix()
    frame = Registration(rotation, np.array([55.0, -12.0, 37.0]))
    cage, surface = _fixture(frame, scale)
    for i, yaw in zip(lip_form.VIEWS, [0, 20, -20, 30, -30], strict=True):
        _probe(tmp_path / f"{i:03}.npz", frame, scale, yaw, -0.6 if i == 5 else 0.28)
    d, stats = lip_form.solve(surface, cage, frame, tmp_path)
    json.dumps(stats, allow_nan=False)
    assert (
        stats["views"][0]["sha256"]
        == hashlib.sha256((tmp_path / "000.npz").read_bytes()).hexdigest()
    )
    assert stats["changed"] > 0
    moved = d @ frame.upright_axes / scale
    np.testing.assert_allclose(moved[:, :2], 0, atol=1e-10)
    assert abs(moved[:, 2].max() - 0.28) < 0.01
    assert not d[np.concatenate(tracks(cage, frame))].any()
    assert not d[surface.group("skin_exterior") <= 0.5].any()
    assert not d[abs(frame.upright(surface.vertices)[:, 1]) < 0.8 * scale].any()


def test_invalid_coverage_does_not_create_a_lip():
    empty = np.full((18, 23), np.nan)
    supported = np.zeros_like(empty)
    with pytest.raises(ValueError, match="coverage"):
        lip_form._field([supported, supported, empty, empty, empty])
    with pytest.raises(ValueError, match="disagree"):
        lip_form._field([supported + 8] * 5)


def test_profile_camera_rejected(tmp_path):
    frame = Registration(np.eye(3), np.zeros(3))
    _probe(tmp_path / "side.npz", frame, 1.0, 75.0, 0.25)
    with (
        np.load(tmp_path / "side.npz") as probe,
        pytest.raises(ValueError, match="frontal"),
    ):
        lip_form._observe(probe, frame, np.zeros(3), 1.0, np.zeros_like(lip_form.X))
