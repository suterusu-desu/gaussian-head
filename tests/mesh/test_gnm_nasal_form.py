# SPDX-License-Identifier: MIT
"""A synthetic, front-facing patch and five calibrated pinholes."""

import json

import numpy as np
import pytest

from gaussian_head.mesh.deform import digest
from gaussian_head.mesh.nasal_form import _estimate, solve
from gaussian_head.mesh.rig import Registration
from gaussian_head.mesh.surface import Surface


def patch():
    y, x = np.mgrid[-20:21:2, -20:21:2]
    v = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    v[len(v) // 2, 2] = -0.1
    start = np.arange(len(v)).reshape(x.shape)[:-1, :-1].ravel()
    q = start[:, None] + np.array([0, 21, 22, 1])
    names = np.array(
        [
            "skin_exterior",
            "nose_region",
            "mouth_sock",
            "upper_lip",
            "lower_lip",
            "eye_sockets",
            "eyelid_thickness",
            "upper_teeth_and_gums",
        ]
    )
    groups = np.zeros((len(names), len(v)))
    groups[:2] = 1
    groups[np.arange(2, 7), np.arange(2, 7) + len(v) // 2 - 21] = 1
    groups[-1, [0, -1]] = 1
    s = Surface(
        v,
        q,
        np.zeros((len(q), 4, 2)),
        np.full(len(q), 1001),
        np.array(["face"]),
        np.zeros(len(q), int),
        names,
        groups,
    )
    s.validate()
    return s


def probes(tmp_path, repeated=False, skin=1.0):
    frame = Registration(np.diag([1.0, -1.0, -1.0]), np.zeros(3))
    surface, cage = patch(), patch()
    cage.vertices[[0, -1], 2] = [-30, 30]
    k = np.array([[200.0, 0, 96], [0, 200, 96], [0, 0, 1]])
    ones = np.ones((192, 192))
    for i, (x, y) in zip(
        [0, 1, 2, 9, 12], [(0, 0), (5, 0), (-5, 0), (0, 5), (0, -5)], strict=True
    ):
        w = np.eye(4)
        w[:3, 3] = [0, 0, 100] if repeated else [x, y, 100]
        np.savez(
            tmp_path / f"{i:03}.npz",
            W=w,
            K=k,
            depth=99.6 * ones,
            sigma=0.4 * ones,
            alpha=ones,
            skin=skin * ones,
            hair=0 * ones,
        )
    return surface, cage, frame, tmp_path


def test_front_relief_is_bounded_and_leaves_apex_and_masks_intact(tmp_path):
    args = probes(tmp_path)
    s = args[0]
    before = s.vertices.copy()
    delta, info = solve(*args)
    json.dumps(info, allow_nan=False)
    assert info["inputs"] == {
        str(p.resolve()): digest(p) for p in tmp_path.glob("*.npz")
    }
    assert info["apex"] == len(before) // 2
    assert 0.2 < info["peak_mm"] <= 0.78 * 0.46
    assert np.min(delta[:, 2]) < -0.2 and np.max(delta[:, 2]) == 0
    fixed = (abs(before[:, 0]) >= 11) | (before[:, 1] >= 8) | s.groups[2:7].any(0)
    fixed[info["apex"]] = True
    np.testing.assert_array_equal(delta[fixed], 0)
    np.testing.assert_array_equal(s.vertices, before)


def test_repeated_or_unsupported_views_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="Repeated probe centre"):
        solve(*probes(tmp_path, repeated=True))
    with pytest.raises(ValueError, match="Missing reliable skin"):
        solve(*probes(tmp_path, skin=0.1))


def test_two_cameras_must_support_the_same_sheet():
    p = np.zeros((1, 3))
    n = np.array([[0.0, 0.0, 1.0]])
    samples = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -0.4, 1.0], (16, 1))
    camera = np.arange(len(samples)) % 2
    with pytest.raises(ValueError, match="multiview"):
        _estimate(p, n, samples, camera * 0)
    samples[camera == 1, 5] = -1
    with pytest.raises(ValueError, match="multiview"):
        _estimate(p, n, samples, camera)
    samples[:, 5] = 1
    samples[-1, 6] = 15
    displacement, supported = _estimate(p, n, samples, camera)
    assert supported == 1 and -0.32 < displacement[0] < -0.30
