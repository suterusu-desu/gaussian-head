"""Held seam calibration runs on CPU, including shape and split validation."""

from types import SimpleNamespace
import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.closure import closed_margin, measurements
from gaussian_head_actor.raw.aperture import measured_width, target_width, _terms, _refine
from gaussian_head_actor.raw.parent_pose import closed_upper, motion_sources, moving_upper
from gaussian_head_actor.raw.registration import drivers
from gaussian_head_actor.volumetric.context import file_sha256


def rig_and_views():
    lines, rings = [], []
    V = torch.zeros(53, 3)
    V[:, 2] = -60
    for side, center in enumerate((-9, 9)):
        ids = np.arange(26).reshape(2, 13) + 26 * side
        rings.append(ids)
        V[ids.ravel(), 0] = torch.linspace(-4, 4, 13).repeat(2) + center
        V[ids[0], 1] = -1.1
        V[ids[1], 1] = 0.6
        lines.append(np.column_stack((140 + center * 10 + np.arange(-40, 41, 5), np.full(17, 120))))

    def forward(e, g):
        posed = V.clone()
        for a, b in rings:
            posed[a, 1] += e[0]
            posed[b, 1] -= e[1]
        return posed, None, None

    groups = dict(
        skin_exterior=np.ones(53, dtype=bool), eyelid_keepabove=np.arange(53) < 52,
        eye_sockets=np.zeros(53, dtype=bool),
        **{k + "_brow_region": np.arange(53) == 52 for k in ("left", "middle", "right")},
    )
    cameras = np.tile(np.eye(4), (8, 1, 1))
    cameras[:, 2, 3] = 160
    views = dict(
        check=np.arange(8) >= 6,
        camera=cameras,
        K=np.array([[1000, 0, 140], [0, 1000, 120], [0, 0, 1.0]]),
        seam_conf=np.ones((8, 2)),
        seam_xy=np.tile(np.array(lines, dtype="f"), (8, 1, 1, 1)),
    )
    return SimpleNamespace(eye_rims=rings, G=groups, forward=forward), views


def test_contact_closes_physical_margins_without_lip_or_gaze_motion():
    rig, views = rig_and_views()
    source = np.zeros(383, "f")
    source[200:] = np.linspace(-1, 1, 183)
    g = np.zeros(2, "f")
    found = closed_margin(rig, views, source, g)
    v = rig.forward(found, g)[0]
    for top, bottom in rig.eye_rims:
        gap = v[bottom, 1] - v[top, 1]
        assert torch.all((gap >= 0) & (gap < 0.23))
    np.testing.assert_array_equal(source[200:], found[200:])
    assert not source[:200].any() and not g.any()
    views["seam_xy"][views["check"]] = np.nan
    np.testing.assert_array_equal(found, closed_margin(rig, views, source, g))
    views["seam_conf"][:2, 0] = 0
    with pytest.raises(ValueError, match="supported"):
        measurements(views)


def test_contact_archive_cannot_bind_to_changed_sources(tmp_path):
    capture = tmp_path
    tracks, measure = capture / "tracks", capture / "measure"
    tracks.mkdir()
    measure.mkdir()
    source, obs = tracks / "stereo1.npz", measure / "held1.npz"
    for k, size in enumerate((192, 240, 240, 240, 240), 1):
        np.savez(tracks / f"temporal{k}.npz", e=np.zeros((size, 383)), g=np.zeros((size, 2)), rest_e=np.zeros(383))
    for k in range(1, 5):
        count = 81 if k == 4 else 1
        np.savez(tracks / f"stereo{k}.npz", e=np.full((count, 383), k, "f"), g=np.full((count, 2), k),
                 rest_e=np.zeros(383))
    for k in range(5):
        count = 3 if k else 1152
        tag = f"held{k}" if k else "observations"
        np.savez(measure / f"{tag}.npz", index=np.arange(count), K=np.eye(3), camera=np.tile(np.eye(4), (count, 1, 1)))
    upper = np.linspace(-2, 2, 200, dtype="f")
    np.savez(capture / "glr729_landmarks.npz", valid=True)
    np.savez(tracks / "closure.npz", upper=upper, source=file_sha256(source), observation=file_sha256(obs),
             frames=np.array([401, 403]), moving=np.stack([upper, -upper]), motion_sources=motion_sources(capture))
    np.testing.assert_array_equal(closed_upper(capture), upper)
    with np.load(drivers(capture, "contact")) as data, np.load(drivers(capture, "predicted")) as old:
        expected = old["e"].copy()
        expected[[401, 403], :200] = np.stack([upper, -upper])
        expected[1152:1155, :200] = upper
        np.testing.assert_array_equal(data["e"], expected)
        np.testing.assert_array_equal(data["g"], old["g"])
        np.testing.assert_array_equal(np.flatnonzero(data["measured_margins"]), [401, 403, 1152, 1153, 1154])
        assert "measured_margins" not in old
        assert "neutral" in data
    np.savez(tracks / "temporal1.npz", e=0)
    with pytest.raises(ValueError, match="Different measurements"):
        moving_upper(capture)
    np.savez(obs, camera=np.eye(4))
    with pytest.raises(ValueError, match="Different blink"):
        closed_upper(capture)


def test_aperture_sign_survives_roll_reversed_order_and_scale():
    uv = np.zeros((4, 38, 2))
    uv[:, 13, 0] = [-26.0, 26.0, -13.0, 0.0]
    uv[:, 15:18, 1] = [[3], [3], [1.5], [1.5]]
    uv[:, 15, 1] = -500  # a single mistracked landmark
    phi = 0.3
    rot = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    gap = measured_width(uv @ rot + [430, 314], np.ones(38, bool))
    np.testing.assert_allclose(gap[:3], 3.0)
    assert np.isnan(gap[3])
    with pytest.raises(ValueError, match="38 GLR"):
        measured_width(uv, np.zeros(38, bool))


def test_partial_releases_are_local_to_the_take_side_and_split():
    n = 23
    gap = np.tile([2.8, 10.0], (n, 1))
    blink = np.zeros_like(gap, dtype=bool)
    blink[4:14, 0] = True
    blink[18, 0] = True
    take = np.arange(n) >= 14
    check = np.arange(n) < 4
    width = target_width(gap, blink, take, check)
    assert not width[:4].any() and not width[14:16].any() and not width[:, 1].any()
    assert 0.1 < width[9, 0] < 0.6 < width[18, 0]
    assert width[17, 0] > 1.0 and width[20, 0] > 1.0 and not width[21:].any()
    gap[18] = np.nan
    assert not target_width(gap, blink, take, check)[18].any()


def test_3d_apposition_respects_bounds_and_a_visible_slit():
    a, b = np.arange(22).reshape(2, 11)
    points = np.zeros((22, 3))
    points[:, 0] = np.tile(np.linspace(-11, 11, 11), 2)
    points[b, 1] = 4
    basis = np.zeros((22, 3, 200))
    basis[a, 1, 0] = 1
    basis[b, 1, 1] = -1
    cam = np.column_stack([np.diag([4000.0, 4000.0, 1.0]), [0, 0, 1000]])
    line = np.column_stack([np.linspace(-46, 46, 17), np.full(17, 8)])
    for target in (0.19, 2.5):
        terms = _terms(points, basis, (a, b), cam, line, target, 1)
        answer = _refine(np.zeros(200), np.eye(200) * 0.001, [terms], np.array([target]))
        assert answer.dtype == np.float32 and np.max(abs(answer)) <= 3.5
        assert abs(4 - answer[:2].sum() - target) < 0.03 and not answer[2:].any()
