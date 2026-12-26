"""Synthetic CPU checks for the level-two GNM guide to fresh-cage solve."""

import numpy as np
import pytest

from gaussian_head_actor.raw.surface_transfer import _limit, _subdivide, supported_displacement, transfer_surface


def grid(side):
    y, x = np.indices((side, side))
    x, y = [(c.ravel() - side // 2) * 3. for c in (x, y)]
    v = np.column_stack((x, y, (x * x + y * y) / 250.))
    a = np.arange(len(v)).reshape(side, side)[:-1, :-1].ravel()
    return v, np.column_stack((a, a + 1, a + side + 1, a + side))


@pytest.fixture
def cage():
    v, q = grid(21)
    actor = dict(v=v.astype("f"), residual=np.ones_like(v, dtype="f"),
                 basis=np.arange(15.), joints=np.ones((4, 3)))
    model = dict(triangles=np.vstack((q[:, :3], q[:, [2, 3, 0]])))
    x, y = v[:, :2].T
    groups = dict(skin_exterior=np.ones(len(v), bool), hockey_mask=abs(x) < 30,
                  left_temple_region=x < -24, right_temple_region=x > 24,
                  forehead_region=y < -21, ears=abs(x) > 28, eyes=y == -15,
                  eye_sockets=(y == -12) & (abs(x) > 8), upper_lip=y == 15,
                  lower_lip=y == 18, mouth_sock=y == 21)
    first, q1 = _subdivide(q, len(v))
    second, q2 = _subdivide(q1, first.shape[0])
    B = second @ first
    dense = B @ v
    return actor, model, groups, B, dense, q2


def test_catmull_clark_order_and_stencils():
    v, q = grid(3)
    B, children = _subdivide(q, len(v))
    np.testing.assert_allclose(B.sum(1).A1, 1.)
    np.testing.assert_array_equal(children[:2], [[0, 9, 21, 10], [1, 12, 21, 9]])
    actual = B @ v
    np.testing.assert_allclose(actual[0], .75 * v[0] + .125 * (v[1] + v[3]))
    np.testing.assert_allclose(actual[9], .5 * (v[0] + v[1]))
    np.testing.assert_allclose(actual[21], v[q[0]].mean(0))
    np.testing.assert_allclose(actual[12], (v[1] + v[4] + actual[21] + actual[22]) / 4)
    np.testing.assert_allclose(B.toarray()[4] * 64, [1, 6, 1, 6, 36, 6, 1, 6, 1])


def test_only_descendant_detail_in_guide_moves_cage_and_residual(cage, tmp_path):
    actor, model, groups, _, dense, q2 = cage
    v = actor["v"].copy()
    path = tmp_path / "surface.npz"
    # A transformed, otherwise identical guide must not move the subject.
    rotation = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    cloud = dense[::43]
    for offset in (0., 1.):
        guide = dense.copy()
        guide[len(v):, 2] += offset * np.exp(-np.sum(guide[len(v):, :2] ** 2, axis=1) / 100.)
        np.savez(path, vertices=1.2 * guide @ rotation + [6, 10, -4], quads=q2)
        result, report = transfer_surface(actor, model, groups, path, cloud)
        assert report["scale"] == pytest.approx(1 / 1.2, abs=.01)
        if not offset:
            np.testing.assert_allclose(result["v"], v, atol=1e-6)
            continue
        assert result["v"][len(v) // 2, 2] > .2
        assert report["guide_normal_mae_mm"][1] < report["guide_normal_mae_mm"][0]
        assert result["v"].dtype == actor["v"].dtype
        assert result["joints"] is actor["joints"] and result["basis"] is actor["basis"]
        np.testing.assert_array_equal(actor["v"], v)
        np.testing.assert_allclose(result["residual"], 1. + (result["v"] - v))
        for name, mask in groups.items():
            if name in {"skin_exterior", "hockey_mask"}:
                mask = ~mask
            np.testing.assert_array_equal(result["v"][mask], v[mask])


def test_protected_geometry_cannot_bias_fit_and_fresh_evidence_wins(cage, tmp_path):
    actor, model, groups, B, dense, q2 = cage
    path = tmp_path / "surface.npz"
    guide = dense.copy()
    guide[:, 2] += np.exp(-np.sum(dense[:, :2] ** 2, axis=1) / 90.)
    centre = len(actor["v"]) // 2
    np.savez(path, vertices=guide, quads=q2)
    matched, report = transfer_surface(actor, model, groups, path, guide)
    assert report["capture_normal_mae_mm"][1] < report["capture_normal_mae_mm"][0]
    constrained, _ = transfer_surface(actor, model, groups, path, dense)
    assert 0 < constrained["v"][centre, 2] < matched["v"][centre, 2] / 2
    leaked = B @ (groups["eye_sockets"] | groups["upper_lip"]).astype(float)
    guide[:, 2] += 30. * leaked
    np.savez(path, vertices=guide, quads=q2)
    again, _ = transfer_surface(actor, model, groups, path, dense)
    np.testing.assert_array_equal(again["v"], constrained["v"])


def test_reject_mismatched_topology_units_and_missing_fresh_support(cage, tmp_path):
    actor, model, groups, _, dense, q2 = cage
    path = tmp_path / "surface.npz"
    corrupt = dense.copy()
    corrupt[-1, 2] = np.nan
    for verts, quads, error in [(dense, q2[::-1], "topology"), (dense * .001, q2, "units"),
                                 (corrupt, q2, "finite"), (dense[1:], q2, "vertices")]:
        np.savez(path, vertices=verts, quads=quads)
        with pytest.raises(ValueError, match=error):
            transfer_surface(actor, model, groups, path, dense)
    np.savez(path, vertices=dense, quads=q2)
    with pytest.raises(ValueError, match="fresh"):
        transfer_surface(actor, model, groups, path, dense + 100.)
    broken = model["triangles"].copy()
    broken[-1] = broken[-1][::-1]
    with pytest.raises(ValueError, match="paired"):
        transfer_surface(actor, dict(triangles=broken), groups, path, dense)


def test_safety_limiter_recovers_positive_area_and_preserves_untouched_points():
    v = np.array([[0., 0., 0.], [0., 1., 0.], [1., 0., 0.], [10., 10., 0.]])
    delta = np.zeros_like(v)
    delta[1, 1] = -2.
    delta[3, 2] = .3
    result = _limit(v, np.array([[0, 1, 2]]), delta)
    assert .55 < 1 + result[1, 1] < 1.
    assert result[3, 2] == .3


def test_depth_support_damps_only_contradicted_motion_near_the_guide():
    v, q = grid(21)
    v[:, 2] = 0.
    faces = np.vstack((q[:, :3], q[:, [2, 3, 0]]))
    region = v[:, 0] < -3.
    groups = dict(hockey_mask=region, skin_exterior=np.ones(len(v), bool))
    n = np.tile([0., 0., 1.], (len(v), 1))
    disp = np.full(len(v), -1.)
    for depth, expected in [(0., 0.), (1., 0.), (-.5, -.5), (-1., -1.), (-1.5, -1.)]:
        shift = supported_displacement(v, faces, groups, n, disp, v + depth * n)
        np.testing.assert_allclose(shift[region, 2], expected, atol=1.e-6)
        np.testing.assert_allclose(shift[v[:, 0] > 15., 2], -1., atol=1.e-6)
    with pytest.raises(ValueError, match="Insufficient"):
        supported_displacement(v, faces, groups, n, disp, np.repeat(v[:1], 20, axis=0))


def test_requested_guide_survives_the_actual_skin_resampling_path():
    from gaussian_head_actor.volumetric.train.freespace import separate_hair_ears_and_resample_skin

    # A camera sees a planar surface. All volumetric centres are 2 mm behind it.
    v, q = grid(15)
    v[:, 2] = -80.
    v = v.astype("f")
    faces = np.vstack((q[:, :3], q[:, [2, 3, 0]]))
    groups = dict(hockey_mask=np.ones(len(v), bool), skin_exterior=np.ones(len(v), bool),
                  ears=np.zeros(len(v), bool))
    count = len(faces)
    xyz = v[faces].mean(1) - np.array([0., 0., 2.], dtype="f")
    cloud = dict(rest=v, x=xyz, kind=np.zeros(count, int), face=np.arange(count),
                 o=np.full(count, .8), s=np.ones((count, 3)), H=np.zeros((count, 15, 3)),
                 q=np.tile([1., 0., 0., 0.], (count, 1)), bary=np.full((count, 3), 1 / 3),
                 c=np.tile([.7, .5, .3], (count, 1)))
    W = np.eye(4)[None]
    W[0, 2, 3] = 300.
    K = np.array([[[70., 0., 32.], [0., 70., 32.], [0., 0., 1.]]])
    rgb = np.full((1, 64, 64, 3), [180, 110, 85], dtype=np.uint8)
    args = (cloud, faces, groups, np.array([0]), np.array([len(v) - 1]), W, K, rgb)
    original = separate_hair_ears_and_resample_skin(*args)
    guided = separate_hair_ears_and_resample_skin(*args, skin_observations=v)
    assert np.median(original["rest"][:, 2] - v[:, 2]) < -1.
    np.testing.assert_array_equal(guided["rest"], v)
    assert len(guided["x"]) > 0
    np.testing.assert_allclose(guided["x"][:, 2], -80., atol=2e-5)
