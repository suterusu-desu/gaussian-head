"""Synthetic screen-space enamel surfaces. No character assets or renderer required."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gaussian_head_actor.raw.arch_projection import ArchProjection


def dental_fixture():
    x = [-18., 18., 18., -18.]
    upper = np.array([x, [-12., -12., 0., 0.], [0.] * 4]).T
    lower = np.array([x, [18., 18., 7., 7.], [4.] * 4]).T
    # A far tooth can project below the upper incisors at an oblique angle.
    # Its enamel must not extend the incisal edge towards the lower arch.
    far = upper + [0, 6, 25]
    rest = np.vstack([upper, far, lower])
    basis = np.zeros((383, len(rest), 3), dtype="f")
    basis[201, 8:, 1] = 5
    quad = np.array([[0, 1, 2], [0, 2, 3]])
    tris = np.vstack([quad, quad + 4, quad + 8])
    up = np.arange(len(rest)) < 8
    W = np.eye(4)
    W[2, 3] = 100.
    K = np.array([[100., 0., 60.], [0., 100., 40.], [0., 0., 1.]])
    xy = np.zeros((478, 2))
    xy[33], xy[263] = (20, 5), (100, 5)
    xy[13], xy[14] = (60, 29), (60, 44)
    rows = dict(e=np.zeros((1, 383)), g=np.zeros((1, 2)), W=W[None], K=K[None], xy=xy[None])
    return (rest, basis, tris, up, ~up), rows


def test_division_tracks_exposed_arch_excludes_rear_crown_and_follows_jaw():
    args, rows = dental_fixture()
    projector = ArchProjection(*args)
    mid = projector.boundary(rows, 0)
    assert mid.shape == (120,)
    np.testing.assert_allclose(mid[50:70], 40 + .5 * 7 * 100 / 104)
    rows["e"][0, 201] = 1
    rows["g"][0] = [8., 19.]
    opened = projector.boundary(rows, 0)
    np.testing.assert_allclose(opened[50:70] - mid[50:70], .5 * 5 * 100 / 104)
    # A moving upper lip alone does not change which teeth are visible in the overlap.
    rows["xy"][0, 13, 1] -= 9
    rows["g"][0] = [-15., -7.]
    np.testing.assert_array_equal(opened, projector.boundary(rows, 0))
    rows["e"][0, 201] = 99.
    saturated = projector.boundary(rows, 0)
    np.testing.assert_allclose(saturated[50:70] - mid[50:70], .5 * 7.0 * 5 * 100 / 104)
    rows["xy"][0, 14] = rows["xy"][0, 13]
    assert projector.boundary(rows, 0) is None


def test_frontmost_incisor_owns_overbite_and_underbite():
    args, rows = dental_fixture()
    rows["e"][0, 201] = -2.0
    near_upper = ArchProjection(*args).boundary(rows, 0)
    assert near_upper[60] == pytest.approx(40., abs=.01)
    args[0][8:, 2] = -4
    near_lower = ArchProjection(*args).boundary(rows, 0)
    assert near_lower[60] == pytest.approx(40. - 3 * 100 / 96, abs=.01)


def test_oblique_camera_uses_projected_curve_and_fails_closed_on_invalid_basis(tmp_path):
    (rest, basis, tris, up, low), rows = dental_fixture()
    names = ["teeth", "upper_teeth_and_gums", "lower_teeth_and_gums"]
    model = tmp_path / "gnm.npz"
    subject = tmp_path / "subject.npz"
    field = tmp_path / "field.npz"
    groups = tmp_path / "groups"
    groups.mkdir()
    np.savez(model, triangles=tris, vertex_group_names=names, vertex_groups=np.array([up | low, up, up]),
             skinning_weights=np.zeros((4, len(rest))))
    np.savez(groups / "lower_teeth_and_gums.npz", lower_teeth_and_gums=low)
    np.savez(subject, basis=basis)
    np.savez(field, rest=rest)
    ctx = SimpleNamespace(resolve_gnm_model=lambda: model, resolve_subject=lambda: subject,
                          resolve_vertex_groups_dir=lambda: groups, rest_mesh=field)
    projector = ArchProjection.from_context(ctx)
    rows["W"][0, :3, :3] = Rotation.from_euler("yz", [20., 10.], degrees=True).as_matrix()
    curve = projector.boundary(rows, 0)
    assert curve[68] > curve[52] + 2
    rows["W"][0, 2, 3] = -100
    with pytest.raises(ValueError, match="projection"):
        projector.boundary(rows, 0)
    basis[20, 0, 2] = .5
    np.savez(subject, basis=basis)
    with pytest.raises(ValueError, match="upper-face weights"):
        ArchProjection.from_context(ctx)
