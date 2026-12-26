"""CPU-only optical field fixtures. All landmarks and triangles are synthetic."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from gaussian_head_actor.raw import field_eyes
from gaussian_head_actor.raw.geometry import project
from gaussian_head_actor.volumetric.base_rig import OfficialGNMRig


def _rig():
    centers = np.array([[-30., 2., -7.], [28., -1., -5.]], dtype="f")
    # An independent small triangle for each of the four optical charts.
    layers = np.array([[0., 0., -12.], [1., 0., -12.], [-1., 1., -12.],
                       [0., 0., -11.], [1., 0., 0.], [-1., 0., 0.]], dtype="f")
    skin = np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]], dtype="f")
    vertices = np.concatenate([layers + c for c in centers] + [skin])
    i = np.arange(len(vertices))
    groups = {"right_eye": i < 6, "left_eye": (i >= 6) & (i < 12), "eyes": i < 12,
              "eye_interiors": (i < 12) & (i % 6 >= 3), "eye_exteriors": (i < 12) & (i % 6 < 3),
              "skin_exterior": i >= 12}
    faces = i.reshape(-1, 3)
    joints = np.zeros((4, len(i)), "f")
    joints[3, [4, 5]] = joints[2, [10, 11]] = .5

    class Rig(SimpleNamespace):
        triangle_frames = OfficialGNMRig.triangle_frames

        def _classify_triangles(self):
            return np.arange(len(self.F_np))

        def _build_jbs_adjacency(self, *, max_deg):
            return self.tri_part_np[:, None], np.ones((len(self.F_np), 1), "f")

    return Rig(V_rest_np=vertices, J_rest_np=joints @ vertices, J_reg_np=joints, G=groups,
               F_np=faces, F=torch.tensor(faces), device="cpu")


def _measurements(rig):
    W = np.repeat(np.eye(4)[None], 14, axis=0)
    W[:, 2, 3] = 450.
    angles = np.linspace(-13, 13, len(W))[:, None]
    W[:, :3, :3] = Rotation.from_euler("y", angles, degrees=True).as_matrix()
    K = np.array([[800., 0., 200.], [0., 800., 200.], [0., 0., 1.]])
    delta = np.array([[-.8, 1., 0.], [1.2, .2, 0.]])
    centers = rig.J_rest_np[[3, 2]]
    iris = project(centers + [0., 0., -12. * .866] + delta, W, K)
    xy = np.zeros((len(W), 478, 2))
    for j, (top, bottom, idx) in enumerate(((159, 145, 468), (386, 374, 473))):
        xy[:, idx] = iris[:, j]
        xy[:, idx + 1] = iris[:, j] - [8., 0.]
        xy[:, idx + 3] = iris[:, j] + [8., 0.]
        xy[:, top] = iris[:, j] - [0., 6.]
        xy[:, bottom] = iris[:, j] + [0., 6.]
    return W, K, xy, delta


def test_independent_eye_placement_respects_blinks_and_withheld_views(tmp_path, monkeypatch):
    monkeypatch.setattr(field_eyes, "CORNEAL_APEX_INDEX", {"right": 0, "left": 6})
    rig = _rig()
    original = rig.V_rest_np.copy()
    W, K, xy, delta = _measurements(rig)
    score = np.full(len(W), 12.)
    xy[:3, [468, 473]] += 23.
    xy[1, 145] = xy[1, 159]  # unilateral blink
    score[2] = 3.
    np.savez(tmp_path / "neutral_landmarks.npz", xy=xy, score=score)
    field, stats = field_eyes.calibrate_field_eyes(rig, W, K, tmp_path, exclude_views=[0])
    assert stats["paired_views"] == len(W) - 3
    np.testing.assert_allclose(stats["translation_mm"], delta, atol=1.e-5)
    assert max(stats["fitted_median_px"]) < 1.e-5
    np.testing.assert_array_equal(rig.V_rest_np, original)
    np.testing.assert_array_equal(field.V_rest_np[12:], original[12:])
    np.testing.assert_allclose(field.J_rest_np[[3, 2]], rig.J_rest_np[[3, 2]] + delta, atol=2.e-6)
    for j, side in enumerate(["right_eye", "left_eye"]):
        for chart, scale in [("eye_interiors", .965), ("eye_exteriors", .866)]:
            mask = rig.G[side] & rig.G[chart]
            center = rig.J_rest_np[3 - j]
            expected = center + delta[j] + scale * (original[mask] - center)
            np.testing.assert_allclose(field.V_rest_np[mask], expected, atol=2.e-6)
    E, T, _, _ = field.triangle_frames(torch.tensor(field.V_rest_np))
    torch.testing.assert_close(field.E_c_inv, torch.linalg.inv(E))
    torch.testing.assert_close(field.T_c, T)


def test_no_calibration_from_unreliable_tracks_or_connected_layers(monkeypatch):
    monkeypatch.setattr(field_eyes, "CORNEAL_APEX_INDEX", {"right": 0, "left": 6})
    rig = _rig()
    W, K, xy, _ = _measurements(rig)
    with pytest.raises(ValueError, match="Insufficient paired"):
        field_eyes.calibrate_field_eyes(rig, W, K, {"xy": xy}, exclude_views=range(9))
    reflected = xy.copy()
    reflected[:, [468, 473]] = xy[:, [473, 468]]
    with pytest.raises(ValueError, match="side order"):
        field_eyes.calibrate_field_eyes(rig, W, K, {"xy": reflected})
    rig.F_np[1, 0] = 1
    with pytest.raises(ValueError, match="attached"):
        field_eyes.calibrate_field_eyes(rig, W, K, {"xy": xy})


def _check_strata(ids, bary):
    assert (bary >= 0.).all()
    np.testing.assert_allclose(bary.sum(axis=1), 1., atol=1.e-7)
    for index in np.unique(ids):
        u = 1. - bary[ids == index, 0]
        np.testing.assert_allclose(u**2, (np.arange(len(u)) + .5) / len(u), atol=1.e-7)


def test_opening_receives_area_stratified_skin_and_socket_with_minimum_per_face():
    # Two skin faces, a mixed bridge to the socket, one tiny socket face and
    # two remote patches which must not draw samples away from the aperture.
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [.4, .02, 0],
                         [0, -2, 0], [.1, -1, 0], [.11, -1, 0],
                         [9, 12, 0], [9, 13, 0], [13, 12, 0],
                         [8, 10, 0], [8, 11, 0], [12, 10, 0]], "f")
    faces = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
    inside = np.isin(np.arange(len(vertices)), [4, 5, 6, 10, 11, 12])
    rig = SimpleNamespace(V_rest_np=vertices, F_np=faces, G={"eye_sockets": inside, "skin_exterior": ~inside})
    ids, bary, kind, size, opacity = field_eyes.lid_samples(rig, np.random.default_rng(7))
    np.testing.assert_array_equal(np.bincount(ids, minlength=6), [13, 3, 9, 1, 0, 0])
    assert (kind == 1).all()
    np.testing.assert_allclose(size, np.where(ids < 2, .247, .245))
    np.testing.assert_allclose(opacity, np.where(ids < 2, .50, .46))
    _check_strata(ids, bary)
    np.testing.assert_array_equal(bary, field_eyes.lid_samples(rig, np.random.default_rng(7))[1])


def test_all_pigment_faces_receive_support_even_on_the_hidden_side():
    vertices = np.array([[0., 0., -11.], [1., 0., -11.], [0., 5., -11.],
                         [0., 0., 11.], [1., 0., 11.], [0., 5., 11.],
                         [0., .01, 11.], [0., 0., 0.]])
    faces = np.array([[0, 1, 2], [3, 5, 4], [3, 6, 4], [1, 2, 7]])
    rig = SimpleNamespace(V_rest_np=vertices, F_np=faces, G={"eye_interiors": np.arange(8) < 7})
    ids, bary, kind, size, opacity = field_eyes.globe_samples(rig, np.random.default_rng(9))
    np.testing.assert_array_equal(np.bincount(ids, minlength=4), [14, 14, 2, 0])
    assert (kind == 3).all()
    np.testing.assert_allclose(size, .43)
    np.testing.assert_allclose(opacity, .92)
    _check_strata(ids, bary)
