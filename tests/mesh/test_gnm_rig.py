# SPDX-License-Identifier: MIT
"""Synthetic geometry only. The optional Google model is never required here."""

import csv
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gaussian_head.mesh.oracle import POSES
from gaussian_head.mesh.rig import (
    TAKES,
    HeadRig,
    Registration,
    anatomy,
    bind_joints,
    gaze_rotations,
    oracle_controls,
    saved_bind,
    timeline,
)
from gaussian_head.mesh.rig_contact import ContactFit, cycle, globe_radius, graph, rings
from gaussian_head.mesh.rig_probes import gaze_error, transfer
from gaussian_head.mesh.rig_qa import containment_ok, scene, winding
from gaussian_head.mesh.surface import Refinement, Surface
from gaussian_head.mesh._support.untangle import MeshData


def test_native_pivots_keep_identity_basis_and_regress_only_the_fitted_offset(tmp_path):
    bind = np.arange(15, dtype="f4").reshape(5, 3) * 0.02
    native = bind[:4] + [0, 0, 0.0003]
    offset = np.full_like(bind, 0.002)
    model = SimpleNamespace(
        joint_regressor=np.eye(4, 5),
        joint_positions_bind_pose=lambda identity: native * identity,
    )
    np.testing.assert_array_equal(bind_joints(model, 1, bind, offset * 0), native)
    np.testing.assert_allclose(bind_joints(model, 1, bind, offset), native + offset[:4])
    np.testing.assert_allclose(
        bind_joints(model, 1, bind, offset, "gaussian-head"), (bind + offset)[:4]
    )
    with pytest.raises(ValueError):
        bind_joints(model, 1, bind, offset, "auto")
    assert saved_bind({}) == "gaussian-head"
    with pytest.raises(ValueError):
        saved_bind({"joint_bind": np.array("auto")})
    path = tmp_path / "rest.npz"
    np.savez(path, joint_bind="gnm")
    rig = HeadRig.__new__(HeadRig)
    rig.joint_bind = "gaussian-head"
    with pytest.raises(ValueError, match="Joint bind differs"):
        rig.restore_contact(path)


def test_field_gaze_follows_registered_axes_and_joint_names():
    basis = np.array([[0.0, 1.0, 0], [-1.0, 0, 0], [0, 0, 1]])
    model = SimpleNamespace(
        joint_names=["neck", "right_eye", "head", "left_eye"],
        world_aligned_to_bone_aligned_rotations=lambda x: x[:, [2, 0, 1]],
    )
    reg = Registration(1.52 * basis, np.array([21, 2, 0]))
    actual = gaze_rotations(model, reg, np.array([8, 12]))
    np.testing.assert_allclose(
        actual[[1, 3]], np.deg2rad([[0, -8, -12]] * 2), atol=1e-7
    )
    np.testing.assert_array_equal(actual[[0, 2]], 0)
    with pytest.raises(ValueError):
        gaze_rotations(model, reg, np.array([8, np.nan]))


def test_gaze_preserves_calibrated_expression_in_spite_of_forward_rounding():
    rig = HeadRig.__new__(HeadRig)
    rig.surface = SimpleNamespace(vertices=np.arange(12).reshape(4, 3) / 11)
    rig.basis = np.ones((1, 4, 3))
    pca = np.array([0.07])
    pose = rig.surface.vertices + pca[0]
    turn = np.zeros_like(pose)
    turn[0] = [0.25, 0, 0.02]
    rig.pose = lambda _pca, rot: pose + 6e-6 + turn * rot[0, 1]
    result, error = rig.registered_pose(pca, np.ones((4, 3)))
    assert error == pytest.approx(6e-6)
    np.testing.assert_array_equal(result[1:], pose[1:])
    np.testing.assert_allclose(result[0], pose[0] + turn[0])
    rig.pose = lambda _pca, rot: pose + 0.05
    with pytest.raises(ValueError, match="forward evaluation"):
        rig.registered_pose(pca, np.ones((4, 3)))


def test_gaze_requires_signed_rotation_and_twist_not_just_shell_agreement():
    base = np.vstack((np.eye(3), -np.eye(3))) * 11
    expected = Rotation.from_euler("xyz", [5, -13, 6], degrees=True)
    ok = gaze_error(base, expected.apply(base) + [1, 2, 3], expected)
    assert ok["point_error_mm"] < 1e-7
    for invalid in (base, expected.inv().apply(base), expected.apply(base) * 0.9):
        with pytest.raises(ValueError, match="requested gaze"):
            gaze_error(base, invalid, expected)
    with pytest.raises(ValueError, match="deltas"):
        transfer(np.full_like(base, np.nan), base)


def test_oracle_requires_same_actor_and_registered_rest(tmp_path):
    actor = tmp_path / "actor.json"
    actor.write_text("{}")
    digest = hashlib.sha256(actor.read_bytes()).hexdigest()
    registered = np.zeros((6, 3))
    surface = SimpleNamespace(vertices=registered, group=lambda _: np.arange(6) == 5)
    for i, (name, recipe) in enumerate(POSES.items()):
        folder = tmp_path / name
        folder.mkdir()
        posed = registered.copy()
        posed[5, 2] = 1.7 + i
        np.savez(folder / "mesh.npz", vertices=posed, pose=np.zeros(383), gaze=[0, 0])
        if name == "neutral":
            np.savez(folder / "hair.npz", x=np.zeros((6, 3)))
        payload = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.glob("*.npz")
        }
        (folder / "manifest.json").write_text(
            json.dumps(
                {
                    "schema": 1,
                    "pose": name,
                    "controls": recipe,
                    "sha256": {"actor": digest},
                    "payload_sha256": payload,
                }
            )
        )
    _, receipt = oracle_controls(actor, tmp_path, surface)
    assert set(receipt["meshes"]) == set(POSES)
    smile = tmp_path / "smile" / "mesh.npz"
    snapshot = smile.read_bytes()
    smile.write_bytes((tmp_path / "frown" / "mesh.npz").read_bytes())
    with pytest.raises(ValueError, match="payload"):
        oracle_controls(actor, tmp_path, surface)
    smile.write_bytes(snapshot)
    registered[1, 0] = 0.02
    with pytest.raises(ValueError, match="neutral"):
        oracle_controls(actor, tmp_path, surface)
    registered.fill(0)
    actor.write_text('{"other":true}')
    with pytest.raises(ValueError, match="actor"):
        oracle_controls(actor, tmp_path, surface)


def test_registered_row_transform():
    axes = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]) * 0.88
    reg = Registration(axes, np.array([2.0, -1.0, 0.0]))
    xyz = reg.capture(np.eye(3) * 0.001)
    np.testing.assert_allclose(xyz[0], [2.0, -0.12, 0.0])
    np.testing.assert_allclose(reg.from_upright(reg.upright(xyz)), xyz)
    for invalid in (
        np.diag([-1.0, 1.0, 1.0]),
        np.diag([1.0, 2.0, 1.0]),
        np.full((3, 3), np.nan),
    ):
        with pytest.raises(ValueError):
            Registration(invalid, np.zeros(3))


def test_single_precision_registration_is_normalized_and_shear_rejected():
    rotation = (
        Rotation.from_euler("xyz", [12, -18, 6], degrees=True).as_matrix().astype("f4")
    )
    for scale in (0.05, 1.0, 75):
        reg = Registration(rotation * scale, np.zeros(3, "f4"))
        xyz = np.arange(60).reshape(-1, 3) * 0.19
        np.testing.assert_allclose(reg.from_upright(reg.upright(xyz)), xyz, atol=1e-11)
        with pytest.raises(ValueError, match="proper similarity"):
            Registration(rotation * scale * [1, 1.0001, 1], np.zeros(3))


def test_reject_mixed_parts():
    quads = np.arange(4)[None]
    groups = {"a": np.ones(4), "b": np.zeros(4)}
    assert anatomy(["a", "b"], groups, quads).tolist() == [0]
    groups["b"][2] = 1
    with pytest.raises(ValueError, match="partition"):
        anatomy(["a", "b"], groups, quads)
    groups["a"][2] = 0
    with pytest.raises(ValueError, match="straddles"):
        anatomy(["a", "b"], groups, quads)


def test_support_loops_and_disconnection():
    quads = np.array([[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    vertices = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]] * 2)
    adj = graph(quads, len(vertices))
    start = np.arange(8) < 4
    loop = cycle(adj, vertices, start)
    np.testing.assert_array_equal(loop, [0, 1, 2, 3])
    np.testing.assert_array_equal(next(rings(adj, loop, ~start, 1)), [4, 5, 6, 7])
    with pytest.raises(ValueError, match="simple"):
        cycle(adj, vertices, np.arange(8) < 3)
    with pytest.raises(ValueError, match="Unsupported"):
        list(rings(adj, loop, ~start, 2))
    radius = globe_radius(
        np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]),
        np.array([0, 0, -1]),
        11.5,
        0.87,
        1.0,
    )
    assert radius[0, 0] > radius[1, 0] > 0


def test_winding_and_containment_negative_control():
    tetra = MeshData(
        "shell",
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array([[0, 2, 1], [1, 2, 3], [0, 3, 2], [0, 1, 3]]),
    )
    assert winding(np.array([0.1, 0.1, 0.1]), tetra) == pytest.approx(1)
    assert winding(np.ones(3), tetra) == pytest.approx(0)
    assert containment_ok({"Eye.left": {"skin": 0.03, "Cornea.left": 1}})
    assert not containment_ok({"Eye.left": {"skin": 0, "Cornea.left": 0}})
    assert not containment_ok({"tongue": {"skin": 0.9}})


def test_qa_keeps_all_shells_and_blocks_intersections():
    # Two disjointly indexed quads that cross geometrically.
    vertices = np.array(
        [
            [-1.0, -1.0, 0],
            [1, -1, 0],
            [1, 1, 0],
            [-1, 1, 0],
            [0, -0.5, -1],
            [0, 0.5, -1],
            [0, 0.5, 1],
            [0, -0.5, 1],
        ]
    )
    surface = Surface(
        vertices,
        np.arange(8).reshape(-1, 4),
        np.zeros((2, 4, 2)),
        np.array([1002, 1003]),
        np.array(["left_eye"]),
        np.zeros(2, int),
        np.array(["left_eye"]),
        np.ones((1, 8)),
    )
    parts = scene(surface, vertices, Refinement(surface))
    assert {part.name for part in parts} == {"Eye.left", "Cornea.left"}
    assert sum(len(part.faces) for part in parts) == 64
    with pytest.raises(ValueError, match="Unresolved cage contact"):
        ContactFit(vertices, surface)._relax(vertices.copy())


def test_conversion_and_held_reversal(tmp_path):
    class Converter:
        def openxr_to_pca(self, values):
            assert values.shape == (68,)
            assert values[0] == pytest.approx(0.7)
            return np.zeros(383)

    rig = HeadRig.__new__(HeadRig)
    rig.names = ("jaw_drop",)
    rig.converter = Converter()
    assert rig.control({"jaw_drop": 0.7}).shape == (383,)
    for invalid in ({"jaw": 1}, {"jaw_drop": 1.1}, {"jaw_drop": np.nan}):
        with pytest.raises(ValueError):
            rig.control(invalid)
    path = tmp_path / "schedule.csv"
    timeline(path)
    with path.open(encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["clip"] == "reversal"]
    assert len(rows) == 24 and {row["jaw"] for row in rows} == {"0.7"}
    assert [float(row["smile"]) for row in rows[5:10]] == [0.7, 0.35, 0, -0.5, -1]
    assert rows[-1]["cage"] == rows[0]["cage"]
    blink = next(t for t in TAKES if t.name == "blink")
    assert {k for k, w in blink.channels().items() if w} == {
        "eyes_closed_l",
        "eyes_closed_r",
    }


def test_scalp_taper_tracks_geodesic_distance():
    from gaussian_head.mesh.rig_scalp import lock, orientation_check, scalp_weights

    vertices = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [2, 0, 0],
            [2, 1, 0],
            [3, 0, 0],
            [3, 1, 0],
        ],
        float,
    )
    faces = np.array([[0, 1, 2, 3], [1, 4, 5, 2], [4, 6, 7, 5]])
    mesh = Surface(
        vertices,
        faces,
        np.zeros((3, 4, 2)),
        np.full(3, 1001),
        np.array(["skin"]),
        np.zeros(3, int),
        np.array(["skin_exterior"]),
        np.ones((1, 8)),
    )
    roots, weights = scalp_weights(mesh, np.array([0, 3]), 2)
    np.testing.assert_array_equal(roots, np.arange(4))
    np.testing.assert_allclose(weights, [0, 0, 0, 0, 0.5, 0.5, 1, 1])
    original = vertices + [0, 0, 0.5]
    corrected = lock(vertices, original, roots, weights)
    np.testing.assert_array_equal(corrected[roots], vertices[roots])
    np.testing.assert_allclose(corrected[:, 2], [0, 0, 0, 0, 0.25, 0.25, 0.5, 0.5])
    np.testing.assert_array_equal(lock(vertices, corrected, roots, weights), corrected)
    orientation_check(vertices, corrected, mesh.tri)
    with pytest.raises(ValueError, match="inverted"):
        orientation_check(vertices, vertices * [-1, 1, 1], mesh.tri)
    with pytest.raises(ValueError, match="indices"):
        scalp_weights(mesh, np.array([-1]), 2)
    with pytest.raises(ValueError, match="width"):
        scalp_weights(mesh, np.array([0]), 0)


def test_gaze_joint_order_and_synthetic_bone_input():
    class Mock:
        joint_names = ("head", "left_eye", "neck", "right_eye")

    class Mapper:
        def pca_to_openxr(self, pca, *, left_eye_rotation, right_eye_rotation):
            np.testing.assert_allclose(left_eye_rotation, [0, 0.1, 0])
            np.testing.assert_allclose(right_eye_rotation, [0, 0.2, 0])
            np.testing.assert_array_equal(pca, np.zeros(383))
            return np.zeros(68)

    rig = HeadRig.__new__(HeadRig)
    rig.model = Mock()
    rig.converter = Mapper()
    rotations = np.array([[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1], [0, 0.2, 0]])
    assert rig.reverse(np.zeros(383), rotations).shape == (68,)
    with pytest.raises(ValueError, match="axis angles"):
        rig.reverse(np.zeros(383), rotations[:3])


def test_wetline_compresses_without_swapping_and_leaves_far_field_rigid():
    from gaussian_head.mesh.rig_lids import lid_adjustment

    xyz = np.array(
        [
            [0.0, 4.63, -12.65],
            [0.0, 4.93, -12.65],
            [0.0, 4.63, -13.65],
            [6.0, 57.0, -101.0],
        ]
    )
    closed = lid_adjustment(xyz, 1.0)
    assert 0 < closed[1, 1] - closed[0, 1] < xyz[1, 1] - xyz[0, 1]
    assert closed[2, 1] > closed[1, 1]
    np.testing.assert_array_equal(closed[-1], xyz[-1])
    partial = lid_adjustment(xyz, 0.5)
    np.testing.assert_array_equal(partial[:, 1], xyz[:, 1])


def test_lid_retreat_uses_the_posed_depth_and_keeps_anterior_motion():
    from gaussian_head.mesh.rig_lids import limit_retreat

    shell = np.array([[-2, -1, -3], [2, -1, -4], [2, 1, -4], [-2, 1, -3]], float)
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    skin = np.array([[-1, 0, -4], [1, 0, -4], [4, 0, -4], [0, 0, -4]], float)
    moved = skin.copy()
    moved[:, 2] += [0.7, 0.7, 0.7, -0.7]
    original = moved.copy()
    limited = limit_retreat(skin, moved, shell, triangles, margin=0.12)
    np.testing.assert_array_equal(moved, original)
    np.testing.assert_array_equal(limited[2:], moved[2:])
    np.testing.assert_array_equal(limited[:, :2], moved[:, :2])
    assert -4 < limited[1, 2] <= -3.87 and limited[1, 2] < limited[0, 2] <= -3.37
    np.testing.assert_allclose(
        limit_retreat(skin, moved, shell + [0, 0, 2], triangles), moved
    )
    with pytest.raises(ValueError):
        limit_retreat(skin, moved, shell, triangles, margin=-0.1)


def test_visibility_negative_control():
    from gaussian_head.mesh.rig_lids import exposed

    class Cast:
        def cast(self, origins, dirs):
            assert origins.shape == dirs.shape
            np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1)
            return np.resize([-1, 0, 1, 2], len(origins)), None, None

    tiles = np.array([1001, 1002, 1005])
    assert exposed(Cast(), tiles, 1, 0, 1, np.zeros(3)) == 154
    assert exposed(Cast(), tiles, -1, 90, 1, np.zeros(3)) == 154


def test_marker_frame_is_covariant_under_nontrivial_eye_rotation():
    from scipy.spatial.transform import Rotation

    from gaussian_head.mesh.rig_contact import eye_frame
    from gaussian_head.mesh.rig_probes import covariance

    directions = np.concatenate((np.eye(3), -np.eye(3)))
    center = np.array([17, -8, 9])
    shell = center + directions * 10
    pupils = center + np.array([[0.25, 0, -9], [-0.25, 0, -9]])
    rotation = Rotation.from_euler("xyz", [9, 28, -13], degrees=True)

    def moved(x):
        return rotation.apply(x) + [31, 22, 4]

    def fit(shell, pupils):
        origin, axis, radius = eye_frame(shell, pupils)
        rays = (shell - origin) / radius
        return origin + rays * globe_radius(rays, axis, radius, 0.92, 1.1)

    first = fit(shell, pupils)
    second = fit(moved(shell), moved(pupils))
    np.testing.assert_allclose(moved(first), second, atol=1e-8)
    result = covariance(shell, moved(shell), first, second)
    assert result["degrees"] > 25 and result["max_error_mm"] < 1e-8
    with pytest.raises(ValueError):
        eye_frame(np.zeros((8, 3)), pupils)


def test_cornea_uses_true_apex_and_preserves_irregular_shell_under_fk():
    from scipy.spatial.distance import pdist
    from scipy.spatial.transform import Rotation

    from gaussian_head.mesh.iris import optical_frame
    from gaussian_head.mesh.rig_contact import fit_globe
    from gaussian_head.mesh.surface import cornea_axis, wet_markers

    # Deliberately offset the pupil from the marker axis, with an asymmetric
    # dome. Replacing the exterior by a radial function fails this test.
    poles = np.r_[np.eye(3), -np.eye(3)] * 11
    points = np.concatenate(
        [
            poles,
            [[0, 0, -12.4], [5, 0, -10], [-4, 1, -10.9]],
            [[0.2, 0, -9], [0.4, 0.2, -9], [0.4, -0.2, -9]],
            poles * 1.10,
        ]
    )
    markers = np.array([0, 3, 6, 7])
    idx = np.arange(len(points))
    shell = idx < 9
    sclera = idx < 6
    pupils = (idx >= 9) & (idx < 12)
    rotation = Rotation.from_euler("xyz", [-13, 21, 8], degrees=True)

    def move(x):
        return rotation.apply(x) * 1.2 + [7, 16, -8]

    def fit(x):
        changed = x.copy()
        center, radius, axis, wet, limbus, rise = fit_globe(
            changed, shell, ~shell, sclera, pupils, markers
        )
        np.testing.assert_allclose(axis, cornea_axis(x[markers]))
        np.testing.assert_allclose(
            pdist(changed[shell]), pdist(x[shell]) * (wet / radius)
        )
        assert wet > radius and 0 < limbus < 1 and rise > 0
        np.testing.assert_allclose(
            globe_radius(axis[None], axis, wet, limbus, rise)[0, 0],
            np.linalg.norm(changed[6] - center),
        )
        _, basis = optical_frame(
            changed[pupils],
            np.tile(changed[sclera], (2, 1)),
            np.array([1, 0, 0]),
            markers=changed[markers],
        )
        np.testing.assert_allclose(basis[2], axis, atol=1e-12)
        return changed

    np.testing.assert_allclose(fit(move(points)), move(fit(points)), atol=1e-10)
    with pytest.raises(ValueError):
        wet_markers(points, idx, 1003)
    with pytest.raises(ValueError):
        cornea_axis(np.zeros((4, 3)))


def test_socket_clearance_tightens_only_on_the_raised_eye():
    from gaussian_head.mesh.rig_contact import socket_supports

    up = np.array([0, -0.3, -np.sqrt(1 - 0.3**2)])
    rest = np.array([0, 0, -1])
    assert socket_supports(up, 0) == socket_supports(rest, 0)
    assert socket_supports(up * [1, -1, 1], 1) == socket_supports(rest, 1)
    neutral = np.array(socket_supports(rest, 1))
    raised = np.array(socket_supports(up, 1))
    np.testing.assert_array_equal(neutral[:, 1], raised[:, 1])
    assert neutral[1, 0] < raised[1, 0] < raised[2, 0] < neutral[2, 0]
    assert neutral[0, 0] == raised[0, 0]


def test_dental_profile_anchors_follow_scale_and_translation():
    from gaussian_head.mesh.rig_contact import oral_frame

    vertices = np.array([[-25.0, 0, -25], [24.0, 3, -70], [0.0, 9, -34]])
    mask = np.ones(3, bool)
    pos, unit = oral_frame(vertices, mask)
    offset = np.array([-9, 15, 35])
    center, scale = oral_frame(vertices * 1.5 + offset, mask)
    np.testing.assert_allclose(center, pos * 1.5 + offset)
    assert scale == pytest.approx(1.5 * unit)


def test_isolate_blink_preserves_off_skin_pca_and_joint_deltas():
    from scipy.sparse import diags

    from gaussian_head.mesh.rig_contact import ContactFit

    fit = ContactFit.__new__(ContactFit)
    fit.rest = np.arange(33, dtype=float).reshape(-1, 3)
    ids = np.arange(11)
    fit.groups = {
        "eye_sockets": ids == 0,
        "eyelid_keepabove": ids == 1,
        "skin": ids < 8,
    }
    fit.edges = diags((1.0, 1.0), (-1, 1), shape=(11, 11))
    raw = fit.rest + [2.3, -1.5, -7.7]
    points = raw.copy()
    fit._isolate_blink(points, raw)
    np.testing.assert_allclose(points[:2], raw[:2])
    np.testing.assert_allclose(points[4], (raw[4] + fit.rest[4]) / 2)
    np.testing.assert_array_equal(points[7], fit.rest[7])
    np.testing.assert_array_equal(points[8:], raw[8:])
