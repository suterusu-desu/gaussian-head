"""Predicted expressions must leave a resting face in its measured neutral shape."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gaussian_head_actor.raw import prediction
from gaussian_head_actor.raw.iris_pose import EYES, IrisGaze
from gaussian_head_actor.volumetric.base_rig import CORNEAL_APEX_INDEX


def _performance():
    rng = np.random.default_rng(0)
    basis = rng.normal(size=(383, 290, 3)).astype("f") * 0.1
    fitted = np.zeros((1152, 383), "f")
    for _, a, b in prediction.segments():
        # Every take rests, acts, and rests again.
        fitted[a + 40 : b - 40] = np.sin(np.linspace(0, np.pi, b - a - 80))[
            :, None
        ] * rng.normal(size=383)
    offset = rng.normal(size=(5, 383)).astype("f")
    predicted = fitted + 0.01 * rng.normal(size=fitted.shape)
    for take, (_, a, b) in enumerate(prediction.segments()):
        predicted[a:b] += offset[take]
    return basis, fitted, predicted.astype("f"), offset


def test_each_take_loses_only_its_own_resting_offset():
    basis, fitted, predicted, offset = _performance()
    takes, common = prediction.resting_offsets(
        predicted, fitted, basis, prediction.segments()
    )
    np.testing.assert_allclose(takes, offset, atol=0.01)
    assert common.shape == (383,)


def test_a_take_without_rest_uses_the_offset_of_the_others():
    basis, fitted, predicted, offset = _performance()
    predicted -= (
        np.repeat(offset, [b - a for _, a, b in prediction.segments()], axis=0)
        - offset[0]
    )
    fitted[672:912] += 2.0
    predicted[672:912] += 2.0
    takes, common = prediction.resting_offsets(
        predicted, fitted, basis, prediction.segments()
    )
    np.testing.assert_allclose(takes[3], common)
    np.testing.assert_allclose(common, offset[0], atol=0.01)
    with pytest.raises(ValueError, match="Only 0 frames show a resting face"):
        prediction.resting_offsets(
            predicted, fitted + 2.0, basis, prediction.segments()
        )


def test_landmark_offsets_follow_each_view_and_the_common_one_is_solid():
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(2)
    mesh = rng.uniform([-60, -60, -80], [60, 100, -30], (729, 3))
    bias = rng.normal(0, 3, (729, 3))
    cuts, n = [(1, 0, 10), (2, 10, 20), (3, 20, 30), (4, 30, 40)], 40
    W = np.tile(np.eye(4), (n, 1, 1))
    yaw = np.repeat([0.0, 30.0, -30.0, 15.0], 10)[:, None]
    W[:, :3, :3] = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
    W[:, 2, 3] = 900
    K = np.tile([[1500.0, 0, 360], [0, 1500, 360], [0, 0, 1]], (n, 1, 1))

    def project(points):
        q = np.einsum("nij,naj->nai", W[:, :3, :3], points) + W[:, None, :3, 3]
        uv = np.einsum("nij,naj->nai", K, q)
        return uv[..., :2] / uv[..., 2:]

    posed = np.tile(mesh, (n, 1, 1))
    xy, sigma = project(posed + bias), np.ones((n, 729))
    calm = np.arange(n) < 30  # the last take never rests
    calm[5] = False
    xy[5] += 90
    sigma[10:20, :200] = 20.0  # hidden in the second take
    found = prediction.landmark_offsets(posed, W, K, xy, sigma, calm, cuts)
    np.testing.assert_array_equal(found[3], found[-1])
    # Depth is seen only by turning, so it is damped. The common row must still explain a new view.
    np.testing.assert_allclose(found[-1, :, :2], bias[:, :2], atol=0.8)
    unseen = np.arange(30, 40)
    left = np.abs(project(posed + found[-1]) - xy)[unseen].mean()
    assert left < 0.1 * np.abs(project(posed) - xy)[unseen].mean()
    np.testing.assert_array_equal(found[1, :200], found[-1, :200])
    shifted = project(posed + found[np.repeat(np.arange(4), 10)])
    np.testing.assert_allclose(shifted[calm][:, 200:], xy[calm][:, 200:], atol=0.05)


def test_saved_tracks_are_recentered_once(tmp_path):
    basis, fitted, predicted, offset = _performance()
    tracks = tmp_path / "tracks"
    tracks.mkdir()
    np.savez(tmp_path / "aligned.npz", e=fitted)
    np.savez(tmp_path / "subject.npz", basis=basis)
    # The first gaze row was never fitted, so it holds a seed without the offset.
    np.savez(tmp_path / "fit4.npz", valid=[0, 1, 1])
    np.savez(tmp_path / "glr729_landmarks.npz", stereo4_ok=[True, True, True])
    for k, a, b in prediction.segments():
        np.savez(
            tracks / f"temporal{k}.npz",
            raw_e=predicted[a:b],
            raw_g=np.zeros((b - a, 2)),
            e=predicted[a:b],
        )
    for k in range(1, 5):
        n = 3 if k == 4 else 1
        np.savez(
            tracks / f"stereo{k}.npz",
            raw_e=predicted[:n],
            raw_g=np.zeros((n, 2)),
            e=predicted[:n],
        )
    for _ in range(2):  # A resumed run must not subtract the offset again.
        prediction.recenter(tmp_path, lambda e, g: {"e": e, "g": g})
        for take, (k, a, b) in enumerate(prediction.segments()):
            with np.load(tracks / f"temporal{k}.npz") as track:
                np.testing.assert_allclose(track["e"], fitted[a:b], atol=0.1)
                np.testing.assert_allclose(track["raw_e"], predicted[a:b])
                np.testing.assert_allclose(track["rest_e"], offset[take], atol=0.01)
        with np.load(tracks / "stereo4.npz") as gaze:
            np.testing.assert_array_equal(gaze["e"][0], predicted[0])
            np.testing.assert_allclose(
                gaze["e"][1:], predicted[1:3] - gaze["rest_e"], atol=1e-5
            )
    assert not list(tracks.glob("*.next.npz"))
    prediction.recenter(
        tmp_path, lambda e, g: {"e": e, "g": g}, lambda name, e, g: g + len(name)
    )
    with np.load(tracks / "temporal2.npz") as track:
        assert (track["g"] == len("temporal2")).all()
        assert (track["raw_g"] == 0).all()


def _look(g, basis, e, head=0.0):
    """Pictures of two eyes that look along `g`, with a head pose that is off by `head` pixels."""
    n = len(g)
    vertices = np.full((17821, 3), 1e4)
    joints = np.array([[0, 160, 30], [0, 86, 0], [30, 0, -75], [-30, 0, -75]], float)
    for j, side in ((2, "left"), (3, "right")):
        vertices[CORNEAL_APEX_INDEX[side]] = joints[j] + (0, 0, -12)
    W = np.tile(np.eye(4), (n, 1, 1))
    W[:, :3, :3] = Rotation.from_euler(
        "y", np.linspace(-12, 12, n)[:, None], degrees=True
    ).as_matrix()
    W[:, 2, 3] = 700
    K = np.tile(np.array([[2000.0, 0, 360], [0, 2000, 360], [0, 0, 1]]), (n, 1, 1))
    turn = Rotation.from_rotvec(
        np.deg2rad(np.c_[g[:, 1], -g[:, 0], np.zeros(n)])
    ).as_matrix()
    xy = np.zeros((n, 478, 2))

    def draw(ids, points):
        p = (
            np.einsum("nij,nj->ni", K @ W[:, :3, :3], np.broadcast_to(points, (n, 3)))
            + (K @ W[:, :3, 3:])[..., 0]
        )
        xy[:, ids] = (p[:, :2] / p[:, 2:] + head)[:, None]

    for (iris, corners, lids), j, sign in zip(EYES, (3, 2), (-1, 1), strict=True):
        draw(list(iris), joints[j] + turn @ (0, 0, -12))
        for k, x in zip(corners, (14, -14), strict=True):
            place = joints[j] + (sign * x, 2, -6)
            vertices[k] = place
            draw([k], place + e @ basis[:, k])
        for k, y in zip(lids, (-5, 5), strict=True):
            draw([k], joints[j] + (0, y, -12))
    return vertices, joints, W, K, xy


def test_gaze_comes_from_the_irises_and_not_from_the_head_pose():
    basis = np.zeros((3, 17821, 3))
    basis[1, [33, 133, 263, 362]] = 0, 1.5, 0
    still = np.zeros((12, 3))
    vertices, joints, W, K, xy = _look(np.tile([2.0, -1.0], (12, 1)), basis, still)
    look = IrisGaze(vertices, joints, basis, W, K, xy)
    # The painted irises already look where the neutral photographs do.
    np.testing.assert_allclose(look(W, K, xy, still), 0, atol=0.01)
    seen = np.c_[np.linspace(-25, 25, 12), np.linspace(8, -8, 12)]
    e = np.zeros((12, 3))
    e[:, 1] = np.linspace(0, 1, 12)
    _, _, W, K, xy = _look(seen, basis, e, head=6.0)
    xy[4, 159] = xy[4, 145]
    xy[4, 386] = xy[4, 374]
    g = look(W, K, xy, e)
    assert np.isnan(g[4]).all()
    open_eyes = np.arange(12) != 4
    np.testing.assert_allclose(g[open_eyes], (seen - (2.0, -1.0))[open_eyes], atol=0.6)
