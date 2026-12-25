# SPDX-License-Identifier: MIT
import numpy as np
import pytest

from gaussian_head.mesh import face_shape as fs
from gaussian_head.mesh.surface import Surface


class Upright:
    """Upright frame with y down and the face towards -z, moved off the origin."""

    shift = np.array([1.0, 2.0, 3.0])

    def upright(self, v):
        return np.asarray(v) - self.shift

    def from_upright(self, v):
        return np.asarray(v) + self.shift


@pytest.fixture
def head():
    x, y = np.meshgrid(np.arange(-66, 66.1, 3.0), np.arange(-40, 90.1, 3.0))
    # Curved cheeks, eyes 32 mm above and lips 39 mm below the origin.
    z = -88 + 0.012 * x**2
    p = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    n, m = x.shape
    i = np.arange(n * m).reshape(n, m)[:-1, :-1].ravel()
    quads = np.column_stack((i, i + m, i + m + 1, i + 1))
    ax, ay = np.abs(p[:, 0]), p[:, 1]
    eye = np.hypot(ax - 32, ay + 30) < 6
    seam = 38.5
    upper, lower = [(ax < 25) & (d > 0) & (d < 7) for d in (seam - ay, ay - seam)]
    names = [
        "skin_exterior",
        "corneas",
        "eyes",
        "eye_sockets",
        "ears",
        "upper_lip",
        "lower_lip",
        "tongue",
        "upper_teeth_and_gums",
        "lower_teeth_and_gums",
    ]
    none = np.zeros(len(p))
    groups = [~eye, eye, eye, eye, ax > 62, upper, lower, none, none, none]
    return Surface(
        vertices=p + Upright.shift,
        quads=quads,
        quad_uvs=np.zeros((len(quads), 4, 2)),
        quad_udim_tiles=np.full(len(quads), 1001),
        part_names=np.array(["head"]),
        part_ids=np.zeros(len(quads), int),
        group_names=np.array(names),
        groups=np.array(groups, float),
    )


def test_landmarks_set_the_template_frame(head):
    f = fs.face(head, Upright())
    eyes = f.points[f.regions["corneas"]]
    assert np.abs(eyes[:, 0]).mean() == pytest.approx(32 * f.scale, abs=1)
    assert eyes[:, 1].mean() == pytest.approx(8, abs=0.5)
    lips = f.points[
        (f.regions["upper_lip"] | f.regions["lower_lip"]) & (np.abs(f.points[:, 0]) < 4)
    ]
    assert lips[:, 1].mean() == pytest.approx(fs.SEAM, abs=2)
    np.testing.assert_allclose(f.axes, np.diag([1, -1, -1]), atol=1e-12)
    np.testing.assert_allclose(f.offset([[0, f.scale, 0]]), [[0, -1, 0]], atol=1e-12)


def test_cheek_moves_one_side_and_leaves_protected_parts(head):
    f = fs.face(head, Upright())
    d = fs.cheeks(f, head, {"left": {"buccal": 0.3}})
    size = np.linalg.norm(d, axis=1)
    assert 0.3 < size.max() < 6
    assert not size[f.points[:, 0] < 0].any()
    assert not size[~f.skin].any()
    # Forward and out for added volume.
    k = size.argmax()
    assert d[k, 0] > 0 and d[k, 2] < 0
    assert not fs.cheeks(f, head, {"right": {}}).any()
    transfer = fs.cheeks(f, head, {"left": {"transfer": 1.0}})
    front = -transfer[:, 2]
    assert front.max() > 0.05 and front.min() < -0.05
    assert f.points[front.argmax(), 1] > f.points[front.argmin(), 1]


def test_fairing_leaves_features_alone(head):
    f = fs.face(head, Upright())
    zone = fs.fairing_zone(f)
    assert zone.min() == 0 and zone.max() == 1
    x, y = np.abs(f.points[:, 0]), f.points[:, 1]
    assert zone[(x > 38) & (x < 48) & (y < -40) & (y > -80)].min() > 0.9
    assert not zone[(x < 28) & (np.abs(y - fs.SEAM) < 10)].any()
    assert not zone[f.regions["eyes"] | f.regions["ears"]].any()


def test_lips_and_jaw_stay_in_their_regions(head):
    f = fs.face(head, Upright())
    d = fs.lips(f, head, {"lowerPairPad": 1.0})
    size = np.linalg.norm(d, axis=1)
    k = size.argmax()
    assert 0.5 < size[k] < 2.5 and f.points[k, 1] < fs.SEAM
    assert not size[np.abs(f.points[:, 0]) > 26].any()
    one = fs.lips(f, head, {"left": {"lowerPairPad": 1.0}})
    assert not one[f.points[:, 0] < -4].any() and one[f.points[:, 0] > 4].any()
    j = fs.jaw(f, head, {"mandible": 1.0})
    assert not j[f.regions["eyes"] | f.regions["ears"]].any()
    chin = np.abs(f.points - [0, -95, f.points[:, 2].max()]).sum(1).argmin()
    assert -j[chin, 2] > 2


def test_move_stops_before_a_fold(head):
    v = head.vertices
    d = np.zeros_like(v)
    d[1000] = [0, 7.0, 0]
    moved, share = fs.safe_move(v, d, head.tri)
    assert 0 < share < 0.5
    assert np.linalg.norm(moved[1000] - v[1000]) == pytest.approx(7 * share)
    assert fs.safe_move(v, 0 * d, head.tri)[1] == 1
