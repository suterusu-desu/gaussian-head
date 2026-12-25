# SPDX-License-Identifier: MIT
from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_head.mesh.pose_refit import (
    Extension,
    Patch,
    PoseRefit,
    along,
    between,
    crossings,
    refine_loop,
    rigid,
    rotations,
    separation,
    turn,
)
from gaussian_head.mesh.rig_contact import graph
from gaussian_head.mesh.surface import Refinement, unit


def spin(angle, axis):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def plate(count, y=0.0, up=1, size=4.0):
    """A square grid of triangles in the XZ plane."""
    g = np.linspace(-size / 2, size / 2, count)
    x, z = np.meshgrid(g, g)
    i = np.arange(count * count).reshape(count, count)
    a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
    quads = np.stack((a, b, c, d), -1).reshape(-1, 4)
    if up < 0:
        quads = quads[:, ::-1]
    points = np.c_[x.ravel(), np.full(x.size, float(y)), z.ravel()]
    return points, quads


def halves(quads):
    return np.concatenate((quads[:, :3], quads[:, (0, 2, 3)]))


def test_rigid_recovers_a_turn_and_never_mirrors():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(40, 3))
    q = spin(0.8, [1, 2, 3])
    found, shift = rigid(a, a @ q.T + [4, 5, 6])
    np.testing.assert_allclose(found, q, atol=1e-12)
    np.testing.assert_allclose(shift, [4, 5, 6], atol=1e-12)
    flat = a * [1, 1, 0]
    assert np.linalg.det(rigid(flat, flat)[0]) == pytest.approx(1)


def test_local_rotations_follow_a_rigid_motion_on_a_flat_patch():
    points, quads = plate(9)
    edges = graph(quads, len(points))
    average = edges.multiply(1 / np.asarray(edges.sum(1))).tocsr()
    q = spin(0.5, [0.2, 1, 0.3])
    found = rotations(points, points @ q.T + 7, edges.nonzero(), average, 5)
    np.testing.assert_allclose(found, np.broadcast_to(q, found.shape), atol=1e-9)


def test_turn_is_exact_at_rest_and_inverts_between():
    rng = np.random.default_rng(2)
    a, b = unit(rng.normal(size=(20, 3))), unit(rng.normal(size=(20, 3)))
    np.testing.assert_allclose(turn(a, between(a, b)), b, atol=1e-12)
    assert np.array_equal(turn(a, np.zeros_like(a)), a)


def test_curve_smoothing_holds_ends_and_constants():
    values = np.r_[1.0, np.random.default_rng(3).normal(size=30), 2.0]
    soft = along(values, 50)
    assert soft[0] == 1 and soft[-1] == 2
    assert abs(np.diff(soft)).max() < abs(np.diff(values)).max()
    np.testing.assert_allclose(along(np.full(9, 3.0), 10), 3.0)


@pytest.mark.parametrize("order", [1, 2])
def test_extension_fills_a_hole_from_its_boundary(order):
    points, quads = plate(21)
    edges = graph(quads, len(points)).astype(float)
    free = np.flatnonzero(abs(points[:, (0, 2)]).max(1) < 1.2)
    values = np.repeat((points @ [0.3, 0, -0.7])[:, None], 3, axis=1)
    broken = values.copy()
    broken[free] = 99
    # A linear field is reproduced by both operators on a uniform grid.
    filled = Extension(edges, free, len(points), order=order)(broken)
    np.testing.assert_allclose(filled, values, atol=1e-9)
    assert not np.array_equal(broken, filled)


def test_separation_clears_a_crossing_and_leaves_clear_pairs():
    flat = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], float)
    post = np.array([[[0.2, 0.2, -0.1], [0.3, 0.2, -0.1], [0.2, 0.2, 0.5]]])
    move = separation(flat, post, 0.01)
    np.testing.assert_allclose(np.linalg.norm(move), 0.11, atol=1e-12)
    points = np.concatenate((flat[0] + move, post[0]))
    tri = np.array([[0, 1, 2], [3, 4, 5]])
    assert not len(crossings(points, tri))
    assert not separation(flat, post + [0, 0, 3], 0.01).any()


def test_local_crossings_match_the_exact_search_at_mixed_scales():
    from gaussian_head.mesh._support.untangle import find_self_intersections

    rng = np.random.default_rng(5)
    centre = rng.uniform(0, 4, (300, 1, 3))
    size = rng.choice([0.1, 0.4, 2.0], (300, 1, 1))
    points = (centre + size * rng.normal(size=(300, 3, 3))).reshape(-1, 3)
    tri = np.arange(900).reshape(-1, 3)
    exact = find_self_intersections(points, tri, witness_limit=100000)
    exact = {tuple(p) for p in exact["witness_pairs"]}
    assert exact and {tuple(p) for p in crossings(points, tri).tolist()} == exact


def test_refined_loop_is_a_connected_ring():
    points, quads = plate(7)
    ring = [16, 17, 18, 25, 32, 31, 30, 23]
    source = SimpleNamespace(vertices=points, quads=quads)
    refine = object.__new__(Refinement)
    refine.source, refine.steps = source, []
    from gaussian_head.mesh._support.subdivision import QuadSubdivision

    count, level = len(points), quads
    for _ in range(2):
        step = QuadSubdivision(level, count)
        refine.steps.append(step)
        level, count = step.children, len(step.apply(np.zeros((count, 1))))
    fine = refine_loop(refine, ring)
    assert len(fine) == 4 * len(ring) == len(set(fine.tolist()))
    linked = graph(level, count)
    assert all(linked[a, b] for a, b in zip(fine, np.roll(fine, -1), strict=True))


class Sheets:
    """The part of a refit that a contact patch needs, for two facing plates."""

    settle = PoseRefit.settle
    comb = PoseRefit.comb
    calm = PoseRefit.calm

    def __init__(self, gap):
        from gaussian_head.mesh.pose_refit import Options
        from gaussian_head.mesh.surface import normals

        a, qa = plate(15, y=0.0, up=-1)
        b, qb = plate(15, y=gap, up=1)
        self.rest = np.concatenate((a, b + [0.05, 0, 0.03]))
        quads = np.concatenate((qa, qb + len(a)))
        self.tri = halves(quads)
        edges = graph(quads, len(self.rest))
        self.average = edges.multiply(1 / np.asarray(edges.sum(1))).tocsr()
        self.normal = normals(self.rest, self.tri)
        self.mobility = np.ones(len(self.rest))
        self.options = Options()

    def hits(self, points):
        return crossings(points, self.tri)


def test_contact_settling_parts_two_sheets_and_keeps_far_skin_still():
    scene = Sheets(0.4)
    posed = scene.rest.copy()
    lower = np.arange(len(posed)) >= len(posed) // 2
    bump = np.exp(-(posed[:, (0, 2)] ** 2).sum(1) / 0.3)
    posed[lower, 1] -= 0.6 * bump[lower]
    before = len(scene.hits(posed))
    result, report = scene.settle(posed)
    assert before > 0 and report["remaining"] == 0
    assert report["travel_mm"] < 0.6
    assert not len(scene.hits(result))


def test_contact_settling_leaves_a_clean_pose_alone():
    scene = Sheets(0.4)
    result, report = scene.settle(scene.rest)
    assert result is scene.rest
    assert report == {
        "crossings": [0],
        "remaining": 0,
        "unfolded": 0,
        "travel_mm": 0.0,
    }


def test_a_turned_face_is_laid_back_without_a_new_crossing():
    from gaussian_head.mesh.pose_refit import folded

    scene = Sheets(3.0)
    middle = np.argmin((scene.rest**2).sum(1))
    step = np.diff(np.unique(scene.rest[: len(scene.rest) // 2, 0])).max()
    assert not len(folded(scene.rest, scene.tri, scene.normal))
    # One corner slides past its neighbours, slightly above the plate.
    posed = scene.rest.copy()
    posed[middle] += [1.3 * step, -0.05, 0]
    assert len(folded(posed, scene.tri, scene.normal)) and not len(scene.hits(posed))
    result, count = scene.comb(posed)
    assert count > 0 and not len(folded(result, scene.tri, scene.normal))
    assert not len(scene.hits(result))
    # In the plane of the plate it also crosses. That is left to contact repair.
    posed[middle, 1] += 0.05
    assert len(scene.hits(posed))
    result, count = scene.comb(posed)
    assert count == 0 and result is posed


def test_calming_removes_a_jump_and_leaves_smooth_motion_and_rims():
    scene = Sheets(3.0)
    half = len(scene.rest) // 2
    plate_ids = np.arange(half)
    scene.group = {"skin_exterior": np.arange(len(scene.rest)) < half}
    rim = plate_ids[np.linalg.norm(scene.rest[:half], axis=1) > 1.6]
    eye = SimpleNamespace(rim=rim)
    smooth = scene.rest.copy()
    smooth[:, 1] += 0.02 * scene.rest[:, 0]
    same = smooth.copy()
    scene.calm(eye, same)
    np.testing.assert_allclose(same, smooth, atol=1e-12)
    rough = smooth.copy()
    middle = np.argmin((scene.rest[:half] ** 2).sum(1))
    rough[middle, 1] += 0.8
    rough[rim[0], 1] += 0.5
    calmed = rough.copy()
    scene.calm(eye, calmed)
    move = calmed - scene.rest
    jump = np.linalg.norm(move - scene.average @ move, axis=1)
    assert abs(calmed[middle, 1] - smooth[middle, 1]) < 0.15
    assert jump[middle] < 0.06
    np.testing.assert_array_equal(calmed[rim], rough[rim])
    np.testing.assert_array_equal(calmed[half:], rough[half:])


def test_a_fold_nothing_can_part_is_made_shallower():
    scene = Sheets(0.4)
    posed = scene.rest.copy()
    lower = np.arange(len(posed)) >= len(posed) // 2
    posed[lower, 1] -= 1.6 * np.exp(-(posed[lower][:, (0, 2)] ** 2).sum(1) / 0.2)
    pairs = scene.hits(posed)
    patch = Patch(scene, posed, pairs)
    now, left = patch.shallow(posed[patch.ids], crossings(posed[patch.ids], patch.tri))
    assert len(pairs) > 0 and len(left) == 0
    assert np.linalg.norm(now - patch.rest, axis=1).max() < 1.6
