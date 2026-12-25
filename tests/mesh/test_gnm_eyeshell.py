# SPDX-License-Identifier: MIT
import numpy as np
import pytest

from gaussian_head.mesh import eyeshell as es
from gaussian_head.mesh.surface import unit


def ball(radius=12.0, rows=24, cols=48):
    a = np.linspace(0, np.pi, rows + 1)[1:-1]
    b = np.linspace(0, 2 * np.pi, cols, endpoint=False)
    ring = np.stack(
        [
            np.outer(np.sin(a), np.cos(b)),
            np.outer(np.sin(a), np.sin(b)),
            np.outer(np.cos(a), np.ones(cols)),
        ],
        axis=2,
    ).reshape(-1, 3)
    v = radius * np.vstack((ring, [[0, 0, 1.0], [0, 0, -1.0]]))
    n = len(a)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(cols), indexing="ij")
    p, q = i * cols + j, i * cols + (j + 1) % cols
    tri = [
        np.column_stack(x)
        for x in (
            (p.ravel(), p.ravel() + cols, q.ravel()),
            (q.ravel(), p.ravel() + cols, q.ravel() + cols),
        )
    ]
    j = np.arange(cols)
    tri.append(np.column_stack((np.full(cols, n * cols), j, (j + 1) % cols)))
    tri.append(
        np.column_stack(
            (
                np.full(cols, n * cols + 1),
                (n - 1) * cols + (j + 1) % cols,
                (n - 1) * cols + j,
            )
        )
    )
    return v, np.vstack(tri)


def lining(depth=0.3, radius=12.0):
    """A strip over the front of the ball, rim row first."""
    a, b = np.meshgrid(
        np.linspace(0.15, 0.9, 10), np.linspace(-0.8, 0.8, 21), indexing="ij"
    )
    d = np.column_stack(
        (
            np.sin(b).ravel() * np.cos(a).ravel(),
            np.sin(a).ravel(),
            np.cos(b).ravel() * np.cos(a).ravel(),
        )
    )
    p = (radius + depth) * unit(d)
    i = np.arange(210).reshape(10, 21)[:-1, :-1].ravel()
    return p, np.vstack(
        (np.column_stack((i, i + 1, i + 21)), np.column_stack((i + 1, i + 22, i + 21)))
    )


def test_laplacian_is_scale_free_in_its_kernel():
    p, tri = lining()
    lap = es.mean_value_laplacian(p, tri)
    assert np.abs(lap @ np.ones(len(p))).max() < 1e-12
    flat = p.copy()
    flat[:, 2] = 0
    inner = np.arange(210).reshape(10, 21)[2:-2, 2:-2].ravel()
    # Mean-value coordinates reproduce linear functions inside a planar mesh.
    assert np.abs((es.mean_value_laplacian(flat, tri) @ flat)[inner]).max() < 1e-9


def test_lining_follows_the_lid_and_keeps_its_depth():
    v, faces = ball()
    globe = es.Globe(v, faces)
    p, tri = lining()
    rim = np.arange(21)
    top = np.arange(189, 210)
    target = p.copy()
    turn = 0.12
    c, s = np.cos(turn), np.sin(turn)
    target = target @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]]).T
    match = np.concatenate((rim[::4], top))
    weight = np.zeros(210)
    weight[:63] = 1
    q = es.seat(p, tri, match, target[match], globe, weight, alignment=50)
    before, after = globe(p)[0], globe(q)[0]
    np.testing.assert_allclose(after[:63], before[:63], atol=0.03)
    assert np.linalg.norm(q[match] - target[match], axis=1).max() < 0.35
    assert np.linalg.norm(q - p, axis=1).max() < 2.5
    held = es.seat(p, tri, match, target[match], globe, weight, locks=[5, 6])
    np.testing.assert_array_equal(held[[5, 6]], p[[5, 6]])


def test_contact_rows_ask_for_the_rest_depth():
    v, faces = ball()
    globe = es.Globe(v, faces)
    p, _ = lining()
    c = es.Contact(globe, p, np.arange(42))
    pushed = p * 1.02
    ids, normal, goal, weight, minus = c(pushed, None).stack()
    assert (minus < 0).all() and len(ids) == 42 and (weight > 0).all()
    miss = goal - (normal * pushed[ids]).sum(1)
    np.testing.assert_allclose(
        miss, -(globe(pushed[:42])[0] - globe(p[:42])[0]), atol=0.02
    )


def test_inner_corner_pairs_part_by_their_shares():
    n = np.array([[0.0, 0, 1], [0, 0, 1]])
    a, b = es.separate(
        np.array([[0, 0, -0.2], [0, 0, 0.3]]), np.zeros((2, 3)), n, 0.75, 0.25
    )
    np.testing.assert_allclose(a[:, 2], [-0.05, 0.3])
    np.testing.assert_allclose(b[:, 2], [-0.05, 0])


def test_bad_lining_input_is_refused():
    v, faces = ball()
    p, tri = lining()
    globe = es.Globe(v, faces)
    with pytest.raises(ValueError):
        es.seat(p, tri, [0], p[:1], globe, -np.ones(210))
    with pytest.raises(ValueError):
        es.seat(p, tri, [], p[:0], globe, np.ones(210))
