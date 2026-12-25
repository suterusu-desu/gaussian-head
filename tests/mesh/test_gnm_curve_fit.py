# SPDX-License-Identifier: MIT
import numpy as np
import pytest
from scipy.sparse import eye
from scipy.spatial import cKDTree

from gaussian_head.mesh import curve_fit as cf


def camera(turn=0.0, focal=900.0):
    c, s = np.cos(turn), np.sin(turn)
    W = np.eye(4)
    W[:3, :3] = [[c, 0, -s], [0, 1, 0], [s, 0, c]]
    W[2, 3] = 400
    return W, np.array([[focal, 0, 320.0], [0, focal, 240.0], [0, 0, 1]])


def sheet(size=13, step=2.0):
    a = (np.arange(size) - size // 2) * step
    x, y = np.meshgrid(a, a)
    p = np.column_stack((x.ravel(), y.ravel(), np.zeros(size * size)))
    i = np.arange(size * size).reshape(size, size)[:-1, :-1].ravel()
    # Wound to face the camera, which looks along +z.
    quads = np.column_stack((i, i + size, i + size + 1, i + 1))
    return p, quads, np.vstack((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))


def image(p, W, K):
    q = p @ W[:3, :3].T + W[:3, 3]
    return np.column_stack(
        [K[0, 0] * q[:, 0] / q[:, 2] + K[0, 2], K[1, 1] * q[:, 1] / q[:, 2] + K[1, 2]]
    )


def test_chain_reaches_its_curve_in_depth_from_turning_views():
    p, quads, tri = sheet()
    # Across the turn. A curve along it would leave its depth open.
    chain = np.arange(6, 169, 13)
    goal = p[chain].copy()
    goal[:, 0] += 1.5
    goal[:, 2] -= 2 * np.cos(goal[:, 1] / 12 * np.pi / 2)
    traces = [
        cf.Trace(*camera(a), image(goal, *camera(a)), "line") for a in (-0.6, 0.0, 0.6)
    ]
    q, report = cf.fit(
        eye(169),
        tri,
        p,
        p,
        np.ones(169, bool),
        cf.graph(quads, 169),
        {"line": chain},
        traces,
        stiffness=0.02,
        iterations=40,
    )
    assert cKDTree(cf.densify(goal, 0.05)).query(q[chain])[0].max() < 0.2
    assert max(v["median_px"] for v in report["traces"].values()) < 0.3
    # The rest of the sheet follows smoothly instead of forming a ridge.
    assert np.abs(np.diff(q.reshape(13, 13, 3)[6, :, 2])).max() < 1.2


def test_fixed_vertices_and_views_with_an_offset():
    p, quads, tri = sheet()
    chain = np.arange(6 * 13, 7 * 13)
    goal = p[chain] + [0, 1.0, 0]
    views = [cf.Trace(*camera(a), image(goal, *camera(a)), "line") for a in (-0.5, 0.0)]
    shifted = image(goal, *camera(0.5)) + [0, 3.0]
    views.append(cf.Trace(*camera(0.5), shifted, "line", 0.3, 1.0, "high"))
    free = np.abs(p[:, 1]) < 9
    q, report = cf.fit(
        eye(len(p)),
        tri,
        p,
        p,
        free,
        cf.graph(quads, len(p)),
        {"line": chain},
        views,
        stiffness=0.02,
        iterations=60,
        drift_px=5.0,
    )
    np.testing.assert_array_equal(q[~free], p[~free])
    assert report["drift_px"]["high"][1] == pytest.approx(-3, abs=0.6)
    assert np.median(q[chain, 1] - p[chain, 1]) == pytest.approx(1, abs=0.15)


def test_offset_relief_and_difference_rows():
    p, quads, tri = sheet(5)
    relief = np.zeros_like(p)
    relief[:, 2] = -0.5

    def pull(v, n):
        assert v[:, 2].mean() == pytest.approx(-0.5, abs=2)
        rows = cf.Rows()
        rows.add([12], [[0, 0, 1.0]], [-1.0], [1e4])
        rows.add([0], [[0, 0, 1.0]], [0.3], [1e4], minus=[24])
        return rows

    q, _ = cf.fit(
        eye(25),
        tri,
        p,
        p,
        np.ones(25, bool),
        cf.graph(quads, 25),
        {},
        [],
        observations=pull,
        offset=relief,
        stiffness=0.01,
        early=0,
    )
    x = q + relief
    assert x[12, 2] == pytest.approx(-1, abs=0.01)
    assert x[0, 2] - x[24, 2] == pytest.approx(0.3, abs=0.01)


def test_crossing_sheets_are_named_for_struts():
    a, quads, tri = sheet(5)
    b = a.copy()
    b[:, 2] = 1.0
    ref = np.vstack((a, b))
    tri = np.vstack((tri, tri[:, ::-1] + 25))
    pairs, count = cf.contact_pairs(eye(50), ref, tri, ref)
    assert count == 0 and pairs.shape == (0, 2)
    bent = ref.copy()
    bent[37, 2] = -1.0
    pairs, count = cf.contact_pairs(eye(50), bent, tri, ref)
    assert count > 0
    assert ((pairs[:, 0] < 25) & (pairs[:, 1] >= 25)).all()
    q, _ = cf.fit(
        eye(50),
        tri,
        ref,
        bent,
        np.ones(50, bool),
        cf.graph(np.vstack((quads, quads + 25)), 50, pairs),
        {},
        [],
        hold=ref,
        hold_weight=1e-3,
        iterations=60,
    )
    assert cf.contact_pairs(eye(50), q, tri, ref)[1] == 0


def test_struts_and_paths():
    a, quads, _ = sheet(5)
    b = a + [0, 0, 2.0]
    p = np.vstack((a, b))
    n = np.vstack((np.tile([0, 0, -1.0], (25, 1)), np.tile([0, 0, 1.0], (25, 1))))
    pairs = cf.struts(p, n, np.arange(50))
    assert len(pairs) and np.allclose(
        np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=1), 2
    )
    chain = cf.chain_path(quads, a, [10, 14])
    np.testing.assert_array_equal(chain, [10, 11, 12, 13, 14])


@pytest.mark.parametrize(
    "xy",
    [np.zeros((1, 2)), np.array([[0, 0], [np.nan, 1]]), np.array([[1.0, 1], [1, 1]])],
)
def test_bad_traces_are_refused(xy):
    with pytest.raises(ValueError):
        cf.Trace(*camera(), xy)


def test_bad_fit_input_is_refused():
    p, quads, tri = sheet(5)
    pairs = cf.graph(quads, 25)
    with pytest.raises(ValueError):
        cf.fit(eye(25), tri, p, p, np.zeros(25, bool), pairs, {}, [])
    with pytest.raises(ValueError):
        cf.fit(
            eye(25),
            tri,
            p,
            p,
            np.ones(25, bool),
            pairs,
            {},
            [cf.Trace(*camera(), [[0, 0], [1, 1]], "missing")],
        )
