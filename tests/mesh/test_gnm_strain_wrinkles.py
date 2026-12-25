# SPDX-License-Identifier: MIT
import numpy as np
import pytest

from gaussian_head.mesh.strain_wrinkles import (
    WrinkleField,
    WrinkleOptions,
    amplitude,
    bake,
    hidden_variance,
    relief,
    stretches,
    tangent_normal,
)


def sheet(count=25, size=24.0, bend=0.0, diagonal=False):
    """A gently curved square of skin, millimetres."""
    g = np.linspace(-size / 2, size / 2, count)
    x, y = np.meshgrid(g, g)
    points = np.c_[x.ravel(), y.ravel(), -bend * (x**2 + y**2).ravel()]
    i = np.arange(count * count).reshape(count, count)
    a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
    if diagonal:
        halves = [np.stack((a, b, d), -1), np.stack((b, c, d), -1)]
    else:
        halves = [np.stack((a, b, c), -1), np.stack((a, c, d), -1)]
    return points, np.concatenate([h.reshape(-1, 3) for h in halves])


def squeeze(points, amount, angle=0.0):
    axis = np.array([np.cos(angle), np.sin(angle), 0])
    return points - amount * (points @ axis)[:, None] * axis


def spin(points):
    c, s = np.cos(0.7), np.sin(0.7)
    a = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    b = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    return points @ (a @ b).T + [120.0, -40.0, 900.0]


def grid(count=400, size=16.0):
    g = np.linspace(-size / 2, size / 2, count)
    x, y = np.meshgrid(g, g)
    return np.c_[x.ravel(), y.ravel(), np.zeros(count * count)]


def test_neutral_and_rigid_motion_give_exactly_nothing():
    rest, tri = sheet(bend=0.01)
    field = WrinkleField(rest, tri)
    for posed in (rest, rest + 5.0, spin(rest)):
        state = field.pose(posed)
        assert not state["tensor"].any()
        assert not state["strain"].any()
        value, slope, variance = field.sample(
            state, np.arange(len(tri)), np.full((len(tri), 3), 1 / 3)
        )
        assert not value.any() and not slope.any() and not variance.any()


def test_stretches_match_a_known_deformation():
    rest, tri = sheet()
    posed = spin(rest * [0.8, 1.1, 1.0])
    stretch, direction, _ = stretches(rest, posed, tri)
    np.testing.assert_allclose(stretch, np.tile([0.8, 1.1], (len(tri), 1)), atol=1e-12)
    np.testing.assert_allclose(abs(direction[:, 0, 0]), 1, atol=1e-9)


def test_stretching_alone_does_not_wrinkle():
    rest, tri = sheet()
    assert not WrinkleField(rest, tri).pose(rest * [1.3, 1.0, 1.0])["strain"].any()


@pytest.mark.parametrize("scale", [0.001, 1.0, 40.0])
def test_strain_ignores_the_unit_of_length(scale):
    rest, tri = sheet()
    posed = squeeze(rest, 0.2, 0.4)
    one = stretches(rest, posed, tri)[0]
    np.testing.assert_allclose(stretches(rest * scale, posed * scale, tri)[0], one)


def test_strain_does_not_depend_on_the_rest_triangulation():
    states = []
    for count, diagonal in ((13, False), (25, True), (49, False)):
        rest, tri = sheet(count, diagonal=diagonal)
        bump = np.exp(-(rest[:, :2] ** 2).sum(1) / 60)
        posed = rest.copy()
        posed[:, 0] -= 1.6 * np.tanh(rest[:, 0] / 4) * bump
        state = WrinkleField(rest, tri).pose(posed)
        # The coarse lattice points exist in every lattice.
        step = (count - 1) // 12
        states.append(state["strain"].reshape(count, count)[::step, ::step])
    assert states[-1].max() > 0.3
    for other in states[:-1]:
        assert abs(other - states[-1]).max() < 0.08 * states[-1].max()


def test_ridges_run_across_the_shortening():
    rest, tri = sheet()
    points = grid()
    for angle in (0.0, 0.6, 1.4):
        state = WrinkleField(rest, tri).pose(squeeze(rest, 0.2, angle))
        middle = len(rest) // 2
        count = len(points)
        _, slope, _ = relief(
            points,
            np.broadcast_to(state["tensor"][middle], (count, 3, 3)),
            np.full(count, state["height_mm"][middle]),
            1.3,
        )
        moment = slope[:, :2].T @ slope[:, :2]
        lead = np.linalg.eigh(moment)[1][:, 1]
        assert abs(lead @ [np.cos(angle), np.sin(angle)]) > 0.98


def test_height_is_bounded_and_its_mean_is_zero():
    option = WrinkleOptions()
    tensor = np.zeros((160000, 3, 3))
    tensor[:, 0, 0] = 0.9
    height = amplitude(tensor, 1.3, options=option)
    assert height.max() <= option.cap_mm
    value, _, _ = relief(grid(), tensor, height, 1.3, options=option)
    assert abs(value).max() <= option.cap_mm
    assert value.std() > 0.2 * option.cap_mm
    assert abs(value.mean()) < 0.04 * value.std()
    # Valleys are narrower than ridges.
    assert ((value - value.mean()) ** 3).mean() < 0


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(3)
    points = rng.uniform(-6, 6, (500, 3))
    tensor = np.broadcast_to(np.diag([0.2, 0.05, 0.0]), (500, 3, 3))
    height = np.full(500, 0.02)
    _, slope, _ = relief(points, tensor, height, 1.3)
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = 1e-5
        high = relief(points + step, tensor, height, 1.3)[0]
        low = relief(points - step, tensor, height, 1.3)[0]
        np.testing.assert_allclose((high - low) / 2e-5, slope[:, axis], atol=1e-6)


def test_motion_through_equal_stretches_is_continuous():
    rest, tri = sheet()
    field = WrinkleField(rest, tri)
    faces = np.arange(0, len(tri), 3)
    weights = np.tile([0.2, 0.3, 0.5], (len(faces), 1))
    frames = []
    for t in np.linspace(0, 1, 201):
        # The leading direction swaps from X to Y halfway.
        posed = rest * [1 - 0.2 * (1 - t), 1 - 0.2 * t, 1.0]
        frames.append(field.sample(field.pose(posed), faces, weights)[0])
    jump = abs(np.diff(frames, axis=0)).max()
    assert jump < 0.06 * field.options.cap_mm


def test_onset_is_reached_smoothly_from_zero():
    rest, tri = sheet()
    field = WrinkleField(rest, tri)
    peak = [field.pose(squeeze(rest, a))["strain"].max() for a in (0.04, 0.0401, 0.05)]
    assert peak[0] < 1e-6
    assert peak[0] <= peak[1] < 0.1 < peak[2]


def test_relief_agrees_across_a_uv_seam_and_normals_follow_the_island():
    rest, tri = sheet()
    state = WrinkleField(rest, tri).pose(squeeze(rest, 0.2))
    field = WrinkleField(rest, tri)
    # One surface point reached from the two triangles that share an edge.
    left, right = 0, (len(tri) // 2)
    shared = np.intersect1d(tri[left], tri[right])
    assert len(shared) == 2
    rows = [np.isin(tri[k], shared) / 2 for k in (left, right)]
    value, slope, _ = field.sample(state, [left, right], np.array(rows))
    np.testing.assert_allclose(value[0], value[1], atol=1e-15)
    np.testing.assert_allclose(slope[0], slope[1], atol=1e-15)
    # Rotated and mirrored islands encode the same surface normal.
    normal = np.tile([0.0, 0.0, 1.0], (2, 1))
    tangent = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    sign = np.array([1.0, -1.0])
    coded = tangent_normal(slope, normal, tangent, sign)
    bitangent = sign[:, None] * np.cross(normal, tangent)
    world = coded[:, :1] * tangent + coded[:, 1:2] * bitangent + coded[:, 2:] * normal
    np.testing.assert_allclose(world[0], world[1], atol=1e-14)


def test_resolved_folds_and_masks_reduce_the_residual():
    rest, tri = sheet()
    posed = squeeze(rest, 0.2)
    plain = WrinkleField(rest, tri).pose(posed)["height_mm"]
    less = WrinkleField(rest, tri).pose(posed, carried=0.02)["height_mm"]
    none = WrinkleField(rest, tri).pose(posed, carried=1.0)["height_mm"]
    masked = WrinkleField(rest, tri, mask=rest[:, 0] > 0).pose(posed)["height_mm"]
    assert (less < plain).all() and not none.any()
    assert not masked[rest[:, 0] <= 0].any() and masked.max() > 0


def test_hidden_variance_grows_with_the_pixel():
    values = hidden_variance(0.01, 1.3, np.array([0.0, 0.2, 2.0, 50.0]))
    assert values[0] == 0
    assert (np.diff(values) > 0).all()
    np.testing.assert_allclose(values[-1], 0.01)


def test_invalid_inputs_are_refused():
    rest, tri = sheet()
    with pytest.raises(ValueError):
        WrinkleField(rest, tri, wavelength=0.0)
    with pytest.raises(ValueError):
        WrinkleField(rest, tri, mask=np.ones(3))
    with pytest.raises(ValueError):
        WrinkleField(rest, tri).pose(rest[:-1])


def islands(mirror=False):
    """Two UV islands on one flat sheet, the second turned and optionally mirrored."""
    from gaussian_head.mesh.surface import Surface

    count, size = 17, 12.0
    g = np.linspace(-size / 2, size / 2, count)
    x, y = np.meshgrid(g, g)
    points = np.c_[x.ravel(), y.ravel(), np.zeros(count * count)]
    i = np.arange(count * count).reshape(count, count)
    quads = np.stack((i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]), -1)
    quads = quads.reshape(-1, 4)
    where = points[quads][:, :, :2] / size + 0.5
    second = points[quads][:, :, 0].mean(1) > 0
    uv = where * [0.8, 0.45] + [0.05, 0.02]
    turned = np.stack((where[:, :, 1], 1 - where[:, :, 0]), -1)
    if mirror:
        turned = where[:, :, ::-1].copy()
    uv[second] = (turned * [0.8, 0.45] + [0.05, 0.52])[second]
    return Surface(
        vertices=points,
        quads=quads.astype("i4"),
        quad_uvs=uv,
        quad_udim_tiles=np.full(len(quads), 1001, "i4"),
        part_names=np.array(["skin"]),
        part_ids=np.zeros(len(quads), "i4"),
        group_names=np.array(["skin"]),
        groups=np.ones((1, len(points)), "f4"),
    )


@pytest.mark.parametrize("mirror", [False, True])
def test_baked_map_decodes_to_the_sampled_slopes_in_every_island(mirror):
    surface = islands(mirror)
    rest, tri = surface.vertices, surface.tri
    field = WrinkleField(rest, tri)
    state = field.pose(squeeze(rest, 0.2, 0.5))
    size = 512
    image, owned = bake(field, state, surface, size)
    assert owned.any() and (image[~owned][:, :2] == 32768).all()
    coded = image[:, :, :2] / 65535.0 * 2 - 1
    x = np.linspace(-4, 4, 40)
    for u, v, turned in ((x[x < -0.6], 1.3, False), (x[x > 0.6], -2.2, True)):
        p = np.c_[u, np.full(len(u), v), np.zeros(len(u))]
        middle = len(rest) // 2
        cap = np.full(len(p), field.options.cap_mm)
        tensor = np.broadcast_to(state["tensor"][middle], (len(p), 3, 3))
        _, slope, _ = relief(p, tensor, cap, field.options.wavelength_mm)
        where = p[:, :2] / 12 + 0.5
        axes = np.eye(3)[:2]
        if turned and mirror:
            where, axes = where[:, ::-1], axes[::-1]
        elif turned:
            where = np.c_[where[:, 1], 1 - where[:, 0]]
            axes = np.array([[0, 1.0, 0], [-1.0, 0, 0]])
        uv = where * [0.8, 0.45] + [0.05, 0.52 if turned else 0.02]
        column = (uv[:, 0] * size - 0.5).round().astype(int)
        row = ((1 - uv[:, 1]) * size - 0.5).round().astype(int)
        wanted = -slope @ axes.T
        wanted /= np.sqrt(1 + (wanted**2).sum(1))[:, None]
        error = abs(coded[row, column] - wanted)
        # Half a texel of position is the only difference that is left.
        assert np.median(error) < 0.12 * abs(wanted).max()


def test_neutral_bakes_to_an_empty_map():
    surface = islands()
    field = WrinkleField(surface.vertices, surface.tri)
    image, _ = bake(field, field.pose(surface.vertices), surface, 64)
    assert (image[:, :, :2] == 32768).all() and not image[:, :, 2].any()


def test_folds_in_the_mesh_are_measured_as_carried():
    rest, tri = sheet(97)
    folded = rest.copy()
    folded[:, 2] += 0.05 * np.cos(2 * np.pi * rest[:, 0] / 2.0)
    field = WrinkleField(rest, tri)
    # Smoothing is biased near the free edge of this small sheet, 12 mm out.
    inner = abs(rest[:, :2]).max(1) < 2
    assert not field.carried(rest).any()
    assert field.carried(spin(rest)).max() < 1e-6
    found = np.median(field.carried(folded)[inner])
    assert 0.035 < found < 0.055


def test_a_broad_bulge_is_not_a_carried_fold():
    rest, tri = sheet(97)
    bulged = rest.copy()
    bulged[:, 2] += 0.5 * np.cos(2 * np.pi * rest[:, 0] / 16.0)
    field = WrinkleField(rest, tri)
    inner = abs(rest[:, :2]).max(1) < 2
    posed = squeeze(rest, 0.2)
    plain = field.pose(posed)["height_mm"][inner]
    kept = field.pose(posed, carried=field.carried(bulged))["height_mm"][inner]
    assert (kept > 0.98 * plain).all()
    # The former single pass at 2 mm took the bulge for a fold.
    old = field.carried(bulged, radius_mm=2.0, order=1)
    assert (field.pose(posed, carried=old)["height_mm"][inner] < 0.1 * plain).all()


def test_a_pose_sets_its_strain_and_the_next_one_clears_it(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from gaussian_head.mesh import native_strain

    class Field:
        def __init__(self, count):
            self.values, self.data = np.zeros(count, "f4"), self

        def foreach_set(self, key, values):
            assert key == "value" and values.dtype == np.float32
            self.values = values.copy()

    class Attributes(dict):
        def new(self, name, kind, domain):
            assert (kind, domain) == ("FLOAT", "POINT")
            self[name] = Field(5)
            return self[name]

    monkeypatch.setitem(sys.modules, "bpy", SimpleNamespace())
    mesh = SimpleNamespace(
        vertices=range(5), attributes=Attributes(), update_tag=lambda: None
    )
    head = SimpleNamespace(data=mesh)
    folder = tmp_path / "strain"
    folder.mkdir()
    # A head without wrinkle files is not touched.
    native_strain.pose(head, tmp_path, "neutral")
    assert not mesh.attributes
    np.savez(folder / "smile.npz", strain=np.array([0, 0.5, 1, 1.5, -1], "f4"))
    native_strain.pose(head, tmp_path, "smile")
    field = mesh.attributes[native_strain.ATTRIBUTE]
    np.testing.assert_array_equal(field.values, np.array([0, 0.5, 1, 1, 0], "f4"))
    native_strain.pose(head, tmp_path, "neutral")
    assert not field.values.any()
    np.savez(folder / "frown.npz", strain=np.zeros(4, "f4"))
    with pytest.raises(ValueError, match="frown"):
        native_strain.pose(head, tmp_path, "frown")
