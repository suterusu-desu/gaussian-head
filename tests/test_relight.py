"""CPU checks of the relightable material, on synthetic surfaces."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from gaussian_head_actor.volumetric.base_rig import quat_to_rotmat, rodrigues
from gaussian_head_actor.volumetric.relight import fit, frames, material, shading
from gaussian_head_actor.volumetric.relight.light import (
    Lamp,
    Rays,
    Studio,
    cast,
    equal_directions,
    lamp_rays,
    look_at,
    studio_visibility,
)
from gaussian_head_actor.volumetric.relight.material import Channels
from gaussian_head_actor.volumetric.relight.render import (
    Pose,
    colors_seen,
    core_disks,
    deferred,
    encode,
    flat_turn,
    picture,
)


def channels(n=1, hair=False, **values):
    """N equal points. Everything that is not named is matte and dry."""
    start = {"roughness": 0.5, "specular": 0.03, "coat": 0.0, "coat_roughness": 0.2}
    start |= {k: v for k, v in values.items() if k in start}
    return Channels(
        albedo=torch.tensor([values.get("albedo", (0.5, 0.5, 0.5))]).expand(n, 3),
        scatter=torch.tensor([values.get("scatter", (0.0, 0.0, 0.0))]).expand(n, 3),
        normal=torch.zeros(n, 2),
        hair=torch.full((n,), hair),
        **{k: torch.full((n,), float(v)) for k, v in start.items()},
    )


def rays(toward, power, n=1, spread=0.0, depth=0.0):
    k = len(toward)
    one = torch.ones(n, k)
    return Rays(
        F.normalize(toward, dim=-1)[None],
        power[None],
        torch.full((k,), float(spread)),
        one,
        one,
        one * depth,
    )


def furnace(count=40_000):
    """White light of radiance one from everywhere."""
    power = torch.full((count, 3), 4 * math.pi / count)
    return rays(equal_directions(count), power)


UP, ACROSS = torch.tensor([[0.0, 0.0, 1.0]]), torch.tensor([[1.0, 0.0, 0.0]])


def tilted(degrees):
    a = math.radians(degrees)
    return torch.tensor([[math.sin(a), 0.0, math.cos(a)]])


@pytest.mark.parametrize("hair", (False, True))
def test_light_and_eye_can_change_places(hair):
    torch.manual_seed(0)
    m = channels(1, hair, coat=0.7, roughness=0.4, albedo=(0.6, 0.3, 0.2))
    for _ in range(20):
        a, b = F.normalize(torch.randn(2, 1, 3), dim=-1)
        if not hair:
            a, b = (t * torch.tensor([1.0, 1.0, float(t[0, 2].sign())]) for t in (a, b))
        cosine = (
            (lambda t: (1 - (t @ ACROSS.T).square()).sqrt())
            if hair
            else (lambda t: t @ UP.T)
        )
        there = shading.shade(m, UP, ACROSS, a, rays(b, torch.ones(1, 3))) / cosine(b)
        back = shading.shade(m, UP, ACROSS, b, rays(a, torch.ones(1, 3))) / cosine(a)
        torch.testing.assert_close(there, back, rtol=2e-3, atol=1e-5)


@pytest.mark.parametrize("hair", (False, True))
def test_a_white_surface_returns_at_most_what_it_receives(hair):
    light = furnace()
    for rough in (0.3, 0.5, 0.8):
        for coat in (0.0, 1.0):
            m = channels(1, hair, albedo=(1.0, 0.5, 0.0), roughness=rough, coat=coat)
            for angle in (0, 40, 70, 85):
                seen = shading.shade(m, UP, ACROSS, tilted(angle), light)[0]
                assert seen.max() <= 1.01, (hair, rough, coat, angle, seen)
                # White loses little except for a fiber seen along itself. Black has gloss.
                assert seen[0] > (0.5 if hair else 0.72)
                assert 0.005 < seen[2] < 0.75


def test_reflected_share_matches_the_lobe():
    light = furnace(200_000)
    for rough in (0.25, 0.35, 0.5, 0.75):
        m = channels(albedo=(0.0, 0.0, 0.0), roughness=rough, specular=0.03)
        for angle in (0, 45, 70, 80):
            seen = shading.shade(m, UP, ACROSS, tilted(angle), light)[0, 0]
            mu = torch.tensor(math.cos(math.radians(angle)))
            fit = shading.reflected(mu, torch.tensor(rough**2), 0.03)
            assert abs(float(seen - fit)) < 0.045


def test_soft_light_moves_past_the_terminator_and_keeps_its_sum():
    x = torch.linspace(-1, 1, 20_001)
    for reach in (0.0, 0.1, 0.4):
        total = 2 * math.pi * torch.trapezoid(shading.softened(x, reach), x)
        assert float(total) == pytest.approx(math.pi, rel=1e-3)
    assert shading.softened(torch.tensor(-0.1), 0.3) > 0


def splat(x, q, s, o, features, W, K, size):
    """A small exact splatter for tests: sorted Gaussians over every pixel."""
    R = quat_to_rotmat(q) * s[:, None]
    p = x @ W[:3, :3].T + W[:3, 3]
    order = p[:, 2].detach().argsort()
    p, o, c = p[order], o[order], features[order]
    L = W[:3, :3] @ R[order]
    f = K[0, 0] / p[:, 2:]
    J = (
        torch.stack(
            (
                L[:, 0] - p[:, :1] / p[:, 2:] * L[:, 2],
                L[:, 1] - p[:, 1:2] / p[:, 2:] * L[:, 2],
            ),
            1,
        )
        * f[..., None]
    )
    cov = J @ J.transpose(1, 2) + 0.09 * torch.eye(2)
    v, u = torch.meshgrid(*(torch.arange(size) + 0.5,) * 2, indexing="ij")
    d = torch.stack((u, v), -1).reshape(-1, 1, 2) - (p[:, :2] * f + K[:2, 2])
    e = (torch.einsum("pni,nij->pnj", d, torch.linalg.inv(cov)) * d).sum(-1)
    a = o * torch.exp(-0.5 * e) * (e < 12)
    left = torch.cumprod(torch.cat((torch.ones(len(a), 1), 1 - a[:, :-1]), 1), 1)
    w = a * left
    return (w @ c).reshape(size, size, -1), w.sum(1).reshape(size, size)


def sheet(size, spacing, z):
    """A flat square of splats at depth z, facing the viewer at negative z."""
    g = torch.arange(-size, size + 1e-3, spacing)
    x = torch.stack((*torch.meshgrid(g, g, indexing="ij"),), -1).reshape(-1, 2)
    return torch.cat((x, torch.full((len(x), 1), float(z))), 1)


def pose_of(x, normal, spacing, opacity=0.95, hair=None, axis=None, radius=60.0):
    n = len(x)
    side = torch.where(normal[:, :1].abs() < 0.9, ACROSS, torch.eye(3)[1:2])
    t = F.normalize(torch.linalg.cross(normal, side), dim=-1)
    frame = torch.stack((t, torch.linalg.cross(normal, t), normal), -1)
    return Pose(
        x=x,
        q=flat_turn(normal),
        s=torch.tensor([[0.7, 0.7, 0.05]]).expand(n, 3) * spacing,
        o=torch.full((n,), opacity),
        frame=frame,
        axis=t if axis is None else axis,
        hair=torch.zeros(n, dtype=torch.bool) if hair is None else hair,
        normal=normal,
        center=torch.zeros(3),
        radius=radius,
    )


FRONT = torch.tensor([[0.0, 0.0, -1.0]])


def test_shadow_falls_behind_an_occluder_and_follows_the_lamp():
    wall, card = sheet(40, 2.0, 10.0), sheet(8, 2.0, -20.0)
    x = torch.cat((wall, card))
    pose = pose_of(x, FRONT.expand(len(x), 3), 2.0)
    centers = []
    for side in (-0.5, 0.0, 0.5):
        lamp = Lamp((side, 0.0, -1.0), (1.0, 1.0, 1.0))
        light = lamp_rays(lamp, pose, splat, size=96)
        dark = 1 - light.shade[: len(wall), 0]
        assert light.shade[len(wall) :].min() > 0.95  # the card itself is lit
        assert dark.max() > 0.95 and (dark > 0.5).float().mean() < 0.12
        centers.append(float((dark * wall[:, 0]).sum() / dark.sum()))
    # The card hangs 30 in front of the wall.
    assert centers == pytest.approx([15.0, 0.0, -15.0], abs=2.5)


def test_an_open_skin_does_not_shade_itself():
    torch.manual_seed(3)
    x, n = ball(1500, 40.0)
    x = x + 0.2 * torch.randn(len(x), 1) * n
    pose = pose_of(x, n, 2.5)
    toward = torch.tensor([0.4, -0.3, -1.0])
    light = lamp_rays(Lamp(tuple(toward), (1.0,) * 3), pose, splat, size=128)
    cosine = n @ F.normalize(toward, dim=0)
    assert light.shade[cosine > 0.3].min() > 0.9
    assert light.shade[cosine < -0.4].max() < 0.1


def test_hair_dims_gradually():
    wall = sheet(30, 2.0, 20.0)
    torch.manual_seed(0)
    hair = torch.rand(600, 3) * torch.tensor([50.0, 50.0, 20.0]) - 25.0
    x = torch.cat((wall, hair))
    is_hair = torch.arange(len(x)) >= len(wall)
    seen = []
    for opacity in (0.0, 0.2, 0.6):
        pose = pose_of(x, FRONT.expand(len(x), 3), 2.0, hair=is_hair)
        pose.o = torch.where(is_hair, opacity, 0.95)
        light = lamp_rays(Lamp((0, 0, -1), (1.0,) * 3), pose, splat, size=96)
        middle = wall[:, :2].abs().amax(1) < 18
        seen.append(float(light.shade[: len(wall)][middle].mean()))
        assert light.veil[: len(wall)][middle].mean() == pytest.approx(
            seen[-1], abs=0.1
        )
    assert seen[0] > 0.97 and 0.3 < seen[1] < 0.8 and seen[2] < 0.6 * seen[1]


def test_thin_tissue_glows_from_behind_more_than_thick():
    glow = {}
    for thick in (3.0, 9.0):
        front, back = sheet(20, 2.0, 0.0), sheet(20, 2.0, thick)
        x = torch.cat((front, back))
        n = torch.cat((FRONT.expand(len(front), 3), -FRONT.expand(len(back), 3)))
        pose = pose_of(x, n, 2.0)
        light = lamp_rays(Lamp((0, 0, 1), (1.0,) * 3), pose, splat, size=96)
        m = channels(len(x), scatter=(0.3, 0.13, 0.08))
        view = FRONT.expand(len(x), 3)
        middle = (x[:, :2].abs().amax(1) < 12) & (x[:, 2] == 0)
        seen = shading.shade(m, pose.normal, pose.axis, view, light)[middle].mean(0)
        assert light.depth[middle, 0].mean() == pytest.approx(thick, abs=1.0)
        assert seen[0] > seen[1] > seen[2]  # red travels furthest
        glow[thick] = seen
    assert glow[3.0][0] > 3 * glow[9.0][0] > 0


def ball(count, radius):
    n = equal_directions(count)
    return n * radius, n


def head_like(count=1500):
    """A ball with skin in front, hair behind, and a color that changes sideways."""
    x, n = ball(count, 40.0)
    hair = x[:, 2] > 15
    pose = pose_of(x, n, 2.4, hair=hair)
    m = channels(count, coat=0.3)
    m.albedo = 0.3 + 0.2 * torch.sign(x[:, :1]) * torch.tensor([[1.0, 0.5, 0.2]])
    m.hair, m.scatter = hair, torch.where(hair[:, None], 0.0, 0.05).expand(count, 3)
    return pose, m


CAMERA = look_at(torch.tensor([30.0, -20.0, -600.0]), torch.zeros(3), 50.0, 48)


def test_two_lamps_add_exactly_and_no_lamp_is_black():
    pose, m = head_like()
    one = lamp_rays(Lamp((-1, -1, -1), (2.0, 1.0, 0.5)), pose, splat, size=64)
    two = lamp_rays(
        Lamp((60, 10, -90), (0.2, 0.6, 1.5), 20.0, 250.0, 3), pose, splat, size=64
    )
    none = torch.zeros(3)
    draw = lambda lights, how=picture: how(
        pose, m, lights, *CAMERA, none, 48, draw=splat
    )[0]
    both = draw([one, two])
    assert both.max() > 0.1
    torch.testing.assert_close(both, draw([one]) + draw([two]), atol=2e-6, rtol=1e-5)
    off = lamp_rays(Lamp((-1, -1, -1), (0.0, 0.0, 0.0)), pose, splat, size=64)
    assert draw([off]).abs().max() == 0 and draw([]).abs().max() == 0
    # Shading per pixel uses the same material and stays close on a smooth surface.
    pixel, splats = draw([one], deferred), draw([one])
    assert (pixel - splats).abs().mean() < 0.06 * splats.mean()


def grid_mesh():
    """A closed ball of triangles with outward faces."""
    from scipy.spatial import ConvexHull

    v = equal_directions(400)
    f = torch.as_tensor(ConvexHull(v.numpy()).simplices).long()
    a, b, c = v[f].unbind(1)
    out = (torch.linalg.cross(b - a, c - a) * (a + b + c)).sum(1) > 0
    f[~out] = f[~out][:, [0, 2, 1]]
    return v * 40.0, f


def test_frames_turn_with_the_mesh():
    v, f = grid_mesh()
    torch.manual_seed(1)
    face = torch.randint(len(f), (300,))
    bary = torch.rand(300, 3)
    bary = bary / bary.sum(1, keepdim=True)
    offset = torch.rand(300, 2) - 0.5
    rest = frames.tangent_frames(v, f, f[face], bary)
    eye = torch.eye(3).expand(300, 3, 3)
    torch.testing.assert_close(rest.transpose(1, 2) @ rest, eye, atol=1e-5, rtol=0)
    assert torch.linalg.det(rest).min() > 0.999
    n = F.normalize((v[f[face]] * bary[..., None]).sum(1), dim=-1)
    assert (rest[:, :, 2] * n).sum(1).min() > 0.98
    R = rodrigues(torch.tensor([0.3, -0.5, 0.2]))
    turned = frames.tangent_frames(v @ R.T, f, f[face], bary)
    torch.testing.assert_close(turned, R @ rest, atol=1e-5, rtol=0)
    torch.testing.assert_close(
        frames.bend(turned, offset), frames.bend(rest, offset) @ R.T, atol=1e-5, rtol=0
    )


def test_measured_normals_are_even_where_single_splats_are_noisy():
    torch.manual_seed(5)
    x = torch.cat((torch.rand(4000, 2) * 40, torch.zeros(4000, 1)), 1)
    lean = torch.tensor([math.tan(math.radians(8.0)), 0.0])
    axis = torch.cat((lean + 0.3 * torch.randn(4000, 2), torch.ones(4000, 1)), 1)
    axis = F.normalize(axis, dim=-1) * torch.randn(4000, 1).sign()
    kind = torch.zeros(4000, dtype=torch.long)
    frame = torch.eye(3).expand(4000, 3, 3)
    found = frames.measured_offsets(x, axis, torch.ones(4000), kind, frame)
    inner = ((x[:, :2] - 20).abs() < 15).all(1)
    error = torch.rad2deg(torch.atan((found[inner] - lean).norm(dim=1)))
    assert error.median() < 2.5  # single axes are off by 20 degrees
    assert error.max() < 8.0


def test_a_deep_translucent_layer_is_lit_as_one_surface():
    torch.manual_seed(6)
    x = torch.rand(6000, 3) * torch.tensor([60.0, 60.0, 6.0]) - 30.0
    x[:, 2] += 30.0  # from 0 to 6 mm behind the front, which looks to negative z
    pose = pose_of(x, FRONT.expand(len(x), 3), 1.5, opacity=0.1)
    lamp = torch.tensor([0.0, 0.0, -900.0])
    inner = (x[:, :2].abs() < 20).all(1)
    up = frames.rise(x, pose.normal, torch.exp(-x[:, 2] / 2.0))
    assert up[inner & (x[:, 2] < 1.0)].mean() < 1.0
    assert (up - x[:, 2])[inner & (x[:, 2] > 4.5)].abs().mean() < 1.5
    pose = replace(pose, rise=up)
    assert cast(pose, lamp, splat, size=96)[0][inner].mean() > 0.95
    # A second sheet well in front still takes the light.
    wall = pose_of(sheet(30, 1.5, -25.0), FRONT.expand(1681, 3), 1.5)
    pose = replace(pose, core=(wall.x, wall.q, wall.s, wall.o))
    assert cast(pose, lamp, splat, size=96)[0][inner].mean() < 0.1


def test_core_starts_below_a_neck_that_is_thinner_than_the_mesh():
    v, f = grid_mesh()
    middle = v[f].mean(1)
    normal = F.normalize(middle, dim=-1)
    torch.manual_seed(4)
    skin = F.normalize(torch.randn(6000, 3), dim=-1)
    skin = skin * torch.where(skin[:, :1] > 0, 40.0, 31.0)
    below = frames.sunken(middle, normal, skin)
    thin = middle[:, 0] < -12
    assert below[middle[:, 0] > 12].max() < 1.0  # the mesh cuts its corners
    assert ((below[thin] - 9.0).abs() < 1.2).all()
    x = core_disks(v, f, v / 40.0, 3.0 + below)[0]
    assert (x[thin].norm(dim=1) < 30.0).all()
    assert (x[middle[:, 0] > 12].norm(dim=1) > 35.0).all()


def test_ears_and_neck_are_told_from_hair():
    torch.manual_seed(0)
    part = torch.zeros(900, dtype=torch.long)
    part[300:] = 1  # hair part: 300 ear flesh, 300 loose strands far and near
    x = torch.rand(900, 3) * torch.tensor([30.0, 30.0, 0.5])
    x[600:, 2] += torch.linspace(3, 40, 300)
    color = torch.tensor([[0.4, 0.25, 0.18]]) * (0.8 + 0.4 * torch.rand(900, 1))
    color[600:] = torch.tensor([0.02, 0.015, 0.012]) * (0.5 + torch.rand(300, 1))
    corner = torch.stack((x, x + torch.eye(3)[0], x + torch.eye(3)[1]), 1)
    corner[..., 2] = 0.0
    ear = torch.arange(900) >= 300
    ear[450:600] = False  # flesh of the free cloud on a neck triangle
    x[380:450, 2] += 11.0  # the real ear stands off the mesh
    wisp, shown = torch.zeros(900, dtype=torch.bool), torch.full((900,), 20.0)
    shown[590:600], color[590:600] = 0.0, 0.0  # hidden inside the neck
    kind = frames.tissue(part, x, corner, color, shown, ear, wisp)
    assert (kind[:300] == material.SKIN).all()
    assert (kind[300:450] == material.EAR).float().mean() > 0.97
    assert (kind[450:600] == material.SKIN).float().mean() > 0.97
    assert (kind[600:] == material.HAIR).float().mean() > 0.97


def test_seen_color_is_that_of_the_picture_where_a_splat_shows():
    left, right, behind = (sheet(16, 2.0, z) for z in (0.0, 0.0, 5.0))
    left[:, 0] -= 20.0
    right[:, 0] += 20.0
    behind[:, 0] += 20.0
    x = torch.cat((left, right, behind))
    pose = pose_of(x, FRONT.expand(len(x), 3), 2.0)
    W, K = look_at(torch.tensor([0.0, 0.0, -600.0]), torch.zeros(3), 30.0, 96)
    image = torch.zeros(96, 96, 3)
    image[:48, :, 0], image[48:, :, 1] = 1.0, 1.0  # this camera has x along its rows
    seen, shown = colors_seen(pose.x, pose.q, pose.s, pose.o, [(image, W, K)], splat)
    n = len(left)
    inner = left[:, 0].add(20).abs() < 5
    first, second = seen[:n][inner], seen[n : 2 * n][inner]
    assert (first.argmax(1) == first[0].argmax()).all()
    assert (second.argmax(1) == second[0].argmax()).all()
    assert first[0].argmax() != second[0].argmax()
    assert shown[2 * n :].mean() < 0.1 * shown[n : 2 * n].mean()


def small_material(count=200):
    torch.manual_seed(2)
    kind = torch.arange(count) % len(material.KINDS)
    corners = torch.randint(50, (count, 3), dtype=torch.int32)
    bary = torch.full((count, 3), 1 / 3)
    m = material.Material(kind, corners, bary, 50, 0.2 * torch.randn(count, 2))
    with torch.no_grad():
        m.gloss.normal_()
        m.residual.normal_(0, 0.01)
        m.set_albedo(torch.rand(count, 3) * 0.8 + 0.01)
    return m


def test_saved_material_comes_back(tmp_path):
    m = small_material()
    studio = Studio.even("camera", clips=2, cells=32)
    with torch.no_grad():
        studio.cells.normal_()
    studio.focus(2)
    file = tmp_path / "material.npz"
    material.save(file, m, studio, checkpoint="abc")
    again, light, about = material.load(file)
    assert about["checkpoint"] == "abc" and light.frame == "camera"
    for name in material.CHANNELS:
        torch.testing.assert_close(
            getattr(again.channels(), name),
            getattr(m.channels(), name),
            atol=2e-5,
            rtol=1e-4,
        )
    for name, value in studio.arrays().items():
        torch.testing.assert_close(light.arrays()[name], value)
    arrays, binding, said = material.load_channels(file)
    assert said == about
    assert list(arrays) == [
        "albedo",
        "roughness",
        "specular",
        "coat",
        "coat_roughness",
        "scatter",
        "normal",
    ]
    assert all(v.dtype == np.float32 and len(v) == 200 for v in arrays.values())
    assert arrays["scatter"].min() >= 0 and set(binding) == {"kind", "corners", "bary"}
    white = arrays["albedo"] + arrays["scatter"]
    assert white.max() <= 1.0


@torch.no_grad()
def _capture(count=600, size=32):
    """Photographs of a known ball under a known light that stays with the camera."""
    torch.manual_seed(5)
    v, f = grid_mesh()
    x, n = ball(count, 40.0)
    face = torch.cdist(x, v[f].mean(1)).argmin(1)
    bary = frames.barycentric(x, v[f[face]])
    pose = pose_of(x, n, 3.5, hair=x[:, 1] < -28, radius=48.0)
    pose.frame = frames.tangent_frames(v, f, f[face], bary)
    pose.normal = pose.frame[:, :, 2]
    kind = torch.where(pose.hair, material.HAIR, material.SKIN)
    m = material.Material(kind, f[face].int(), bary, len(v))
    tone = torch.tensor([[0.42, 0.31, 0.24]]) * torch.exp(0.25 * torch.sign(x[:, :1]))
    tone = torch.where(pose.hair[:, None], torch.tensor([[0.02, 0.015, 0.012]]), tone)
    m.set_albedo(tone)
    studio = Studio.even("camera", 2, 32)
    key = F.normalize(torch.tensor([-0.7, -0.6, -0.6]), dim=0)
    with torch.no_grad():
        studio.cells[:] = (0.25 + 5 * torch.exp(6 * (studio.grid @ key - 1)))[:, None]
        studio.cells.log_()
        studio.gains[:] = 0.2
        m.gloss[:, 0] = 1.0
    seen = studio_visibility(pose, studio.grid, splat, size=48)
    shots, dark = [], torch.full((3,), 0.02)
    for i in range(16):
        turn = i * 2 * math.pi / 16
        eye = torch.tensor([math.sin(turn), 0.3 * math.sin(3 * turn), -math.cos(turn)])
        W, K = look_at(400.0 * eye, torch.zeros(3), 46.0, size)
        shot = fit.Shot(0, i % 2, pose, W, K)
        shot.photo = encode(
            fit.studio_picture(m, studio, shot, seen, dark, size, splat)
        )
        shots.append(shot)
    return pose, seen, m, studio, shots, dark, size


def test_material_and_light_are_told_apart_when_the_light_stays_with_the_camera():
    pose, seen, true, light, shots, dark, size = _capture()
    cameras = [s.W for s in shots[::2]]
    albedo, skin = true.channels().albedo.detach(), ~pose.hair
    # What the head trained on these photographs would hold as its mean color.
    color = albedo * fit.survey(true, light, pose, seen, cameras)[0] / math.pi
    error, lost = {}, {}
    for frame in ("camera", "head"):
        studio = Studio.even(frame, 2, 32)
        m = material.Material(true.kind, true.corners, true.bary, 400)
        history = fit.fit(
            m,
            studio,
            [(pose, seen)],
            lambda k: shots[k * 7 % 16],
            cameras,
            color,
            splat,
            dark,
            warm=40,
            steps=90,
            size=size,
            lamps=0,
            log=lambda _: None,
        )
        ratio = torch.log(m.channels().albedo / albedo)[skin]
        # The scale is a convention, so compare the pattern.
        error[frame] = float((ratio - ratio.median(0).values).abs().median())
        lost[frame] = sum(history[-32:]) / 32
        if frame == "camera":
            pull = [
                F.normalize(s.cells.exp().T @ s.grid, dim=1) for s in (studio, light)
            ]
            assert (pull[0] * pull[1]).sum(1).min() > math.cos(math.radians(15))
            tone = fit.luminance(m.channels().albedo[skin]).median()
            assert tone == pytest.approx(material.SKIN_LUMINANCE, rel=0.1)
    assert error["camera"] < 0.06
    # The wrong assumption about the light explains the photographs less well.
    assert lost["head"] > 2 * lost["camera"]
    assert error["head"] > 2 * error["camera"]


def test_skin_under_hair_does_not_turn_white_but_moles_stay_dark():
    count = 60
    kind = torch.zeros(count, dtype=torch.long)
    kind[40:] = material.EAR
    corners = torch.zeros(count, 3, dtype=torch.int32)
    m = material.Material(
        kind, corners, torch.full((count, 3), 1 / 3), 1, torch.zeros(count, 2)
    )
    skin = torch.tensor([0.60, 0.36, 0.24])
    color = skin.repeat(count, 1)
    color[:3] = 0.03  # a mole
    color[40:] = 0.9  # an ear that got too little light
    m.set_albedo(color)
    studio = Studio.even("camera", clips=2, cells=32)
    edges = torch.zeros(1, dtype=torch.long)
    graph = (edges, edges + 1, torch.ones(1)), torch.arange(count)
    optimizer = torch.optim.Adam([m.color], lr=0.05)
    normal = m.normal.detach().clone()
    for _ in range(400):
        optimizer.zero_grad()
        fit.prior_loss(m, studio, None, graph, fit.Priors(), normal).backward()
        optimizer.step()
    albedo = 0.95 * m.color.sigmoid().detach()
    usual = albedo[10:40].median(0).values
    ear = albedo[40:].mean(0)
    assert ear.mean() < 1.5 * usual.mean()
    assert (ear / ear.mean() - usual / usual.mean()).abs().max() < 0.35
    assert albedo[:3].mean() < 0.05


def test_light_stays_white_with_its_lamps_included():
    m = small_material(60)
    studio = Studio.even("camera", clips=2, cells=32)
    studio.focus(3)
    with torch.no_grad():  # Blue lamps in a white room, as orange skin asks for.
        studio.lamps += torch.tensor([-1.0, 0.2, 0.8])
    edges = torch.zeros(1, dtype=torch.long)
    graph = (edges, edges + 1, torch.ones(1)), torch.arange(60)
    optimizer = torch.optim.Adam(studio.parameters(), lr=0.02)
    normal = m.normal.detach().clone()
    for _ in range(300):
        optimizer.zero_grad()
        fit.prior_loss(m, studio, None, graph, fit.Priors(), normal).backward()
        optimizer.step()
    lamps = studio.lamps.detach()
    power = 4 * np.pi * studio.cells.detach().exp().mean(0) + lamps.exp().sum(0)
    assert float(power.max() / power.min()) < 1.01
    assert float(torch.exp(lamps.amax(1) - lamps.amin(1)).max()) < 1.5
