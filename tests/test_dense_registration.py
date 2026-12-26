"""CPU checks of dense matching and dense bundle adjustment, on synthetic textured surfaces."""

import sys
from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from gaussian_head_actor.raw import pipeline
from gaussian_head_actor.raw.dense_bundle import (
    Grid,
    adjust,
    adjust_thinned,
    cost,
    exponential,
    middle,
    move,
    reduce,
    refine_depth,
    reliability,
)
from gaussian_head_actor.raw.dense_feature import FeatureMatcher, discriminant, load_backbone
from gaussian_head_actor.raw.dense_match import Matcher, subject
from gaussian_head_actor.raw.dense_register import GAPS, Views, follow_clips, register

RADII = np.array([75.0, 105.0, 90.0])


def _orbit(angles, tilt=0.0, distance=1500.0):
    """Cameras that look at the origin from the given azimuths and elevations, in radians."""
    result = []
    for a, b in np.broadcast(angles, tilt):
        forward = -np.array([np.sin(a) * np.cos(b), np.sin(b), -np.cos(a) * np.cos(b)])
        right = np.cross([0.0, 1.0, 0.0], forward)
        right /= np.linalg.norm(right)
        R = np.stack((right, np.cross(forward, right), forward))
        W = np.eye(4)
        W[:3, :3], W[:3, 3] = R, [0, 0, distance]
        result.append(W)
    return torch.as_tensor(np.stack(result))


def _depth(W, focal, xy, size):
    """Depth along the optical axis of the first hit of an ellipsoid, or nan."""
    ray = (
        torch.cat(((xy - size / 2) / focal, torch.ones_like(xy[..., :1])), -1)
        @ W[:3, :3]
    )
    eye = -W[:3, :3].T @ W[:3, 3]
    r = torch.as_tensor(RADII)
    a, b, c = (
        (ray / r).square().sum(-1),
        (ray / r * eye / r).sum(-1),
        (eye / r).square().sum() - 1,
    )
    return (-b - (b * b - a * c).clamp_min(0).sqrt()) / a.where(
        b * b > a * c, torch.tensor(torch.nan, dtype=a.dtype)
    )


def _grid(noise=0.0, outliers=0.0, size=240, focal=(1100.0, 900.0)):
    torch.manual_seed(0)
    angles = np.r_[np.arange(10) * 0.12, np.arange(6) * 0.12 + 0.2]
    pose = _orbit(angles, np.r_[np.zeros(10), np.linspace(-0.4, 0.4, 6)])
    clip = torch.tensor([0] * 10 + [1] * 6)
    axis = torch.arange(6.0, size, 12, dtype=torch.float64)
    pixel = (
        torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1)
        .reshape(-1, 2)
        .expand(16, -1, 2)
        .clone()
    )
    f = torch.tensor(focal, dtype=torch.float64)
    depth = torch.stack(
        [_depth(W, f[c], p, size) for W, c, p in zip(pose, clip, pixel)]
    )
    seen = depth.isfinite()
    grid = Grid(
        pose,
        f.log(),
        clip,
        torch.full((2,), size / 2, dtype=torch.float64),
        pixel,
        1 / depth.nan_to_num(1500.0),
        None,
        None,
        None,
    )
    grid.target = torch.stack([(torch.arange(16) + k) % 16 for k in (1, 2, 5, 14)], 1)
    world = grid.points()
    match, root = [], []
    for e in range(4):
        W = pose[grid.target[:, e]]
        y = torch.einsum("nac,nkc->nka", W[:, :3, :3], world) + W[:, None, :3, 3]
        uv = (
            f[clip[grid.target[:, e]]][:, None, None] * y[..., :2] / y[..., 2:]
            + size / 2
        )
        # Occluded points belong to the far side of the ellipsoid.
        first = torch.stack(
            [
                _depth(w, f[c], p, size)
                for w, c, p in zip(W, clip[grid.target[:, e]], uv)
            ]
        )
        ok = seen & ((first - y[..., 2]).abs() < 0.5)
        match.append(uv + noise * torch.randn_like(uv))
        root.append(ok[..., None, None] * torch.eye(2, dtype=torch.float64))
    grid.match, grid.root = torch.stack(match, 1), torch.stack(root, 1)
    if outliers:
        wrong = torch.rand(grid.match.shape[:3]) < outliers
        grid.match[wrong] += 25 * torch.randn(int(wrong.sum()), 2, dtype=torch.float64)
    return grid, seen


def _align(x, y):
    """Similarity of least squares between two point sets."""
    a, b = x - x.mean(0), y - y.mean(0)
    u, s, v = torch.linalg.svd(b.T @ a)
    d = torch.tensor([1.0, 1.0, torch.sign(torch.det(u @ v))], dtype=x.dtype)
    return (a @ (u * d @ v).T) * (s * d).sum() / a.square().sum() + y.mean(0)


def _disturb(grid, angle=0.03, shift=25.0, depth=0.04, lens=0.12):
    torch.manual_seed(1)
    n = len(grid.pose)
    twist = torch.randn(n, 6, dtype=torch.float64) * torch.tensor(
        [angle] * 3 + [shift] * 3
    )
    grid.pose = exponential(twist) @ grid.pose
    grid.log_focal = grid.log_focal + lens * torch.tensor(
        [1.0, -1.0], dtype=torch.float64
    )
    grid.inverse = grid.inverse * (1 + depth * torch.randn_like(grid.inverse))
    return grid


def test_system_is_the_derivative_of_the_cost():
    grid, _ = _grid()
    _disturb(grid, 0.004, 2.0, 0.003, 0.01)
    pivot = middle(grid)
    _, gradient, _, kept, value = reduce(grid, 0.0, pivot)
    assert value == pytest.approx(cost(grid))
    pose, lens = (
        torch.zeros(16, 6, dtype=torch.float64),
        torch.zeros(2, dtype=torch.float64),
    )
    leaves = [t.requires_grad_() for t in (pose, lens, grid.inverse.clone())]
    pose, lens, inverse = move(
        replace(grid, inverse=leaves[2]), leaves[0], leaves[1], pivot
    )
    moved = replace(grid, pose=pose, log_focal=lens, inverse=inverse)
    r = moved.residual(torch.arange(16))[0]
    (0.5 * torch.log1p(r.square().sum(-1))).sum().backward()
    direct = torch.cat((leaves[0].grad.flatten(), leaves[1].grad))
    # The reduced gradient subtracts what the depths can absorb.
    for part, index, couple, mass, pull in kept:
        torch.testing.assert_close(pull, leaves[2].grad[part], atol=1e-6, rtol=1e-6)
        direct.index_add_(
            0,
            index.flatten(),
            -torch.einsum("bka,bk->ba", couple, pull / mass).flatten(),
        )
    torch.testing.assert_close(gradient, direct, atol=1e-6, rtol=1e-6)


def test_bundle_recovers_shape_cameras_and_both_lenses():
    grid, seen = _grid()
    world, focal = grid.points()[seen], grid.log_focal.exp()
    _disturb(grid)
    history = adjust(grid, iterations=40, scale=30.0) + adjust(
        grid, iterations=40, tolerance=0.0
    )
    assert history[-1] < 1e-8 * history[0]
    torch.testing.assert_close(grid.log_focal.exp(), focal, rtol=1e-4, atol=0)
    used = grid.root.abs().sum((1, 3, 4))[seen] > 0
    miss = (_align(grid.points()[seen][used], world[used]) - world[used]).norm(dim=1)
    assert miss.max() < 0.05


def test_single_precision_pixels_reach_the_same_cameras(monkeypatch):
    grid, seen = _grid()
    world, focal = grid.points()[seen], grid.log_focal.exp()
    monkeypatch.setattr(Grid, "kind", torch.float32)
    _disturb(grid, 0.01, 8.0, 0.01, 0.04)
    adjust(grid, iterations=40, scale=30.0)
    adjust(grid, iterations=40)
    assert grid.pose.dtype == torch.float64
    torch.testing.assert_close(grid.log_focal.exp(), focal, rtol=1e-3, atol=0)
    used = grid.root.abs().sum((1, 3, 4))[seen] > 0
    assert (_align(grid.points()[seen][used], world[used]) - world[used]).norm(
        dim=1
    ).max() < 0.05


def test_thinned_adjustment_settles_every_depth():
    grid, seen = _grid()
    world = grid.points()[seen]
    _disturb(grid, 0.01, 8.0, 0.01, 0.04)
    for scale in (30.0, 1.0):
        adjust_thinned(grid, every=3, scale=scale, iterations=40)
    refine_depth(grid, iterations=8)
    used = grid.root.abs().sum((1, 3, 4))[seen] > 0
    assert (_align(grid.points()[seen][used], world[used]) - world[used]).norm(
        dim=1
    ).max() < 0.05


def test_bundle_tolerates_noise_and_gross_mismatches():
    grid, seen = _grid(noise=0.15, outliers=0.1)
    world, focal = grid.points()[seen], grid.log_focal.exp()
    _disturb(grid, 0.01, 8.0, 0.01, 0.04)
    for scale in (10.0, 3.0, 0.5):
        adjust(grid, iterations=30, scale=scale)
    assert (grid.log_focal.exp() / focal - 1).abs().max() < 0.02
    sigma, error, count = reliability(grid)
    good = (count[seen] >= 3) & (sigma[seen] < sigma[seen].median() * 2)
    miss = (_align(grid.points()[seen][good], world[good]) - world[good]).norm(dim=1)
    assert miss.median() < 0.8
    assert error[seen][good].median() < 6.0


def _texture(xyz):
    """Smooth random color on the surface, bright enough to stand off the backdrop."""
    rng = np.random.default_rng(3)
    wave = rng.normal(size=(40, 3)) * rng.uniform(0.02, 0.25, (40, 1))
    value = np.sin(xyz @ wave.T + rng.uniform(0, 6.28, 40)) @ rng.normal(size=40) / 9.0
    return np.stack(
        (0.45 + 0.3 * value, 0.32 + 0.24 * value, 0.26 + 0.2 * value), -1
    ).clip(0.02, 0.72)


def _photo(W, focal, size=192):
    v, u = np.mgrid[:size, :size] + 0.5
    xy = torch.as_tensor(np.stack((u, v), -1))
    z = _depth(W, focal, xy, size)
    ray = (
        torch.cat(
            ((xy - size / 2) / focal, torch.ones(size, size, 1, dtype=torch.float64)),
            -1,
        )
        * z[..., None]
    )
    world = ((ray - W[:3, 3]) @ W[:3, :3]).numpy()
    image = np.full((size, size, 3), 0.8)
    inside = np.isfinite(world).all(-1)
    image[inside] = _texture(world[inside])
    return (image * 255).round().astype(np.uint8), z


def test_matcher_follows_a_turning_surface_to_a_tenth_of_a_pixel():
    size, focal = 192, 1000.0
    pose = _orbit(np.array([0.0, 0.03, 0.06]))
    frames, depth = zip(*[_photo(W, focal, size) for W in pose])
    frames = np.stack(frames)
    mask = subject(frames, margin=8, device="cpu")
    p = torch.nonzero(mask[0])[::23].flip(1).float() + 0.5
    matcher = Matcher(frames, device="cpu", levels=3)
    for j in (1, 2):
        z = depth[0][p[:, 1].long(), p[:, 0].long()]
        ray = torch.cat(
            (
                (p.double() - size / 2) / focal,
                torch.ones(len(p), 1, dtype=torch.float64),
            ),
            1,
        )
        y = (
            pose[j]
            @ torch.linalg.inv(pose[0])
            @ torch.cat((ray * z[:, None], torch.ones(len(p), 1)), 1).T
        ).T
        truth = focal * y[:, :2] / y[:, 2:3] + size / 2
        s = torch.zeros(len(p), dtype=torch.long)
        q, root = matcher.follow(
            s, s + j, p, p.clone(), radius=6, iterations=((2, 6), (1, 5), (0, 6))
        )
        ok = root.abs().sum((1, 2)) > 0
        assert ok.float().mean() > 0.8
        assert (q[ok] - truth[ok]).norm(dim=1).median() < 0.1


def test_matcher_rejects_a_different_picture():
    frames = np.random.default_rng(5).integers(40, 160, (2, 96, 96, 3)).astype(np.uint8)
    frames[:, :8] = frames[:, -8:] = 204
    p = torch.rand(200, 2) * 60 + 18
    s = torch.zeros(200, dtype=torch.long)
    _, root = Matcher(frames, device="cpu", levels=2).follow(
        s, s + 1, p, p.clone(), iterations=((1, 3), (0, 3))
    )
    assert (root.abs().sum((1, 2)) > 0).float().mean() < 0.05


def test_steps_in_time_tie_every_frame_to_the_next():
    """With even steps alone, odd and even frames of a take settle into two separate turns."""
    linked = {0}
    for _ in range(40):
        linked |= {
            i + s * g
            for i in linked
            for g in GAPS
            for s in (1, -1)
            if 0 <= i + s * g < 40
        }
    assert linked == set(range(40))


def _two_clips(size=192, focal=(1000.0, 800.0)):
    """Two turns around one textured solid, filmed with different lenses."""
    turns = np.linspace(-0.45, 0.45, 26), np.linspace(-0.3, 0.3, 18)
    pose = [_orbit(turns[0]), _orbit(turns[1], 0.12, 1300.0)]
    clips = {
        str(c): np.stack([_photo(W, f, size)[0] for W in pose[c]])
        for c, f in enumerate(focal)
    }
    return clips, pose


def _tokens(images):
    """Stands in for a vision transformer: random filters around every cell of 14 pixels."""
    generator = torch.Generator().manual_seed(4)
    found = []
    for wide in (28, 70):
        small = F.avg_pool2d(images, wide // 14)
        kernel = torch.randn(24, 3, 14, 14, generator=generator)
        side = small.shape[-1]
        tokens = F.conv2d(F.pad(small, (7,) * 4, mode="replicate"), kernel)
        found.append(
            F.interpolate(
                tokens[..., :side, :side],
                size=[n // 14 for n in images.shape[2:]],
                mode="bilinear",
                align_corners=False,
            )
        )
    return torch.cat(found, 1)


def test_features_recognize_a_place_that_patches_miss():
    size, focal = 192, (1000.0, 800.0)
    clips, pose = _two_clips(size, focal)
    views = Views(clips, "cpu")
    features = FeatureMatcher(views, follow_clips(views, (4, 8)), _tokens)
    assert features.found > 0.7 and features.spread < 6
    i, j = 13, 26 + 9
    p = views.pixel[i][views.valid[i]]
    z = _depth(pose[0][13], focal[0], p.double(), size)
    ray = torch.cat(((p.double() - size / 2) / focal[0], torch.ones(len(p), 1)), 1)
    x = (ray * z[:, None] - pose[0][13][:3, 3]) @ pose[0][13][:3, :3]
    y = x @ pose[1][9][:3, :3].T + pose[1][9][:3, 3]
    truth = (focal[1] * y[:, :2] / y[:, 2:] + size / 2).float()
    torch.manual_seed(2)
    push = F.normalize(torch.randn_like(p), dim=1) * 24
    s, t = torch.full((len(p),), i), torch.full((len(p),), j)
    warp = 0.92 * torch.eye(2).expand(len(p), 2, 2)
    right, wrong = {}, {}
    for name, matcher in (("patch", views.matcher), ("both", features)):
        q, root = matcher.follow(
            s, t, p, truth + push, warp, iterations=((2, 4), (1, 4), (0, 4))
        )
        miss = (q - truth).norm(dim=1)
        kept = root.abs().amax((1, 2)) > 0
        right[name] = (kept & (miss < 1)).float().mean()
        wrong[name] = (kept & (miss > 3)).float().mean()
    assert right["both"] > right["patch"] + 0.2
    assert wrong["both"] <= wrong["patch"]


def test_discriminant_ignores_what_changes_between_two_looks():
    generator = torch.Generator().manual_seed(1)
    place = torch.randn(4000, 6, generator=generator)
    look = [5 * torch.randn(4000, 4, generator=generator) for _ in range(2)]
    turn = torch.linalg.qr(torch.randn(10, 10, generator=generator))[0]
    a, b = (torch.cat((place, v), 1) @ turn for v in look)
    mean, basis = discriminant(a, b, 6)
    a, b = ((v - mean.float()) @ basis.T.float() for v in (a, b))
    assert ((a - b).square().mean() / a.square().mean()) < 0.05


def test_missing_weights_leave_the_patches_alone(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "timm", None)
    assert load_backbone("cpu") is None
    assert "patches alone" in capsys.readouterr().out


@pytest.mark.parametrize("backbone", [None, _tokens])
def test_two_clips_register_in_one_frame(backbone):
    size, focal = 192, (1000.0, 800.0)
    clips, pose = _two_clips(size, focal)
    views, grid = register(
        clips, device="cpu", focal=900.0, backbone=backbone, verbose=False
    )
    eye = lambda W: -torch.einsum("nji,nj->ni", W[:, :3, :3], W[:, :3, 3])
    seen = views.valid & (reliability(grid)[2] >= 3)
    truth = torch.cat(pose)
    world = []
    for i, W in enumerate(truth):
        f = focal[int(views.clip[i])]
        z = _depth(W, f, views.pixel[i].double(), size)
        ray = torch.cat(
            (
                (views.pixel[i].double() - size / 2) / f,
                torch.ones(len(z), 1, dtype=torch.float64),
            ),
            1,
        )
        world.append((ray * z[:, None] - W[:3, 3]) @ W[:3, :3])
    world = torch.stack(world)
    seen &= world.isfinite().all(-1)
    miss = (_align(grid.points()[seen], world[seen]) - world[seen]).norm(dim=1)
    assert miss.median() < 0.01 * RADII.mean()
    # Directions between the cameras of both clips, free of the common frame.
    look = (
        grid.pose[:, 2, :3] @ grid.pose[:, 2, :3].T,
        truth[:, 2, :3] @ truth[:, 2, :3].T,
    )
    assert (
        torch.rad2deg(
            (look[0].clamp(-1, 1).acos() - look[1].clamp(-1, 1).acos()).abs()
        ).max()
        < 1.0
    )
    ratio = grid.log_focal.exp() / eye(grid.pose).norm(dim=1)[[0, 26]]
    assert ratio.isfinite().all()


def test_pipeline_selects_the_dense_route_only_on_request():
    data = dict.fromkeys(
        (
            "gnm_model",
            "vertex_groups_dir",
            "horizontal",
            "vertical",
            "landmarks",
            "mesh_tflite",
        ),
        "x",
    )
    sparse, dense = (
        pipeline.steps(data),
        pipeline.steps(dict(data, dense_registration=True)),
    )
    changed = {name for name in sparse if sparse[name] != dense[name]}
    assert changed == {"cameras", "stereo"}
    assert all(dense[name] == [*sparse[name], "--dense"] for name in changed)
