"""CPU checks of the tomographic error volume against quadrature and brute-force compositing."""

import math

import numpy as np
import pytest
import torch

from gaussian_head_actor.volumetric.base_rig import quat_to_rotmat
from gaussian_head_actor.volumetric.train.error_volume import (
    EPANECHNIKOV,
    SUPPORT,
    ErrorGuide,
    ErrorVolume,
    error_map,
    line_integral,
    rank,
    relocate_splats,
    spread_points,
    surface_weight,
)
from gaussian_head_actor.volumetric.train.losses import fullres_dssim


def _camera(yaw=0.0, size=48, distance=900.0, focal=1100.0):
    a = math.radians(yaw)
    W = torch.eye(4, dtype=torch.float64)
    W[:3, :3] = torch.tensor(
        [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
    )
    W[2, 3] = distance
    K = torch.tensor(
        [[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]], dtype=torch.float64
    )
    return W, K


def _volume(points, budget=None, **options):
    options.setdefault("pixel", 0.8)
    return ErrorVolume(
        points,
        budget or len(points),
        steps=200,
        device="cpu",
        dtype=torch.float64,
        **options,
    )


def _composite(x, q, s, o, c, W, K, width, height, *, eps2d=0.0, **_):
    """Reference front-to-back compositor with the raster interface the guide expects."""
    W, K = W[0].to(x), K[0].to(x)
    m = x @ W[:3, :3].T + W[:3, 3]
    frame = W[:3, :3] @ quat_to_rotmat(q) * s[:, None]
    J = torch.zeros(len(x), 2, 3, dtype=x.dtype)
    J[:, 0, 0], J[:, 1, 1] = K[0, 0] / m[:, 2], K[1, 1] / m[:, 2]
    J[:, 0, 2], J[:, 1, 2] = (
        -K[0, 0] * m[:, 0] / m[:, 2] ** 2,
        -K[1, 1] * m[:, 1] / m[:, 2] ** 2,
    )
    cov = J @ frame @ frame.transpose(1, 2) @ J.transpose(1, 2) + eps2d * torch.eye(
        2, dtype=x.dtype
    )
    P = torch.linalg.inv(cov)
    uv = m[:, :2] / m[:, 2:] * K[[0, 1], [0, 1]] + K[:2, 2]
    v, u = torch.meshgrid(
        torch.arange(height) + 0.5, torch.arange(width) + 0.5, indexing="ij"
    )
    d = torch.stack((u, v), -1)[None].to(x) - uv[:, None, None]
    alpha = o[:, None, None] * torch.exp(
        -0.5 * torch.einsum("nhwi,nij,nhwj->nhw", d, P, d)
    )
    order = m[:, 2].argsort()
    front = torch.cumprod(
        torch.cat((torch.ones_like(alpha[:1]), 1 - alpha[order]))[:-1], 0
    )
    weight = torch.zeros_like(alpha).index_copy(0, order, alpha[order] * front)
    info = {
        "conics": torch.stack((P[:, 0, 0], P[:, 0, 1], P[:, 1, 1]), -1)[None],
        "radii": torch.ones(1, len(x)),
        "weight": weight,
    }
    _composite.weight = weight.detach()
    return (
        torch.einsum("nhw,nc->hwc", weight, c)[None],
        weight.sum(0)[None, ..., None],
        info,
    )


@pytest.mark.parametrize(
    "kernel,cutoff", [("gaussian", SUPPORT), ("epanechnikov", EPANECHNIKOV)]
)
def test_line_integrals_match_quadrature_and_gradients(kernel, cutoff):
    r2 = torch.linspace(0, cutoff * 0.98, 23, dtype=torch.float64)
    s = torch.linspace(-1, 1, 200_001, dtype=torch.float64)
    half = (cutoff - r2).sqrt()
    t = r2[:, None] + (half[:, None] * s).square()
    density = torch.exp(-0.5 * t) if kernel == "gaussian" else 1 - t / cutoff
    torch.testing.assert_close(
        line_integral(r2, kernel),
        torch.trapezoid(density, s, dim=1) * half,
        rtol=1e-7,
        atol=1e-9,
    )
    assert line_integral(torch.tensor([cutoff * 1.001]), kernel).item() == 0
    assert torch.autograd.gradcheck(
        lambda a: line_integral(a, kernel), r2[:-1].clone().requires_grad_()
    )


@pytest.mark.parametrize("kernel", ["gaussian", "epanechnikov"])
def test_projection_is_the_exact_integral_of_one_density(kernel):
    rng = np.random.default_rng(3)
    points = rng.uniform(-9, 9, (7, 3))
    ev = _volume(points, kernel=kernel)
    with torch.no_grad():
        ev.q.copy_(torch.as_tensor(rng.normal(size=(7, 4))))
        ev.log_s.copy_(torch.as_tensor(rng.uniform(0.5, 3.0, (7, 3))).log())
    W, K = _camera(25)
    tau = ev.render(W, K, 48)
    # Integrate the same prefiltered field numerically in camera depth.
    v, u = torch.meshgrid(torch.arange(48) + 0.5, torch.arange(48) + 0.5, indexing="ij")
    ray = torch.stack(
        ((u - 24) / 1100, (v - 24) / 1100, torch.ones_like(u)), -1
    ).double()
    z = torch.linspace(870, 930, 6001, dtype=torch.float64)
    total = torch.zeros(48, 48, dtype=torch.float64)
    for i in range(7):
        m = W[:3, :3] @ ev.x[i] + W[:3, 3]
        sd = (ev.log_s[i].exp() ** 2 + (m[2] / 1100) ** 2 / ev.cutoff).sqrt()
        A = (W[:3, :3] @ quat_to_rotmat(ev.q[i])).T / sd[:, None]
        r2 = ((ray[:, :, None] * z[:, None] - m) @ A.T).square().sum(-1)
        f = torch.exp(-0.5 * r2) if kernel == "gaussian" else 1 - r2 / ev.cutoff
        rho = ev.log_d[i].exp() * (ev.log_s[i].exp() / sd).prod()
        total += (
            rho * torch.trapezoid(f * (r2 < ev.cutoff), z, dim=-1) * ray.norm(dim=-1)
        )
    torch.testing.assert_close(tau.detach(), total.detach(), rtol=2e-3, atol=2e-4)
    torch.testing.assert_close(ev.render(W, K, 48, chunk=1), tau)


def test_hidden_ellipsoids_are_skipped_without_changing_the_picture():
    rng = np.random.default_rng(2)
    ev = _volume(
        rng.uniform(-60, 60, (300, 3)) * [0.4, 0.4, 3.0], pixel=1.0, beta=0.002
    )
    with torch.no_grad():
        ev.log_s.fill_(
            0.4
        )  # small enough that few footprints reach the open strip at the left
    W, K = _camera(15)
    v, u = torch.meshgrid(torch.arange(48.0), torch.arange(48.0), indexing="ij")
    surface = (870 + u + 0.3 * v, torch.full((48, 48), 2.0), (u < 6) * 1.0)
    evaluate, seen = ev._chords, []
    ev._chords = lambda m, *rest: seen.append(len(m)) or evaluate(m, *rest)
    tau = ev.render(W, K, 48, surface)
    used = sum(seen)
    seen.clear()
    ev._near_surface = lambda ids, *rest: torch.ones_like(ids, dtype=torch.bool)
    full = ev.render(W, K, 48, surface)
    torch.testing.assert_close(tau, full, rtol=0, atol=1e-3 * full.max().item())
    assert used < 0.7 * sum(seen)


def test_block_sizes_trade_waste_against_calls():
    counts = np.zeros(41, dtype=int)
    counts[[4, 5, 40]] = 100_000, 100_000, 5
    assert ErrorVolume._spans(counts) == [5, 40]
    assert ErrorVolume._spans(counts, overhead=0) == [4, 5, 40]
    assert ErrorVolume._spans(np.zeros(1, dtype=int)) == []


def test_projection_gradients_with_surface_weights():
    ev = _volume(np.array([[0.0, 0, 0], [2.0, 1, 4]]), pixel=2.0)
    W, K = _camera(10, size=9)
    surface = (
        torch.full((9, 9), 899.0),
        torch.full((9, 9), 4.0),
        torch.full((9, 9), 0.2),
    )
    start = [t.detach().clone() for t in ev.parameters()]
    start[1] += torch.tensor([0.0, 0.1, 0.2, 0.05])
    start[2] += torch.tensor([0.0, 0.2, -0.1])

    def f(*values):
        ev.x, ev.q, ev.log_s, ev.log_d = values
        return ev.render(W, K, 9, surface)

    assert torch.autograd.gradcheck(
        f, [t.requires_grad_() for t in start], eps=1e-6, atol=1e-5, rtol=1e-3
    )


def test_surface_weight_limits_and_overlap_identity():
    one = torch.ones((), dtype=torch.float64)
    assert surface_weight(one * 5, one, one * 900, one, one) == 1
    sharp = surface_weight(one * 900, one * 0, one * 900, one, one * 0)
    torch.testing.assert_close(sharp, one)
    # The weight is the surface distribution averaged over the ellipsoid's depth profile.
    z = torch.linspace(-400, 400, 80_001, dtype=torch.float64)
    wide = 9.0 + (0.02 * 100) ** 2
    average = torch.trapezoid(
        torch.exp(-0.5 * (z - 3) ** 2 / 25)
        / math.sqrt(2 * math.pi * 25)
        * torch.exp(-0.5 * z**2 / wide),
        z,
    )
    torch.testing.assert_close(
        surface_weight(one * 103, one * 25, one * 100, one * 9, one * 0), average
    )
    # Free space keeps error in front of an opaque surface out of the ray.
    assert surface_weight(one * 700, one, one * 900, one, one * 0) < 1e-12


def test_rigid_motion_carries_the_volume():
    points = np.array([[0.0, 0, 0], [5.0, -3, 2], [-4.0, 6, 1]])
    ev, moved = _volume(points, anchor=[4, 9, 2]), _volume(points)
    a = math.radians(20)
    turn = torch.tensor(
        [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]],
        dtype=torch.float64,
    )
    with torch.no_grad():
        ev.log_s[:, 0] += 0.4
        moved.log_s.copy_(ev.log_s)
        moved.x.copy_(ev.x @ turn.T + 1.5)
        moved.q.copy_(torch.tensor([math.cos(a / 2), 0, 0, math.sin(a / 2)]))
    W, K = _camera(5)
    motion = (
        turn.expand(3, 3, 3),
        torch.zeros(3, 3, dtype=torch.float64),
        torch.full((3, 3), 1.5, dtype=torch.float64),
    )
    torch.testing.assert_close(
        ev.render(W, K, 48, motion=motion), moved.render(W, K, 48)
    )


def test_volume_localizes_error_from_many_views():
    rng = np.random.default_rng(1)
    points = rng.uniform(-16, 16, (400, 3))
    ev = _volume(points, pixel=1.0)
    hot = torch.tensor([7.0, -4.0, -6.0], dtype=torch.float64)
    views = [_camera(y, size=40) for y in range(-60, 61, 15)]
    maps = []
    for W, K in views:
        m = W[:3, :3] @ hot + W[:3, 3]
        center = m[:2] / m[2] * 1100 + 20
        v, u = torch.meshgrid(
            torch.arange(40) + 0.5, torch.arange(40) + 0.5, indexing="ij"
        )
        maps.append(
            0.4
            * torch.exp(-((u - center[0]) ** 2 + (v - center[1]) ** 2) / 12).double()
        )
    before = sum(
        (ev.render(*c, 40) - e).square().mean().item() for c, e in zip(views, maps)
    )
    for step in range(200):
        j = step % len(views)
        ev.fit(maps[j], *views[j])
        if step in (60, 100, 140):
            ev.relocate()
            assert len(ev.x) == 400
    after = sum(
        (ev.render(*c, 40) - e).square().mean().item() for c, e in zip(views, maps)
    )
    mass = ev.log_d.exp() * ev.log_s.exp().prod(1)
    assert after < 0.1 * before
    heavy = mass.topk(5).indices
    assert (ev.x[heavy] - hot).norm(dim=1).max() < 5
    assert (
        (ev.x[heavy] * mass[heavy, None]).sum(0) / mass[heavy].sum() - hot
    ).norm() < 1


def test_error_map_reproduces_the_training_loss():
    a, b = torch.rand(24, 24, 3), torch.rand(24, 24, 3)
    e = error_map(a, b)
    torch.testing.assert_close(
        e.mean(), 0.8 * (a - b).abs().mean() + 0.4 * fullres_dssim(a, b)
    )
    assert error_map(a, a).abs().max() < 1e-5


def test_guide_scores_equal_blended_error_and_peak_visibility():
    rng = np.random.default_rng(5)
    x = torch.tensor(
        np.r_[rng.uniform(-10, 10, (11, 3)), [[0, 0, 40.0]]], dtype=torch.float32
    )
    q = torch.tensor(rng.normal(size=(12, 4)), dtype=torch.float32)
    q /= q.norm(dim=1, keepdim=True)
    s = torch.full((12, 3), 2.0)
    s[-2] = 30.0
    x[-2] = torch.tensor([0.0, 0, 20])
    o = torch.full((12,), 0.7)
    o[-2] = 0.9999
    W, K = (t.float() for t in _camera(0, size=32))
    volume = ErrorVolume(x.numpy(), 40, pixel=1.0, steps=10, device="cpu")
    guide = ErrorGuide(volume, 12, warmup=4, eps=0.0, rasterize=_composite)
    pred, target = torch.rand(32, 32, 3), torch.rand(32, 32, 3)
    tau = guide.observe(x, q, s, o, W, K, pred, target)
    weight = _composite.weight
    torch.testing.assert_close(
        guide.score, (weight * tau).sum((1, 2)), rtol=1e-4, atol=1e-5
    )
    everything = torch.ones(12, dtype=torch.bool)
    assert not guide.redundant(everything).any()
    for _ in range(63):
        guide.observe(x, q, s, o, W, K, pred, target)
    torch.testing.assert_close(
        guide.weight / 64, weight.sum((1, 2)), rtol=1e-4, atol=1e-4
    )
    expected = 2 * weight.square().sum((1, 2)) / weight.sum((1, 2))
    torch.testing.assert_close(
        guide.impact, expected.clamp_max(1), rtol=0.45, atol=1e-3
    )
    # The splat behind an opaque wall can be moved. The half visible wall cannot.
    assert guide.impact[-1] < 0.01 and guide.impact[-2] > 0.2
    assert torch.where(guide.redundant(everything))[0].tolist() == [11]
    assert not guide.redundant(everything, share=0.0).any()
    assert not volume.x.grad.isnan().any() and guide.gamma == 1


def test_source_selection_follows_gradients_then_error():
    volume = ErrorVolume(
        np.random.default_rng(0).normal(size=(9, 3)),
        9,
        pixel=0.1,
        steps=1,
        device="cpu",
    )
    guide = ErrorGuide(volume, 1000, warmup=10, rasterize=_composite)
    gradient = torch.arange(1000.0)
    guide.score = torch.arange(1000.0).flip(0) ** 4
    eligible = torch.ones(1000, dtype=torch.bool)
    eligible[::7] = False
    early = guide.sources(gradient, 100, eligible)
    guide.steps = 10
    late = guide.sources(gradient, 100, eligible)
    for ids in (early, late):
        assert len(ids.unique()) == 100 and eligible[ids].all()
    # The proportional fifth always lands on error. The rest starts with gradients alone.
    assert early[:80].float().mean() > 600 > late[:80].float().mean()
    assert early[80:].float().mean() < 350 and late[80:].float().mean() < 350
    assert len(guide.sources(gradient, 2000, eligible)) == int(eligible.sum())
    torch.testing.assert_close(
        rank(torch.tensor([5.0, 1.0, 3.0])), torch.tensor([1.0, 0.0, 0.5])
    )


def test_relocation_keeps_the_budget_and_splits_symmetrically():
    params = [
        torch.zeros(5, 3),
        torch.tensor([[1.0, 0, 0, 0]]).repeat(5, 1),
        torch.tensor([[0.5, 2.0, 1.0]]).repeat(5, 1).log(),
        torch.zeros(5),
        torch.rand(5, 3),
    ]
    params[0][3] = 50
    opt = torch.optim.Adam([{"params": [t.requires_grad_()]} for t in params], lr=0.0)
    sum(t.sum() for t in params).backward()
    opt.step()
    color = params[4][1].clone()
    relocate_splats(params, opt, torch.tensor([1]), torch.tensor([3]))
    x = params[0].detach()
    assert len(x) == 5 and x[3, 1] > 0.5
    torch.testing.assert_close(x[1] + x[3], torch.zeros(3))
    torch.testing.assert_close(params[4][3], color)
    # Two halves together stay close to the opacity of one splat.
    assert 0.5 < 1 - (1 - params[3][3].sigmoid()) ** 2 < 0.65
    assert (
        opt.state[params[0]]["exp_avg"][3].abs().max()
        == 0
        < opt.state[params[0]]["exp_avg"][1].abs().min()
    )
    with pytest.raises(ValueError, match="surviving"):
        relocate_splats(params, opt, torch.tensor([1]), torch.tensor([1]))


def test_points_are_spread_before_they_repeat():
    rng = np.random.default_rng(0)
    points = np.r_[rng.normal(size=(5000, 3)) * 0.01, rng.uniform(-10, 10, (300, 3))]
    few = spread_points(points, 200)
    assert len(np.unique(few)) == 200 and (few >= 5000).mean() > 0.9
    many = spread_points(points[:40], 100)
    assert len(many) == 100 and len(np.unique(many)) == 40
