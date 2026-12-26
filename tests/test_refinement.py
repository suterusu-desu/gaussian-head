"""CPU checks of the optional refinement losses, on synthetic images and surfels."""

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw import field, field_cloud, field_train
from gaussian_head_actor.raw.field_train import view_loss
from gaussian_head_actor.volumetric.train import freespace
from gaussian_head_actor.volumetric.train.backing import local_plate, soft_matte
from gaussian_head_actor.volumetric.train.losses import (
    FeatureLoss,
    Refinement,
    ViewGate,
    hold_views,
    matte_loss,
    over_backdrop,
    random_backdrop,
)
from gaussian_head_actor.volumetric.train.normal_axis import (
    axis_loss,
    camera_visibility,
    neighbor_graph,
    principal_axis,
)

DARK = torch.tensor([0.15, 0.16, 0.18])
PALE = torch.tensor([0.80, 0.80, 0.80])


def _wisp(size=48):
    """A soft-edged disk of hair color, with its exact coverage."""
    v, u = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    r = ((u - size / 2) ** 2 + (v - size / 2) ** 2).float().sqrt()
    coverage = ((16.0 - r) / 8.0).clamp(0.0, 1.0)[..., None]
    color = torch.tensor([0.45, 0.30, 0.22]).expand(size, size, 3)
    return color * coverage, coverage


def test_matte_from_two_backdrops_predicts_any_third():
    ink, coverage = _wisp()
    dark, pale = ink + (1 - coverage) * DARK, ink + (1 - coverage) * PALE
    found, trust, _ = soft_matte(dark, pale, PALE, DARK)
    torch.testing.assert_close(found, coverage, atol=1e-5, rtol=0)
    assert trust.min() > 0.999
    red = torch.tensor([0.9, 0.1, 0.2])
    torch.testing.assert_close(
        over_backdrop(dark, found, DARK, red),
        ink + (1 - coverage) * red,
        atol=1e-5,
        rtol=0,
    )
    # A pixel that changed for another reason than the backdrop is not trusted.
    pale[24, 24] = torch.tensor([0.1, 0.9, 0.1])
    assert soft_matte(dark, pale, PALE, DARK)[1][24, 24] < 0.05


def test_shaded_backdrop_is_not_mistaken_for_thin_hair():
    v, u = torch.meshgrid(
        torch.linspace(-1, 1, 480), torch.linspace(-1, 1, 480), indexing="ij"
    )
    radius = (u.square() + v.square()).sqrt()
    cover = ((0.6 - radius) / 0.1).clamp(0, 1)[..., None]
    studio = PALE * (1 - 0.25 * torch.exp(-(radius / 0.8).square()))[..., None]
    ink = torch.tensor([0.1, 0.05, 0.04])
    dark, pale = cover * ink + (1 - cover) * DARK, cover * ink + (1 - cover) * studio
    flat = soft_matte(dark, pale, PALE, DARK)[0]
    found = soft_matte(dark, pale, local_plate(dark, pale, PALE, DARK), DARK)[0]
    empty = cover == 0
    assert flat[empty].max() > 0.08
    assert found[empty].abs().max() < 1e-5
    assert (found - cover).abs().max() < 0.07


def test_random_backdrop_exposes_a_dark_halo_that_one_backdrop_hides():
    ink, coverage = _wisp()
    target = ink + (1 - coverage) * DARK
    halo = (coverage + 0.4 * (coverage < 0.01)).requires_grad_()
    # The halo has the color of the backdrop, so the picture over it is exact.
    out = {
        "rgb": ink + (halo - coverage) * DARK + (1 - halo) * DARK,
        "alpha": halo[..., 0],
    }
    assert view_loss(out, target, None, DARK) < 1e-4
    torch.manual_seed(0)
    matte = (coverage, torch.ones_like(coverage))
    loss = view_loss(out, target, None, DARK, matte, Refinement(backdrop=1.0))
    assert loss > 0.05
    loss.backward()
    assert (halo.grad[coverage < 0.01] > 0).all()
    exact = {"rgb": target, "alpha": coverage[..., 0]}
    assert (
        view_loss(exact, target, None, DARK, matte, Refinement(backdrop=1.0))
        < 0.01 * loss
    )
    assert matte_loss(coverage, coverage, torch.ones_like(coverage)) == 0


def test_random_backdrops_average_to_the_known_one():
    torch.manual_seed(2)
    trust = torch.tensor([[[1.0], [0.5], [0.0]]])
    drawn = torch.stack([random_backdrop(DARK, trust) for _ in range(4000)])
    assert (drawn.mean(0) - DARK).abs().max() < 0.02
    assert (drawn.std(0).mean(-1)[0, :2] > 0.13).all()
    assert (drawn[:, 0, 2] == DARK).all()


def test_view_gate_keeps_harmonics_only_where_gradients_agree():
    torch.manual_seed(1)
    n, glossy = 200, torch.arange(200) < 30
    H = torch.zeros(n, 15, 3, requires_grad=True)
    pull = torch.randn(n, 15, 3) * glossy[:, None, None]
    gate = ViewGate(H, 0.15)
    for _ in range(60):
        H.grad = pull + 1.5 * torch.randn(n, 15, 3)
        gate.observe(H)
        assert H.grad is None
    with torch.no_grad():
        H += 0.1
    chosen = gate.close(H)
    assert torch.equal(chosen, glossy)
    optimizer = torch.optim.Adam([H], lr=0.01)
    H.grad = torch.randn(n, 15, 3)
    hold_views(H, chosen)
    optimizer.step()
    assert (H[~chosen] == 0).all() and (H[chosen] != 0.1).all()


def test_view_gate_leaves_ineligible_splats_alone():
    H = torch.full((10, 15, 3), 0.2)
    gate = ViewGate(H, 0.5)
    gate.pull[:] = torch.arange(10.0)[:, None, None]
    chosen = gate.close(H, torch.arange(10) >= 4)
    assert chosen.tolist() == [True] * 4 + [False] * 3 + [True] * 3
    assert (H[:4] == 0.2).all() and (H[4:7] == 0).all()


def test_feature_loss_with_small_frozen_layers():
    torch.manual_seed(2)
    layers = torch.nn.Sequential(
        torch.nn.Conv2d(3, 8, 3),
        torch.nn.ReLU(),
        torch.nn.Conv2d(8, 8, 3),
        torch.nn.ReLU(),
    )
    loss = FeatureLoss(layers, taps=(1, 3))
    image = torch.rand(24, 24, 3)
    assert loss(image, image) == 0
    pred = (image + 0.1 * torch.rand(24, 24, 3)).requires_grad_()
    value = loss(pred, image)
    value.backward()
    assert value > 0 and pred.grad.abs().sum() > 0
    assert all(p.grad is None and not p.requires_grad for p in loss.parameters())
    with torch.no_grad():
        assert loss(pred - 0.02 * pred.grad / pred.grad.norm(), image) < value


def test_feature_loss_is_skipped_without_weights(monkeypatch, capsys):
    models = pytest.importorskip("torchvision.models")

    def offline(**_):
        raise OSError("no connection")

    monkeypatch.setattr(models, "vgg19", offline)
    assert FeatureLoss.load("cpu") is None
    assert "skipped" in capsys.readouterr().out


def test_refinement_rejects_bad_settings():
    for bad in ({"view_ratio": 0.0}, {"view_ratio": 1.2}, {"perceptual": -1.0}):
        with pytest.raises(ValueError):
            Refinement(**bad)


def test_commands_enable_only_the_perceptual_loss(monkeypatch):
    seen = {}
    monkeypatch.setattr(field.AssetContext, "from_json", lambda path: None)
    monkeypatch.setattr(
        field_cloud, "run_cloud", lambda *a, **k: seen.update(cloud=k["refinement"])
    )
    monkeypatch.setattr(
        field_train, "run_parent", lambda *a, **k: seen.update(parent=k["refinement"])
    )
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    cloud, parent = ["scene", "neutral"], ["captures"]
    for mode, rest in (("cloud", cloud), ("parent", parent)):
        field.main([mode, "actor.json", "--out", "out", *rest])
        assert seen[mode] == Refinement(perceptual=0.05)
    field.main(
        [
            "parent",
            "actor.json",
            "--out",
            "out",
            "captures",
            "--perceptual",
            "0",
            "--normal-axis",
            "0.05",
        ]
    )
    assert seen["parent"] == Refinement(normal_axis=0.05)


def test_principal_axis_matches_an_eigensolver():
    torch.manual_seed(3)
    v = torch.randn(50, 5, 3, dtype=torch.float64)
    p = torch.einsum("nki,nkj->nij", v, v)
    values, vectors = torch.linalg.eigh(p)
    clear = values[:, 1] < 0.8 * values[:, 2]
    cosine = (principal_axis(p) * vectors[..., -1]).sum(1).abs()
    torch.testing.assert_close(cosine[clear], torch.ones_like(cosine[clear]))


def _fold(seed=4):
    """Two parallel sheets 0.4 mm apart, like the rim of an ear, each seen from its own side."""
    rng = np.random.default_rng(seed)
    xy = torch.as_tensor(rng.uniform(-5, 5, (600, 2)))
    front = torch.arange(600) < 300
    x = torch.cat((xy, torch.where(front, 0.2, -0.2)[:, None].double()), 1)
    n = torch.zeros(600, 3, dtype=torch.float64)
    n[:, 2] = torch.where(front, 1.0, -1.0)
    return x, n, front, torch.stack((front, ~front), 1)


def test_neighbors_never_cross_a_fold():
    x, n, front, seen = _fold()
    i, j, weight = neighbor_graph(x, n, torch.ones(600), seen)
    assert len(i) and (front[i] == front[j]).all() and (weight > 0).all()
    crossing = neighbor_graph(x, n, torch.ones(600), torch.ones_like(seen))
    assert (front[crossing[0]] != front[crossing[1]]).any()


def test_axis_loss_ignores_signs_and_flattens_a_noisy_sheet():
    x, n, _, seen = _fold()
    torch.manual_seed(5)
    noisy = torch.nn.functional.normalize(n + 0.25 * torch.randn_like(n), dim=1)
    graph = neighbor_graph(x, noisy, torch.ones(600), seen)
    loss = axis_loss(x, noisy, graph)
    flips = torch.where(torch.rand(600) < 0.5, -1.0, 1.0)[:, None]
    torch.testing.assert_close(axis_loss(x, noisy * flips, graph), loss)
    assert axis_loss(x, n, graph) < 1e-12 < loss
    v = noisy.clone().requires_grad_()
    for _ in range(40):
        axis_loss(x, torch.nn.functional.normalize(v, dim=1), graph).backward()
        with torch.no_grad():
            v -= 60.0 * v.grad
            v.grad = None
    settled = torch.nn.functional.normalize(v.detach(), dim=1)
    before, after = ((1 - (t * n).sum(1).square()).mean() for t in (noisy, settled))
    assert after < 0.25 * before


def test_visibility_reads_blending_weights():
    def rasterize(x, q, s, o, color, W, K, width, height, **_):
        # Three splats on one ray per camera. The first covers the second, the third is off screen.
        weight = torch.tensor([0.9, 0.01, 0.0])
        return (
            (weight[:, None] * color).sum(0).expand(1, height, width, 1)
            / (width * height),
            None,
            None,
        )

    geometry = [torch.zeros(3, k) for k in (3, 4, 3)] + [torch.ones(3)]
    seen = camera_visibility(
        geometry,
        torch.eye(4).expand(2, 4, 4),
        torch.eye(3).expand(2, 3, 3),
        8,
        rasterize,
    )
    assert seen.tolist() == [[True, True], [False, False], [False, False]]


def test_cloud_refinement_uses_every_term(monkeypatch):
    """Three flat splats against photographs over two backdrops, through the real training loop."""
    size, n = 32, 3
    v, u = torch.meshgrid(
        torch.arange(size) + 0.5, torch.arange(size) + 0.5, indexing="ij"
    )
    centers = torch.tensor([[10.0, 10.0], [20.0, 14.0], [14.0, 22.0]])
    footprint = torch.exp(
        -((u[..., None] - centers[:, 0]) ** 2 + (v[..., None] - centers[:, 1]) ** 2)
        / 18.0
    )

    def draw(data, W, K, bg, res=720, eps=0.15, *, with_alpha=False, absgrad=False):
        weight = footprint * data[3]
        side = W[0, 3]  # the camera coordinate that drives the first harmonic
        color = data[4] + (data[5][:, 0] * side if len(data) > 5 else 0.0)
        alpha = weight.sum(-1, keepdim=True).clamp(0.0, 1.0)
        image = weight @ color + (1 - alpha) * bg
        return (image, alpha) if with_alpha else image

    monkeypatch.setattr(freespace, "_draw_freespace", draw)
    calls = []

    class Features(torch.nn.Module):
        def forward(self, pred, target):
            calls.append(1)
            return (pred - target).square().mean()

    monkeypatch.setattr(
        freespace.FeatureLoss, "load", classmethod(lambda cls, device: Features())
    )
    monkeypatch.setattr(
        freespace,
        "make_optimizer",
        lambda seq: torch.optim.Adam(
            [{"params": [p.requires_grad_()], "lr": r, "start": r} for p, r in seq]
        ),
    )
    views = 12
    W = np.tile(np.eye(4, dtype=np.float32), (views, 1, 1))
    W[:, 0, 3] = np.linspace(-1, 1, views)
    cloud = {
        "x": np.zeros((n, 3), "f"),
        "q": np.tile([1.0, 0, 0, 0], (n, 1)).astype("f"),
        "s": np.ones((n, 3), "f"),
        "o": np.full(n, 0.7, "f"),
        "c": np.full((n, 3), 0.4, "f"),
    }
    truth = [torch.as_tensor(cloud[k]) for k in "xqsoc"] + [torch.zeros(n, 15, 3)]
    truth[5][1, 0] = 0.25  # only the second splat is glossy
    dark, pale = (
        np.stack(
            [
                (
                    draw(truth, torch.as_tensor(w), None, b).clamp(0, 1).numpy() * 255
                ).round()
                for w in W
            ]
        ).astype(np.uint8)
        for b in (DARK, PALE)
    )
    result = freespace.upgrade_freespace_sh3(
        cloud,
        W,
        np.tile(np.eye(3, dtype="f"), (views, 1, 1)),
        dark,
        bg_rgb=tuple(DARK.tolist()),
        holdout=(3,),
        epochs=4,
        original_u8=pale,
        device="cpu",
        refinement=Refinement(0.34, 0.1, 0.5),
    )
    assert len(calls) == 11  # the last of four epochs
    assert np.abs(result["H"][[0, 2]]).max() == 0 and result["H"][1, 0].mean() > 0
    with pytest.raises(ValueError):
        freespace.upgrade_freespace_sh3(
            cloud,
            W,
            W[:, :3, :3],
            dark,
            holdout=(3,),
            epochs=1,
            device="cpu",
            refinement=Refinement(backdrop=1.0),
        )
