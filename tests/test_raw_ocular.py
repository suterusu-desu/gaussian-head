"""Synthetic CPU tests for measured ocular optics and train/test separation."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.ocular_material import estimate, fit_irradiance, reliability
from gaussian_head_actor.volumetric.optics import ScleraNetwork


def test_measured_pigment_never_borrows_across_eyes():
    side = np.repeat([0, 1], 40)
    iris = np.tile(np.repeat([True, False], 20), 2)
    xyz = np.zeros((80, 3))
    xyz[:, 0] = np.where(iris, 3.0, 7.0)
    xyz[:, 1] = np.linspace(-1.0, 1.0, 80)
    xyz[:, 2] = 10.0
    xy = xyz[:, :2] / 5.65
    # Distinct tones per eye, each with 6 repeat observations across three takes.
    rgb = np.where(iris[:, None], [0.12, 0.08, 0.06], [0.65, 0.64, 0.62]) + 0.05 * side[:, None]
    sig = np.c_[iris, ~iris, np.zeros(80), np.ones(80), rgb, rgb**2]
    moments = np.tile(sig, (3, 1, 1)) * 6
    stats = estimate(
        {"side": side, "xy": xy, "local": xyz, "stats": moments, "squares": np.tile(sig**2, (3, 1, 1)) * 6}
    )
    assert stats.shape == (80, 5)
    np.testing.assert_allclose(stats[:, :3], rgb, atol=1e-5)
    np.testing.assert_array_equal(stats[:, 4], iris)
    assert np.all((stats[:, 3] > 0) & (stats[:, 3] < 1))
    trust = reliability(np.c_[np.ones(80) * 8, rgb * 8])
    assert np.min(trust[~iris]) > np.max(trust[iris])


def test_diffuse_fit_export_and_rng():
    rows = torch.ones((32, 28))
    rows[:, 0] = torch.arange(32) % 2
    rows[:, 2:5] = 0.6
    rng = torch.random.get_rng_state()
    params = fit_irradiance([rows], steps=3, batch_size=8)
    assert torch.equal(rng, torch.random.get_rng_state())
    net = ScleraNetwork()
    net.load_state_dict({k: torch.as_tensor(v) for k, v in params.items()})
    assert torch.isfinite(net(rows[:, 6:])).all()
    with pytest.raises(ValueError, match="scleral"):
        fit_irradiance([])


def test_beam_precision_corresponds_to_regression():
    pytest.importorskip("cv2")
    from gaussian_head_actor.raw.ocular_beam import regress

    X = np.random.default_rng(8).normal(size=(55, 12))
    coeff, factor = regress(X, np.zeros((55, 2)), np.ones(55), 3.75)
    np.testing.assert_allclose(coeff, 0)
    np.testing.assert_allclose(factor @ factor.T, np.linalg.inv(X.T @ X + 0.025 * np.eye(12)), atol=2.0e-7)


def test_limbus_prior_excludes_regression_and_closed_frames():
    pytest.importorskip("cv2")
    from gaussian_head_actor.raw.ocular_samples import initial_ellipse

    n = 18
    checked = np.arange(n) >= 9
    closed = np.zeros((n, 2), bool)
    closed[:3] = True
    xy = np.tile([[-2.2, 0.3], [1.2, 0.55]], (n, 1, 1))
    xy[checked] = 99
    xy[closed] = -25
    obs = {"eye_closed": closed, "iris_conf": np.ones((n, 2)), "eye_conf": np.ones((n, 2)), "iris_xy": xy}
    seq = SimpleNamespace(check=checked, observed=obs)
    origin = np.zeros((n, 2, 3))
    origin[:, :, 2] = 10
    frames = np.tile(np.eye(3), (n, 2, 1, 1))
    prior = initial_ellipse(seq, (None, origin, frames))
    np.testing.assert_allclose(prior[:, :2], [[-2.2, 0.3], [1.2, 0.55]])
    seq.check[:] = True
    with pytest.raises(ValueError, match="iris"):
        initial_ellipse(seq, (None, origin, frames))


def test_shared_sampling_depth_from_parallax_with_eccentric_and_occluded_eyes():
    pytest.importorskip("cv2")
    from gaussian_head_actor.raw.ocular_samples import apparent_depth

    rng = np.random.default_rng(108)
    lines = []
    for center in ((-0.64, 0.06), (0.19, -0.65)):
        d = rng.uniform(-0.65, 0.65, (160, 2))
        u = center - d * (13.9 - 11.0)
        u[:7] += rng.uniform(-5, 5, (7, 2))
        lines.append((u, d))
    assert abs(apparent_depth(lines, 14.5) - 13.9) < 0.06
    assert apparent_depth(lines, 13.0) == 13.0
    static = [(u, np.broadcast_to(d[0], d.shape)) for u, d in lines]
    assert apparent_depth(static, 14.5) == 11.0
    with pytest.raises(ValueError, match="extent"):
        apparent_depth(lines, float("nan"))


def test_convergence_requires_both_sides_and_stays_inside_a_take():
    pytest.importorskip("cv2")
    from gaussian_head_actor.raw.ocular_samples import convergence

    seq = SimpleNamespace(check=np.zeros(24, bool), ranges=[(0, 8), (8, 16), (16, 24)])
    chart = np.tile([0.0, 0.0, 5.0, 5.0, 1.0], (2, 1))
    poses = (None, np.zeros((24, 2, 3)), np.tile(np.eye(3), (24, 2, 1, 1)))
    i, s, j = [x.ravel() for x in np.indices((24, 2, 20))]
    t = j * np.pi / 10.0
    # Opposite shifts, a common shift, then a blink hiding the second iris.
    d = np.where(i < 8, 0.48 * (1.0 - 2 * s), 0.35)
    keep = (i < 16) | (s == 0)
    obs = dict(i=i[keep], s=s[keep], uv=np.c_[5 * np.cos(t) + d, 5 * np.sin(t)][keep], w=np.ones(keep.sum()))
    offset = convergence(seq, poses, chart, obs)
    np.testing.assert_allclose(offset[:8], np.tile([0.48, -0.48], (8, 1)), atol=0.025)
    assert not offset[8:].any()
    seq.check[0] = True
    with pytest.raises(ValueError, match="Excluded"):
        convergence(seq, poses, chart, obs)


def test_native_moments_compositing_adjoint(monkeypatch):
    pytest.importorskip("cv2")
    from gaussian_head_actor.raw import ocular

    # One eye sample contributes through a partially opaque occluder.
    x = torch.zeros((2, 3))
    A = SimpleNamespace(globe=torch.tensor([1]), x=x, bg=torch.zeros(3), eps=0.09)
    r = SimpleNamespace(diagnostic=(None, torch.zeros((1, 3))))

    def field(e, g, W):
        return (x, None, None, x), None, None, x, None

    net = SimpleNamespace(A=A, field=field, reflection=r)
    cap = SimpleNamespace(e=np.zeros((1, 383)), g=np.zeros((1, 2)), W=np.eye(4)[None], K=np.eye(3)[None])
    sclera = SimpleNamespace(membership=torch.ones((1, 1)), features=lambda X, V, W: torch.ones((1, 22)))

    def stand_in(x, q, s, o, rgb, W, K, bg, size, eps, extra, cov):
        assert size == 720
        layers = (0.4 * extra[0] + 0.6 * extra[1])[None, None]
        return None, None, layers, None

    monkeypatch.setattr(ocular, "project", stand_in)
    sample = {
        "region": np.array([3]),
        "weight": np.ones(1),
        "photo": np.ones(1),
        "eye": np.zeros(1),
        "rgb": np.array([[0.6, 0.6, 0.6]]),
        "rho": np.array([1.5]),
        "clearance": np.ones((1, 2)),
        "xy": np.array([[0, 0]]),
    }
    broad = np.array([[0, 0]]), np.array([[1.0, 0.6, 0.6, 0.6]])
    with torch.no_grad():
        adj, rays = ocular.native_moments(net, cap, sclera, 0, sample, broad)
    np.testing.assert_allclose(adj.numpy(), 0.6 * np.c_[ocular.pigment_channels(sample), broad[1]], atol=1e-6)
    assert rays.shape == (1, 28)
    np.testing.assert_allclose(rays[:, 5:], 0.6)
