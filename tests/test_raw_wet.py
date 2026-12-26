"""CPU checks for the native optical calibration and its deployed transforms."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw import wet_lids, wet_light, wet_rest, wet_stroma
from gaussian_head_actor.raw.likeness_transport import Transport
from gaussian_head_actor.volumetric.base_rig import CORNEAL_APEX_INDEX
from gaussian_head_actor.volumetric.context import AssetContext
from gaussian_head_actor.volumetric.eyelids import Tension
from gaussian_head_actor.volumetric.loader import _attach_extensions
from gaussian_head_actor.volumetric.optics import (
    Beam,
    Incident,
    Prism,
    Sclera,
    Sky,
    angular_radiance,
    view_rays,
)


def _fixture():
    W = torch.eye(4)
    K = torch.tensor([[250.0, 0.0, 8.0], [0.0, 250.0, 8.0], [0.0, 0.0, 1.0]])
    geo = torch.tensor(
        [
            [
                0.0,
                0.0,
                100.0,
                0.0,
                0.0,
                -1.0,
                0.0,
                0.0,
                -1.0,
                8.0,
                0.0,
                0.0,
                0.0,
                8.0,
                0.0,
                1.0,
                1.0,
                1.0,
                8.0,
                0.5,
            ]
        ]
    ).repeat(2, 1)
    geo[1, 0] += 0.22
    y, x = np.mgrid[4:12, 4:12]
    xy = np.stack([x.flatten(), y.flatten()], 1)
    flux = np.exp(-((xy - 7.5) ** 2).sum(1) / 4.0)[:, None] * np.array([0.53, 0.68, 0.72])
    img = np.full((16, 16, 3), 16, np.uint8)
    img[xy[:, 1], xy[:, 0]] += (255 * flux).astype(np.uint8)
    base = W.new_full(img.shape, 16.0 / 255)
    aux = W.new_zeros((16, 16, 3))
    aux[:, :, 2] = 0.95
    glints = []
    for j in (0, 1):
        aux[:, :, j] = 0.8
        sample = xy, None, flux, np.ones(len(xy))
        glints.append(wet_light.Glint.measured(j, 0.94, sample, img, base, aux, geo, W, K))
    r = SimpleNamespace(beam=Beam(W), lr=W.new_tensor([[-1.0], [1.0]]))
    r.beam.factor = W.new_zeros(400, 400)
    return geo, view_rays(W.new_tensor(xy) + 0.5, K, W), r, glints


def test_prism_differential_preserves_live_angular_radiance():
    geo, d, r, glints = _fixture()
    prism = Prism(geo)
    p = torch.tensor(
        [[0.23, -0.17, 0.13, -0.13, 0.14, -0.08, 0.08], [-0.21, 0.05, 0.14, -0.07, 0.01, 0.15, -0.1]]
    )
    pages = torch.linspace(0.0, 1.0, 2 * 3 * 36 * 36).reshape(2, 3, 36, 36)
    expected = (
        torch.stack(
            [angular_radiance(d, torch.full((len(d),), s), prism.transform(p, geo), pages) for s in (0, 1)]
        )
        * 0.8
    )
    actual = wet_light.compose(pages, torch.stack([g.rays for g in glints]), p)
    torch.testing.assert_close(actual, expected, atol=2.0e-6, rtol=1.0e-5)
    with pytest.raises(ValueError, match="bounded"):
        wet_light.fit_light(r, glints, pages[:1] - 2.0)
    with pytest.raises(ValueError, match="Both eyes"):
        wet_light.fit_light(r, glints[:1], pages[:1])


def test_optical_fit_and_sparse_stroma_agree_with_deployed_mode():
    geo, d, r, glints = _fixture()
    seed = torch.full((1, 3, 36, 36), 0.18)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(66)
            r.sky, r.prism = wet_light.fit_light(r, glints, seed, sky_steps=3, prism_steps=3)
            sky, prism = Sky(seed), Prism(seed)
            sky.load_state_dict(r.sky.state_dict(), strict=True)
            prism.load_state_dict(r.prism.state_dict(), strict=True)
            assert sky.global_radiance.abs().max() > 0.0
            assert prism.sensor[-1].weight.abs().max() > 0.0
            r.pigment = SimpleNamespace(measured=torch.rand(4, 5))
            features = torch.rand(4, 31)
            uid = torch.arange(4, dtype=torch.int32)
            ix = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
            row = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
            alpha = torch.tensor([[0.31], [0.55], [0.65], [0.16]])
            base = torch.rand(4, 3)
            background = torch.full((2, 3), 0.07)
            frame = wet_stroma.Frame(
                uid,
                ix,
                row,
                alpha,
                features,
                base,
                torch.rand(2, 3),
                torch.tensor([2, 3]),
                torch.tensor([0.86, 0.81]),
                torch.ones(2),
                background,
                d[24:26],
                torch.arange(2),
                geo,
                torch.tensor([0.34, 0.21]),
                1.0,
            )
            model = wet_stroma.fit_stroma(r, [frame], torch.ones(2, 5), steps=2)
            assert torch.isfinite(frame.baseline).all()
            assert model.exposure.abs().max() > 0.0
            result = wet_stroma.adaptive(features, base, model.color(features, base, uid)[0])
            torch.testing.assert_close(result, model.resolve(features, base))
            # Two rays with multiple carriers each, including brightness-dependent reflection.
            rgb, _ = frame.integrate(result)
            gain = (1.046 + 0.223 * 0.34) * (
                1.0 - (0.64 + 0.29 * 0.21) * result.mean(1, keepdim=True).clamp(0.0, 1.0)
            )
            expected = alpha * (result + gain * frame.illumination[row])
            torch.testing.assert_close(rgb, background + expected.reshape(2, 2, 3).sum(1))
    finally:
        torch.set_num_threads(threads)


def test_native_transport_checks_both_mass_and_premultiplied_rgb():
    row = torch.tensor([0, 0, 1])
    ix = torch.tensor([0, 1, 1])
    alpha = torch.tensor([[0.6], [0.15], [0.9]])
    colors = torch.tensor([[0.7, 0.2, 0.4], [0.1, 0.2, 0.6]])
    expected = torch.tensor([[0.75, 0.435, 0.15, 0.33], [0.9, 0.09, 0.18, 0.54]])
    wet_stroma.verify(row, ix, alpha, colors, expected)
    with pytest.raises(ValueError, match="visibility disagree"):
        wet_stroma.verify(row, ix, alpha, colors.flip(0), expected)


def test_globe_record_uses_native_foreground_occlusion_and_discards_ambiguous_rays():
    geo, _, r, _ = _fixture()
    V = torch.zeros(max(CORNEAL_APEX_INDEX.values()) + 1, 3)
    V[:, 2] = 100.0
    V[list(CORNEAL_APEX_INDEX.values()), 2] = 90.0
    rim = torch.arange(36).view(2, 2, 9)
    V[rim[:, 0], 1] = -4.0
    V[rim[:, 1], 1] = 4.0
    rig = SimpleNamespace(V_rest=V, eye_rim_tensors=rim)
    a = SimpleNamespace(
        x=torch.tensor([[0.0, 0.0, 85.0], [0.0, 0.0, 90.0], [25.0, 0.0, 90.0]]),
        globe=torch.tensor([1, 2]),
        eye_r=torch.tensor([1]),
        r=rig,
    )
    r.incident = Incident(a)
    r.scleral = Sclera(a, prepare=True)
    r.packet = (geo, None, None)
    net = SimpleNamespace(A=a, reflection=r)
    meta = {
        "tile_size": 4,
        "isect_offsets": torch.zeros(1, 1, 1, dtype=torch.int32),
        "flatten_ids": torch.tensor([0, 1], dtype=torch.int32),
        "means2d": torch.zeros(1, 3, 2),
        "conics": torch.zeros(1, 3, 3),
        "opacities": torch.tensor([[0.25, 0.7, 0.0]]),
    }
    rgb = torch.tensor([[0.2, 0.1, 0.5], [0.6, 0.4, 0.2], [0.9, 0.9, 0.9]])
    mass = 0.75 * 0.7
    image = (0.25 * rgb[0] + mass * rgb[1]).expand(3, 4, 3)
    aux = torch.zeros(3, 4, 6)
    aux[:, :, 2] = mass
    aux[:, :, 3:] = mass * rgb[1]
    aux[0, 0, 1] = 0.04
    aux[0, 1, 2] = 0.03
    sample = {
        "xy": np.indices((3, 4))[::-1].reshape(2, -1).T.copy(),
        "eye": np.zeros(12, dtype=int),
        "region": np.full(12, 3),
        "photo": np.ones(12),
        "rgb": image.reshape(-1, 3).numpy(),
    }
    chart = torch.tensor([[0.0, 0.0, 5.0, 5.0, 10.0]]).repeat(2, 1)
    frame = wet_stroma.record(
        net,
        sample,
        (a.x, None, None, rgb),
        V,
        torch.eye(4),
        torch.eye(3),
        image,
        aux,
        meta,
        Transport(a, a.globe),
        chart,
        1.0,
    )
    assert frame.features.shape == (1, 31) and torch.isfinite(frame.features).all()
    assert frame.uid.tolist() == [0] and len(frame.alpha) == 10
    torch.testing.assert_close(frame.background, (0.25 * rgb[0]).expand(10, 3))
    torch.testing.assert_close(frame.alpha, torch.full((10, 1), mass))


def test_rest_residual_optimizes_training_cameras_only():
    W = np.tile(np.eye(4), (3, 1, 1))
    W[0, 2, 0], W[2, 2, 0] = -0.25, 0.25
    seq = SimpleNamespace(split=SimpleNamespace(neutral_train=lambda: np.array([0, 2])), scene={"W": W})
    np.testing.assert_array_equal(wet_rest.orbit_ids(seq), [0, 2])
    ids = torch.arange(3)
    base = torch.full((3, 3), 0.38)
    unit = torch.ones(3, 1)
    a = wet_rest.RestView(
        ids,
        ids,
        ids,
        unit,
        torch.tensor([1.0, 0.0, 0.0]),
        base,
        torch.full_like(base, 0.12),
        unit,
        torch.full_like(base, 0.25),
    )
    C, errors = wet_rest.fit_residual([a], 3, steps=32)
    assert errors[1] < errors[0] * 0.15
    assert C[1:].count_nonzero() == 0
    with pytest.raises(ValueError, match="visible neutral"):
        wet_rest.fit_residual([], 3)


def test_rest_gradient_includes_diffuse_reflection_coupling():
    a = wet_rest.RestView(
        torch.tensor([0, 1]),
        torch.tensor([0, 0, 1]),
        torch.tensor([0, 1, 0]),
        torch.tensor([[0.33], [0.52], [0.80]]),
        torch.tensor([1.0, -0.25, 0.12]),
        torch.tensor([[0.08, 0.15, 0.23], [0.75, 0.53, 0.50]]),
        torch.tensor([[0.02, 0.08, 0.09], [0.03, 0.07, 0.20]]),
        torch.tensor([[0.75], [0.42]]),
        torch.tensor([[0.1, 0.05, 0.09], [0.45, 0.20, 0.53], [0.08, 0.06, 0.04]]),
    )
    C = torch.full((3, 2, 3), 0.15, requires_grad=True)
    _, actual = a.evaluate(C)
    z = (C * a.basis[:, None, None]).sum(0)
    color = (a.base + 0.42 * torch.tanh(z / 0.42) * a.confidence).clamp(0.0, 2.0)
    errors = a.errors(color)
    loss = 0.047**2 * (1.0 + (errors / 0.047) ** 2).sqrt().sum()
    (expected,) = torch.autograd.grad(loss, C)
    torch.testing.assert_close(actual, expected, atol=2.0e-7, rtol=1.0e-6)


def test_measured_lid_archives_load_tension_and_respect_visibility(tmp_path):
    rest = np.zeros((2, 21, 3), "f")
    for s in (0, 1):
        rest[s, :, 0] = 60 * s - 30
        rest[s, :18, 0] += np.tile(np.linspace(-12, 12, 9), 2)
        rest[s, :9, 1] = -4.0
        rest[s, 9:18, 1] = 4.0
        rest[s, 20, 2] = 10.0
    n = 10
    V = np.repeat(rest[None], n, 0)
    V[:, :, :9, 1] += np.linspace(-1.0, 3.0, n)[:, None, None]
    V[:, :, 20, 0] += np.linspace(-4.0, 6.0, n)[:, None]
    W = np.tile(np.eye(4), (n, 1, 1))
    W[:, 2, 3] = 600
    counts = np.full((n, 2), 245)
    counts[-1, 0] = 0
    e = np.zeros((n, 383), "f")
    e[-1] = 100
    codes, expr = wet_lids.distribution(V, e, np.zeros((n, 2)), counts)
    assert codes.shape == (9, 58) and not expr.any()
    d = wet_lids.coverage(V, rest)
    p = wet_lids.novelty(V, rest, W, counts)
    assert p["pose"].shape == (4, 9, 57)
    x = torch.from_numpy(np.repeat(rest[:, :18], 24, 1).reshape(-1, 3))
    a = SimpleNamespace(x=x, part=torch.zeros(len(x), dtype=torch.long))
    lid = SimpleNamespace(
        vertices=torch.arange(42).reshape(2, 21), idx=torch.arange(len(x)), rest=torch.from_numpy(rest)
    )
    net = SimpleNamespace(A=a, lid_field=lid)
    ids = wet_lids.support(net)
    data = {"ids": ids.numpy(), "V": V[:-1], "material": np.zeros((9, len(ids), 16), "f")}
    paths = [tmp_path / f"{k}.npz" for k in ("sheets", "novelty", "contact", "domain", "pitch")]
    hashes = {}
    for path, values in zip(
        paths, [{**data, "codes": codes, "rest": x[ids].numpy()}, p, data, d, data], strict=True
    ):
        hashes[path.stem] = wet_lids.archive(path, **values)
        assert len(hashes[path.stem]) == 64
    tension = Tension(net, *paths)
    assert tension.outer.shape == (9, 2, 192, 3)
    score, _ = tension.assess(torch.from_numpy(V[-1]))
    assert torch.max(score) < 0.02
    a.ctx = AssetContext(
        calibration={
            f"ocular_{k}": path
            for k, path in zip(("sheets", "novelty", "contact", "domain", "pitch"), paths, strict=True)
        }
    )
    a.o = torch.ones(len(x))
    a.c = torch.full_like(x, 0.25)
    net.fmt = {}
    span = {
        "wet/central-sheets.npz": hashes["sheets"],
        "wet/blink-contact.npz": hashes["contact"],
        "wet/coverage-domain.npz": hashes["domain"],
        "steer/novelty.npz": hashes["novelty"],
    }
    _attach_extensions(
        net,
        {
            "tension": {"span": span, "pitch": hashes["pitch"]},
            "strand": True,
            "lash_guard": True,
            "pin": True,
            "lamina": "lift",
        },
        {},
    )
    assert torch.equal(net.planes.outer, tension.outer)
    assert net.lamina.mode == "lift" and len(net.strands.ids) == len(net.lash_guard.ids)
