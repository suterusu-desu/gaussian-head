"""Synthetic optical weights, material fitting, and strict live actor replay."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw import likeness, likeness_cast, likeness_fit, likeness_hair
from gaussian_head_actor.raw.likeness_transport import Transport
from gaussian_head_actor.volumetric.context import file_sha256
from gaussian_head_actor.volumetric.material import install_hair_sh
from gaussian_head_actor.volumetric.skin_neck import Cast, Recovery, install_auricle
from gaussian_head_actor.volumetric.train.data import SplitSpec


def test_optical_weight_includes_nonselected_occluders_and_duplicate_rays():
    a = SimpleNamespace(x=torch.zeros(5, 3))
    meta = {
        "isect_offsets": torch.tensor([[[0, 5]]]),
        "tile_size": 8,
        "flatten_ids": torch.arange(5),
        "means2d": torch.full((1, 5, 2), 0.5),
        "conics": torch.ones(1, 5, 3),
        "opacities": torch.tensor([[0.5, 0.5, 0.001, 0.999, 0.99]]),
    }
    record = Transport(a, torch.tensor([3, 1, 2, 4]))
    row, idx, weight, n = record(meta, torch.tensor([[0, 0], [9, 1], [0, 0]]))
    assert n.tolist() == [2, 0, 2]
    assert row.tolist() == [0, 0, 2, 2]
    assert idx.tolist() == [1, 0, 1, 0]
    torch.testing.assert_close(weight, torch.tensor([0.25, 0.24975] * 2))
    with pytest.raises(ValueError, match="distinct"):
        Transport(a, torch.tensor([3, 3]))
    with pytest.raises(ValueError, match="ray"):
        record(meta, torch.tensor([[-1, 0]]))


def test_packed_rays_retain_weak_cast_contributions_and_pair_order(tmp_path):
    region = np.array([0, 1], dtype="u1")
    alpha = np.array([0.1, 0.001, 0.0035, 0.0039, 0.004, 0.003, 0.002, 0.8], "f")
    count = np.array([2, 1, 2, 3])
    ids = np.arange(len(alpha))
    rgb = np.arange(12, dtype="f").reshape(4, 3)
    for neutral in (False, True):
        p = tmp_path / "ray.npz"
        packed = likeness_fit.pack(ids, alpha, None if neutral else alpha, count, region)
        np.savez(p, **packed, truth=rgb / 255, signal=np.zeros_like(rgb))
        idx, a, n, b, d = likeness_fit.operator(p, 0, 0.0035 if neutral else 0.0)
        assert idx.tolist() == ([0, 2] if neutral else [0, 1, 2])
        assert n.tolist() == ([1, 1] if neutral else [2, 1])
        assert neutral == (d is None)
        np.testing.assert_array_equal(a, alpha[idx])
        np.testing.assert_allclose(b, rgb[:2])
        idx, a, n, b, d = likeness_fit.operator(p, 1, 0.0035 if neutral else 0.004)
        assert idx.tolist() == ([3, 4, 7] if neutral else [4, 7])
        np.testing.assert_allclose(b, rgb[2:])


def test_chroma_taper_and_luminance():
    x = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [13.0, 0.0, 0.0], [18.0, 0.0, 0.0]])
    w = likeness_hair._seam(x, torch.tensor([1, 2, 3]), torch.tensor([0]))
    torch.testing.assert_close(w, torch.tensor([1.0, 0.5, 0.0]))
    coeff = torch.zeros(2, 16, 3)
    coeff[0, 2, 1] = 0.85
    coeff[1, 6, 1] = 0.05
    d = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]]).repeat(2, 1, 1)
    observed = torch.tensor([[130.0, 1.0, 3.0], [142.0, 8.0, 2.0]])
    pred = likeness_hair._project_chroma(coeff, d, torch.ones(2, 2), observed)
    assert pred[0, 2, 1] < coeff[0, 2, 1] and torch.equal(pred[1], coeff[1])
    torch.testing.assert_close(
        (coeff - pred) @ torch.from_numpy(likeness_fit.Y), torch.zeros(2, 16), atol=1e-6, rtol=0.0
    )


class _Actor(torch.nn.Module):
    def __init__(self, rest):
        super().__init__()
        vertices = torch.tensor([[float(i - 24), 72.0, -60.0] for i in range(56)])
        rig = SimpleNamespace(V_rest=vertices, G={"skin_exterior": np.ones(56, bool)})
        neck = [[float(5 * j - 12), 105.0 + 5 * i, -10.0] for i in range(4) for j in range(8)]
        cheek = [[31.0 + 2 * j, 30.0 + i, -62.0] for i in range(4) for j in range(8)]
        x = torch.tensor(neck + cheek)
        ids = torch.arange(len(x))
        part = torch.zeros(len(x), dtype=torch.long)
        part[-1] = 1
        H = torch.zeros(len(x), 15, 3)
        H[-1, 0, 1] = 0.7
        self.finish = SimpleNamespace(sel=ids[:-1], g=torch.ones(63, 1))
        self.A = SimpleNamespace(
            x=x,
            part=part,
            r=rig,
            finish=self.finish,
            face=ids[:-1],
            hair=ids[-1:],
            c=torch.tensor([[0.55, 0.36, 0.28]]).repeat(64, 1),
            H=H,
            low_order_H=H.clone(),
            o=torch.full((64,), 0.999),
            e0=torch.zeros(383),
            eye0=torch.zeros(2),
            bg=torch.zeros(3),
            eps=0.09,
            rest_path=rest,
            ctx=SimpleNamespace(verify_data_hashes=True, gsplat_cuda_dir=None),
        )
        self.arch = torch.arange(9)
        self.tissue = SimpleNamespace()
        self.torso = torch.ones(6)
        self.fmt = {}

    def field(self, e, g, w, fade, final_skin):
        assert not fade and not final_skin
        a = self.A
        x = a.x + e[0]
        return (x, None, a.o, a.c), None, None, a.r.V_rest + e[0], None


def _project(x, q, s, o, rgb, w, k, bg, size, eps, extra=None, cov=None):
    # One tightly supported Gaussian per pixel. A second contribution is
    # smaller than 1/255 even for immediate neighbours.
    y, u = torch.meshgrid(torch.arange(8), torch.arange(8), indexing="ij")
    xy = torch.stack((u, y), -1).reshape(1, -1, 2) + 0.5
    meta = {
        "means2d": xy,
        "conics": torch.tensor([[[24.0, 0.0, 24.0]]]).repeat(1, 64, 1),
        "flatten_ids": torch.arange(64),
        "isect_offsets": torch.zeros(1, 1, 1, dtype=torch.int32),
        "tile_size": 8,
        "opacities": o[None],
    }
    alpha = o.reshape(8, 8, 1)
    aux = None if extra is None else extra.reshape(8, 8, -1) * alpha
    return rgb.reshape(8, 8, 3) * alpha, alpha, aux, meta


def test_fresh_material_and_cast_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(likeness, "bind_body", lambda a, k: object())
    monkeypatch.setattr(likeness, "Footprint", lambda a, leverage: object())
    monkeypatch.setattr(likeness, "ensure_gsplat", lambda path: None)
    monkeypatch.setattr(likeness, "project", _project)
    monkeypatch.setattr(likeness_hair, "project", _project)
    rest = tmp_path / "base"
    rest.write_bytes(b"synthetic")
    net = _Actor(rest)
    split = SplitSpec(neutral_count=3, neutral_check=(1,), segments=((0, 14),), blocks=(((1, 2),),))
    w = np.tile(np.eye(4, dtype="f"), (14, 1, 1))
    k = np.tile(np.eye(3, dtype="f"), (14, 1, 1))
    used = []

    def source(i):
        used.append(i)
        return np.tile(np.array([147, 98, 77], dtype="u1"), (8, 8, 1))

    seq = SimpleNamespace(
        size=14,
        scene={"W": w[:3], "K": k[0]},
        image=source,
        split=split,
        check=split.dyn_check(),
        training=lambda j: np.flatnonzero(~split.dyn_check()),
        ranges=split.segments,
    )
    cap = SimpleNamespace(
        sequence=seq,
        W=w,
        K=k,
        g=np.zeros((14, 2), "f"),
        e=np.zeros((14, 583), "f"),
        torso=np.zeros((14, 6), "f"),
    )
    cap.e[:, 0] = np.linspace(0.7, 2.0, 14)
    cap.torso[:, 0] = np.linspace(1.0, 6.0, 14)
    with torch.inference_mode():
        spec, files, flags = likeness.calibrate(net, cap, tmp_path / "result")
    assert set(used) == {0, 5, 9, 13, 14, 16}
    assert not hasattr(net, "collar") and not hasattr(net.tissue, "effort")
    assert torch.equal(net.torso, torch.ones(6))
    assert set(files.values()) == set((tmp_path / "result").iterdir())
    assert spec["recovery"] == file_sha256(files["skin_recovery"])
    assert spec["cast"]["cast.npz"] == file_sha256(files["neck_cast"])
    assert spec["auricle"] and flags["hair_sh"]["count"] == 1
    restored = _Actor(rest)
    install_hair_sh(restored, flags["hair_sh"], net.state_dict())
    restored.recovery = Recovery(restored.A, files["skin_recovery"])
    restored.cast = Cast(restored.A, files["neck_cast"])
    restored.load_state_dict(net.state_dict(), strict=True)
    install_auricle(restored)
    with pytest.raises(ValueError, match="once"):
        install_auricle(restored)
    a = net.A
    base = a.c
    current = net.recovery.apply(a.x, base)
    target = torch.from_numpy(source(14).reshape(-1, 3)).float() / 255.0
    assert (current - target).abs().mean() < (base - target).abs().mean()
    torch.testing.assert_close(current, restored.recovery.apply(a.x, base))
    cast = restored.cast
    assert not cast.delta(a.r.V_rest, torch.zeros(6)).any()
    ids = np.array([0, 5, 9, 13])
    jaw = (cast.rest.numpy()[None] + cap.e[ids, 0, None, None]) - cast.rest.numpy()[None]
    H, _ = likeness_cast.pose(cast.jawkey.numpy(), cast.rest.numpy(), jaw, cap.torso[ids])
    for i, expected in zip(ids, H, strict=True):
        pose = torch.from_numpy(cap.torso[i])
        V = a.r.V_rest + cap.e[i, 0]
        torch.testing.assert_close(cast.latent(V, pose), torch.from_numpy(expected), atol=2.0e-5, rtol=2.0e-5)
        out = cast.delta(V, pose)
        assert out.abs().max() > 0
        torch.testing.assert_close(out, net.cast.delta(V, pose))
