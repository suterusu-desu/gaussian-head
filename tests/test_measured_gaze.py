# SPDX-License-Identifier: MIT
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.volumetric.context import AssetContext
from gaussian_head_actor.volumetric.ocular.gaze import archive, coverage, fit, recording
from gaussian_head_actor.volumetric.ocular.gaze.__main__ import write_actor
from gaussian_head_actor.volumetric.ocular.gaze.anatomy import fit_profiles
from gaussian_head_actor.volumetric.ocular.gaze.chief import ChiefRay
from gaussian_head_actor.volumetric.ocular.gaze.emitter import Coverage, SourceAngle
from gaussian_head_actor.volumetric.ocular.gaze.geometry import curve_offsets, opened, spatial
from gaussian_head_actor.volumetric.ocular.gaze.material import condition
from gaussian_head_actor.volumetric.ocular.gaze.runtime import (
    joint_confidence,
    require_integrated,
)
from gaussian_head_actor.volumetric.ocular.gaze.support import truncated
from gaussian_head_actor.volumetric.optics import chamber_basis, chamber_chart


def payload():
    return {
        "source": np.zeros((2, 4)),
        "support": np.zeros((3, 4)),
        "directions": [[0.0, 0.0, -1.0]],
        "spread": np.full(4, 0.2),
        "source_width": 0.5,
        "source_ratio": 1.12,
        "support_radius": 0.95,
        "angular_radius": 0.10,
        "angular_width": 0.04,
        "response": np.zeros((2, 12)),
        "anchor": np.zeros((2, 12)),
        "scale": [0.4, -0.2],
        "chart": np.tile([0.0, 0.0, 5.0, 5.0, 12.0], (2, 1)),
        "pupil": [3.0, 3.0],
        "pigment": [0.2, 0.1, 0.1],
        "bound": 0.25,
        "deviation": 0.05,
        "midpoint": 1.0,
        "softness": 0.06,
        "light": np.zeros((57, 3)),
        "wet": np.zeros((36, 3)),
    }


def test_archive_is_bound_to_actor_and_rejects_frame_keys(tmp_path):
    ctx = SimpleNamespace(rest_mesh=tmp_path / "rig", checkpoint=tmp_path / "model")
    ctx.rest_mesh.write_bytes(b"rest")
    ctx.checkpoint.write_bytes(b"model")
    path = tmp_path / "ocular.npz"
    archive.save(path, ctx, payload())
    assert archive.load(path, ctx)["pupil"].tolist() == [3.0, 3.0]
    refracted = tmp_path / "refracted.npz"
    archive.save(refracted, ctx, payload(), chief_ray=True)
    assert archive.load(refracted, ctx, chief_ray=True)["pupil"].tolist() == [3.0, 3.0]
    with pytest.raises(ValueError, match="version"):
        archive.load(refracted, ctx)
    with pytest.raises(ValueError, match="version"):
        archive.load(path, ctx, chief_ray=True)
    with pytest.raises(FileExistsError):
        archive.save(path, ctx, payload())
    for key, value in [
        ("frame", 3),
        ("light", np.zeros((58, 3))),
        ("pigment", [0.3, 0.3, np.nan]),
        ("directions", [[1.0, 1.0, 1.0]]),
        ("scale", [0.0, -0.1]),
        ("pupil", [5.0, 1.0]),
        ("support", np.zeros((0, 4))),
        ("spread", [0.2, 0.2, 0.2, 0.0]),
    ]:
        with pytest.raises(ValueError):
            archive.as_arrays({**payload(), key: value})
    ctx.checkpoint.write_bytes(b"other")
    with pytest.raises(ValueError, match="actor"):
        archive.load(path, ctx)


def test_actor_manifest_keeps_original_relative_assets(tmp_path):
    src = tmp_path / "input"
    out = tmp_path / "separate" / "calibration"
    out.mkdir(parents=True)
    src.mkdir()
    settings = {"asset_root": "run", "actions": "driver.npz", "calibration": {"skin": "skin.npz"}}
    path = src / "actor.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    source = AssetContext.from_json(path)
    result = write_actor(settings, source, out / "ocular.npz")
    loaded = AssetContext.from_json(result)
    assert loaded.actions == source.actions
    assert loaded.calibration["skin"] == source.calibration["skin"]
    assert loaded.calibration["ocular"] == out / "ocular.npz"
    assert "ocular" not in settings["calibration"]
    with pytest.raises(FileExistsError):
        write_actor(settings, source, out / "ocular.npz")


def test_predeclared_prefix_and_disjoint_sampling():
    class Stream:
        def __init__(self):
            self.at = 0

        def read(self):
            if self.at >= 12:
                raise AssertionError("Read a held exposure")
            self.at += 1
            return True, np.full((2, 2, 3), self.at, dtype="u1")

    reader = Stream()
    assert len(list(recording.prefix(reader, 12))) == reader.at == 12
    with pytest.raises(ValueError):
        list(recording.prefix(reader, 10))
    seq = SimpleNamespace(
        check=np.arange(40) % 5 == 2,
        size=40,
        ranges=[(0, 20), (20, 40)],
        observed={"eye_closed": np.zeros((40, 2)), "eye_conf": np.ones((40, 2)), "iris_conf": np.ones((40, 2))},
    )
    ids, weights, blocks = coverage.training_rows(seq)
    assert not seq.check[ids].any() and not weights[seq.check].any()
    assert len(np.unique(blocks)) == 8
    with pytest.raises(ValueError, match="split"):
        coverage.source_samples(seq, {"selected": np.ones((40, 2), bool)})
    use = np.tile([0.42, -0.18, 0.05], (len(ids), 1))
    selected = fit.witnesses(~seq.check, use, np.array([0.4, -0.2]))
    assert not seq.check[selected].any() and np.all(np.diff(selected) > 0)


def test_physical_excursion_and_uncoupled_wink():
    d = torch.linspace(0.0, 10.0, 201)
    value = opened(d, torch.tensor(5.0), torch.tensor(3.0))
    assert torch.all(value[d <= 2.0] == 0.0) and torch.all(value[d >= 8.0] == 1.0)
    assert torch.all(torch.diff(value) >= -1e-5)
    conf = torch.tensor([0.13, 0.92])
    axes = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    assert torch.allclose(joint_confidence(conf, axes, torch.zeros(2), 0.05), torch.full((2,), 0.92))
    assert torch.equal(joint_confidence(conf, axes, torch.tensor([0.0, 1.0]), 0.05), conf)
    axes[1] = torch.tensor([1.0, 0.0, 0.0])
    assert torch.allclose(joint_confidence(conf, axes, torch.zeros(2), 0.05), conf)


def test_supported_source_is_preserved_during_novel_gaze():
    source = torch.tensor(
        [
            [
                0.0,
                0.0,
                1000.0,
                0.0,
                0.0,
                -1.0,
                0.0,
                0.0,
                -1.0,
                12.0,
                0.0,
                0.0,
                0.0,
                12.0,
                0.0,
                1.0,
                1.0,
                1.0,
                12.0,
                0.6,
            ]
        ]
    ).repeat(2, 1)
    chart = source.clone()
    chart[:, 3:6] = torch.tensor([0.6, 0.0, -0.8])
    prior = SourceAngle.from_data(archive.as_arrays(payload()), chart)
    assert torch.equal(prior(chart, source, torch.ones(2)), chart)
    assert torch.equal(prior(source, source, torch.zeros(2)), source)
    moved = prior(chart, source, torch.tensor([1.0, 0.0]))
    assert torch.equal(moved[0], chart[0]) and not torch.equal(moved[1], chart[1])
    assert torch.equal(moved[:, :6], chart[:, :6])
    assert torch.equal(moved[:, 18:], chart[:, 18:])


def test_conditional_moments_retain_psd_and_do_not_invent_opacity():
    torch.manual_seed(13)
    n = 64
    x = torch.randn(n, 3)
    A = torch.randn(n, 3, 3)
    C = A @ A.transpose(1, 2) + torch.eye(3) * 0.02
    o = torch.rand(n)
    rho = torch.linspace(-3.0, 3.0, n)
    grad = torch.nn.functional.normalize(torch.randn(n, 3), dim=1)
    p, S, a = truncated(x, C, o, rho, grad, torch.ones(n), radius=0.0)
    assert torch.all(torch.linalg.eigvalsh(S) > 0.0)
    assert torch.all((p - x).norm(dim=-1) <= 0.80001)
    assert torch.all(((p - x) * grad).sum(-1) > -1.0e-6)
    assert torch.all((a >= 0.0) & (a <= o + 1.0e-6))
    neutral = truncated(x, C, o, rho, grad, torch.zeros(n))
    assert all(torch.allclose(aa, bb) for aa, bb in zip(neutral, (x, C, o)))


def anatomy():
    shape = np.zeros((2, 21, 3))
    u = np.linspace(-1.0, 1.0, 9)
    for k, x in enumerate([-30.0, 30.0]):
        shape[k, :, 0] = x
        shape[k, :18, 0] += np.tile(13.0 * u, 2)
        shape[k, :9, 1] = -4.0 * (1.0 - u * u)
        shape[k, 9:18, 1] = 3.0 * (1.0 - u * u)
    shape[:, :18, 2] = -10.0
    shape[:, 20, 2] = -12.0
    return shape


def test_mirrored_margin_jacobian_and_support_limit():
    rim = anatomy()
    data = payload()
    data["response"][0] = np.arange(12) * 0.08
    with pytest.raises(ValueError, match="Degenerate"):
        curve_offsets(np.zeros_like(rim), data["anchor"], data["response"])
    offset = curve_offsets(rim, data["anchor"], data["response"])
    assert np.allclose(offset[1, 1, :9, 0], -offset[2, 0, 8::-1, 0])
    assert np.allclose(offset[1, 1, :9, 1], offset[2, 0, 8::-1, 1])
    x = rim[:, :18].reshape(-1, 3)
    side = np.repeat(np.arange(2), 18)
    atlas = spatial(x, rim, side, offset)
    derivative = atlas[:, :, 3:].reshape(2, -1, 3, 3)
    assert np.linalg.svd(derivative, compute_uv=False).max() <= 0.50001
    assert (np.linalg.det(derivative + np.eye(3)) > 0.0).all()
    shift = np.zeros_like(x)
    shift[:, 1] = 1.0e-3
    numeric = (spatial(x + shift, rim, side, offset) - spatial(x - shift, rim, side, offset))[:, :, :3] / 0.002
    assert np.allclose(numeric, derivative[:, :, :, 1], atol=0.0001)


def test_direct_motion_must_be_present_to_learn_lid_follow():
    rest = anatomy()
    p = np.repeat(rest[None], 12, axis=0)
    W = np.tile(np.eye(4), (12, 1, 1))
    W[:, 2, 3] = 1000.0
    K = np.tile(np.diag([1000.0, 1000.0, 1.0]), (12, 1, 1))
    contour = p[:, :, :18, :2].reshape(12, 2, 2, 9, 2) * 1000.0 / 990.0
    with pytest.raises(ValueError, match="six"):
        fit_profiles(p, contour, W, K, rest)
    p[6:, :, 20, 0] += 5.0
    p[6:, :, 20, 1] -= 3.0
    contour[6:, :, :, 1:-1, 1] += 0.6
    measured, _n, neutral, moving = fit_profiles(p, contour, W, K, rest)
    assert neutral.sum() == moving.sum() == 6
    assert measured["scale"][0] > 0.30 and measured["scale"][1] < -0.12
    assert np.allclose(measured["response"][:, 4], 0.6, atol=0.01)


def test_tiling_keeps_occluding_material_on_projection():
    G = np.zeros((3, 10), np.float32)
    G[:, [2, 4, 6]] = 1.0
    G[:, :2] = [[145, 80], [130, 81], [270, 80]]
    G[0, 2] = 16.0
    tiles = list(fit.tiles(G, np.array([0, -1, -1]), (100, 300)))
    assert len(tiles) == 2
    assert tiles[0][4].tolist() == [0, -1]
    assert tiles[1][4].tolist() == [0, -1]


def test_apparent_iris_uses_camera_and_reverses_nasal_side():
    lens = SimpleNamespace(R=torch.full((2, 1), 7.0), curvature=torch.zeros(2, 3), id=torch.eye(3))
    ray = ChiefRay(lens)
    eye = torch.arange(2).repeat(3)
    v = torch.tensor(anatomy(), dtype=torch.float32)
    _, B = chamber_basis(v)
    settings = torch.tensor(payload()["chart"], dtype=v.dtype)
    W = torch.eye(4)
    W[2, 3] = 1000.0
    site = v[:, 20]
    delta = B[:, :, 0] * 3.0
    p = torch.cat([site, site + delta, site - delta])

    def projected(camera_x):
        W[0, 3] = -camera_x
        chart = chamber_chart(v, p, eye, W, p[:, :1] * 0.0, settings)
        live, ev = ray(v, W, eye, chart, settings, 0.07)
        assert torch.equal(chart[:, :2], live[:, :2])
        assert torch.equal(chart[:, 6:], live[:, 6:])
        assert torch.equal(chart[:, 3], live[:, 3])
        return chart, live, ev

    neutral, frontal, ev = projected(0.0)
    assert torch.equal(neutral, frontal) and torch.equal(ev, torch.zeros_like(ev))
    _, left, ev = projected(-1000.0)
    assert ev.min() > 0.9 and torch.isfinite(left).all()
    flat, right, _ = projected(1000.0)
    # Symmetric rigs swap sides when the camera crosses the face. The
    # projection narrows only in the plane of incidence.
    mirrored = left[:, 2].reshape(3, 2)[[0, 2, 1]].flip(1).flatten()
    assert torch.allclose(right[:, 2], -mirrored, atol=1.0e-5)
    assert abs(right[0, 2]) < 1.0e-4 and abs(right[1, 2]) > 0.05
    assert (right[2:4, 2] - right[4:, 2] < flat[2:4, 2] - flat[4:, 2]).all()


def test_pigment_never_brightens_or_overrides_occlusion():
    data = SimpleNamespace(
        luma=torch.tensor([0.299, 0.587, 0.114]),
        mean=torch.tensor([0.13, 0.09, 0.08]),
        bound=0.20,
        sigma=0.04,
        mid=1.0,
        width_r=0.07,
    )
    color = torch.tensor([[0.07, 0.06, 0.06], [0.82, 0.76, 0.72], [0.82, 0.76, 0.72], [0.82, 0.76, 0.72]])
    side = torch.tensor([0, 0, 1, 1])
    radius = torch.tensor([0.1, 0.2, 0.4, 2.0])
    rim = torch.tensor([[-10.0, 10.0], [-10.0, 10.0]])
    corrected = condition(color, radius, torch.zeros(4), rim, side, torch.tensor([0.75, 0.0]), data, torch.ones(2))
    assert torch.equal(corrected[0], color[0])
    assert torch.equal(corrected[2:], color[2:])
    assert torch.all((corrected[1] < color[1]) & (corrected[1] >= data.mean))
    geometric = condition(
        color,
        radius,
        torch.zeros(4),
        rim,
        side,
        torch.tensor([0.75, 0.0]),
        data,
        torch.ones(2),
        torch.tensor([1.0, 0.0]),
    )
    assert torch.all(geometric[1] < corrected[1])
    assert torch.equal(geometric[2:], color[2:])


def test_support_at_measured_poses_and_unsupported_actors():
    with pytest.raises(ValueError, match="blink_response"):
        require_integrated(SimpleNamespace())
    with pytest.raises(ValueError, match="lens"):
        require_integrated(SimpleNamespace(planes=SimpleNamespace(blink_response=True)))
    chart = torch.zeros(2, 20)
    chart[:, 2] = 1000.0
    chart[:, 5] = -1.0
    coverage = Coverage(archive.as_arrays(payload()), chart)
    geometry, material = coverage.camera(chart)
    assert geometry == material == 0.0
    chart[:, 3:6] = torch.tensor([0.25, 0.0, -((1.0 - 0.25**2) ** 0.5)])
    geometry, material = coverage.camera(chart)
    assert 0.0 < geometry < material <= 1.0
