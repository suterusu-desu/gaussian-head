"""Synthetic fixtures only. CUDA and actor assets are not needed."""

import hashlib
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_head.mesh import oracle
from gaussian_head.mesh.oracle import MASKS, calibrated_camera, unpack, views
from gaussian_head.mesh.oracle_material import pigment_map


@pytest.mark.parametrize(
    ("pose", "changed"),
    [("neutral", "hair.npz"), ("neutral", "mesh.npz"), ("smile", "mesh.npz")],
)
def test_export_seals_payload_and_rechecks_before_resume(
    tmp_path, monkeypatch, pose, changed
):
    class Tensor(np.ndarray):
        def cpu(self):
            return self

        def numpy(self):
            return np.asarray(self)

    scene = tmp_path / "scene.npz"
    np.savez(scene, W=np.eye(4)[None], K=np.eye(3)[None], names=["front"])
    values = np.arange(6).reshape(2, 3).view(Tensor)
    stage = SimpleNamespace(
        ctx=SimpleNamespace(checkpoint=scene, actions=scene),
        A=SimpleNamespace(rest_path=scene, hair=[1], c=values),
        control=lambda _: (np.zeros(383), np.zeros(2)),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=nullcontext))
    monkeypatch.setitem(
        sys.modules,
        "gaussian_head.volumetric.stage",
        SimpleNamespace(VolumetricStage=lambda *a, **kw: stage),
    )
    monkeypatch.setattr(oracle, "views", lambda _: [(0, 0)] * 3)
    monkeypatch.setattr(oracle, "part_weights", lambda _: None)
    monkeypatch.setattr(
        oracle,
        "render_probe",
        lambda *a, **kw: ({"depth": values}, values, (values,) * 3, 0.0),
    )

    def batch(first):
        oracle.export(
            scene,
            scene,
            tmp_path,
            [pose],
            size=32,
            source_size=32,
            first=first,
            stop=first + 1,
        )

    batch(0)
    folder = tmp_path / pose
    path = folder / "manifest.json"
    initial = json.loads(path.read_text(encoding="utf-8"))
    assert set(initial["sha256"]) == {
        "actor",
        "checkpoint",
        "actions",
        "capture",
        "rest_field",
    }
    files = ["mesh.npz", "hair.npz"] if pose == "neutral" else ["mesh.npz"]
    expected = {f: hashlib.sha256((folder / f).read_bytes()).hexdigest() for f in files}
    assert (
        initial["payload_sha256"] == oracle.require_payload(folder, initial) == expected
    )
    batch(1)
    prior = path.read_bytes()
    resumed = json.loads(prior)
    assert resumed["payload_sha256"] == expected
    assert resumed["views"][:1] == initial["views"]
    np.savez(folder / changed, other=values)
    with pytest.raises(ValueError, match="payload"):
        batch(2)
    assert path.read_bytes() == prior
    assert not (folder / "002.npz").exists()


def test_require_payload_rejects_unsealed_incomplete_or_wrong_pose(tmp_path):
    folder = tmp_path / "neutral"
    folder.mkdir()
    np.savez(folder / "mesh.npz", vertices=np.eye(3))
    np.savez(folder / "hair.npz", x=np.eye(3))
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()
    }
    for manifest in (
        {"pose": "neutral", "sha256": hashes},
        {"pose": "neutral", "payload_sha256": {"mesh.npz": hashes["mesh.npz"]}},
        {"pose": "neutral", "payload_sha256": {**hashes, "extra.npz": "x"}},
        {"pose": "blink", "payload_sha256": hashes},
    ):
        with pytest.raises(ValueError, match="payload"):
            oracle.require_payload(folder, manifest)
    (folder / "hair.npz").unlink()
    with pytest.raises(ValueError, match="payload"):
        oracle.require_payload(folder, {"pose": "neutral", "payload_sha256": hashes})


def test_capture_view_is_scaled_without_recentring():
    k = np.array([[500, 0, 111], [0, 400, 120], [0, 0, 1]], dtype="f")
    w = np.eye(4, dtype="f")
    w[:3, 3] = [1, 2, 333]
    back = np.diag([-1, 1, -1, 1]) @ w
    scene = {"W": np.stack([back, w]), "K": np.stack([k, k])}
    W, K, frame = calibrated_camera(scene, 1, 0, 1024, 256)
    assert frame == 1
    np.testing.assert_array_equal(W, w)
    np.testing.assert_array_equal(K[:2], 4 * k[:2])
    np.testing.assert_array_equal(K[2], k[2])
    np.testing.assert_array_equal(scene["K"][1], k)
    assert calibrated_camera(scene, -179, 0, 256, 256)[2] == 0
    scene["W"][1, 0, 0] = -1
    with pytest.raises(ValueError, match="rigid"):
        calibrated_camera(scene, 0, 0, 256, 256)


def test_moving_views_have_paired_neutral_and_wide_coverage():
    neutral, dynamics = views(True), views(False)
    assert dynamics == neutral[: len(dynamics)]
    assert len(set(neutral)) == len(neutral)
    assert {(0, 0), (90, 0), (-90, 0), (0, -22), (0, 22)} <= set(dynamics)
    assert {(180, 0), (0, 70), (0, -64)} <= set(neutral)


def test_layer_moments_and_world_normal():
    torch = pytest.importorskip("torch")
    # Rotation maps world +X onto camera +Z. A front-facing plane has normal -X.
    w = torch.tensor(
        [
            [0.0, 0.0, -1.0, 2.0],
            [0.0, 1.0, 0.0, -3.0],
            [1.0, 0.0, 0.0, 1750.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    k = torch.tensor([[800.0, 0.0, 4.5], [0.0, 800.0, 4.5], [0.0, 0.0, 1.0]])
    alpha = torch.full((9, 9, 1), 0.8)
    alpha[:, 0] = 0
    bg = torch.tensor([0.11, 0.31, 0.56])
    rgb = (1 - alpha) * bg + alpha * 0.46
    # Visibility weights 0.2 and 0.6, centered depths -4 and 0.
    mass = torch.zeros(9, 9, 8 + len(MASKS))
    mass[..., :2] = torch.tensor([-1.0, 4.0])
    mass[..., 2:5] = 0.32
    mass[..., 5:8] = 0.44
    mass[..., 8 + MASKS.index("skin")] = 0.75
    mass[..., 8 + MASKS.index("hair")] = 0.25
    result = unpack(rgb, alpha, mass * alpha, bg, w, k)
    for key, expected in {
        "depth": 1749,
        "sigma": np.sqrt(3),
        "normal": [-1, 0, 0],
        "rgb": 0.46,
        "dc": 0.32,
        "diffuse": 0.44,
        "skin": 0.75,
        "hair": 0.25,
    }.items():
        np.testing.assert_allclose(result[key][4, 4].numpy(), expected, atol=1e-6)
        assert torch.isfinite(result[key]).all()
        assert not torch.count_nonzero(result[key][:, 0])


def test_calibration_local_crown_indices_are_not_dense_indices():
    x = np.arange(18, dtype="f").reshape(6, 3)
    part = np.array([9, 6, 0, 11, 10, 6])
    eye = {
        "ids": np.array([5, 1]),
        "measured": np.array(
            [
                [0.8, 0.7, 0.6, 0.4, 0],
                [0.1, 0.08, 0.06, 0.9, 1],
            ]
        ),
    }
    mouth = {
        "enamel": np.array([1]),
        "tone": np.array([[0.7, 0.6, 0.5]]),
        "authority": np.array([0.7]),
        "blade": np.array([3]),
        "origin": x[[3]],
        "wet": np.array([[0.5, 0.3, 0.3]]),
        "confidence": np.array([1]),
    }
    data = pigment_map(x, part, eye, mouth)
    np.testing.assert_array_equal(
        data["enamel"], [False, False, False, False, True, False]
    )
    np.testing.assert_array_equal(data["iris"], [0, 1, 0, 0, 0, 0])
    np.testing.assert_allclose(data["weight"], [0, 0.9, 0, 1, 0.7, 0.4])
    np.testing.assert_allclose(data["pigment"][4], mouth["tone"][0])
    with pytest.raises(ValueError, match="calibration"):
        pigment_map(x, part, eye, dict(mouth, enamel=np.array([-1])))
    with pytest.raises(ValueError, match="layout"):
        pigment_map(x + 1, part, eye, mouth)
