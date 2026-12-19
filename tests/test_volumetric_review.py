"""Small public CPU fixtures for RGB regression, portability and optional finishes."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head.cli import main
from gaussian_head.volumetric.bundle import bundle
from gaussian_head.volumetric.cheek import CheekContact
from gaussian_head.volumetric.context import AssetContext
from gaussian_head.volumetric.relief import Relief
from gaussian_head.volumetric.replay import camera_rows, measure_frame, replay
from gaussian_head.volumetric.sclera import Opal


def test_private_bundle_round_trip(tmp_path, monkeypatch):
    source = tmp_path / "original"
    source.mkdir()
    config = {}
    for name in (
        "actions",
        "checkpoint",
        "stage2",
        "rest_field",
        "rest_mesh",
        "subject",
        "gnm_model",
        "openxr_map",
        "landmarks",
    ):
        asset = source / (name + ".npz")
        np.savez(asset, x=np.arange(4))
        config[name] = asset.name
    surface = source / "audit/silhouette"
    surface.mkdir(parents=True)
    np.savez(surface / "surface.npz", axes=np.ones(2))
    config["calibration"] = {"specular_cal": "subject.npz"}
    config["vertex_groups_dir"] = "groups"
    groups = source / "groups"
    groups.mkdir()
    np.savez(groups / "lids.npz", lids=np.zeros(1))
    f = source / "config.json"
    f.write_text(json.dumps(config))
    path = bundle(f, tmp_path / "private")
    assert str(tmp_path) not in path.read_text()
    with pytest.raises(FileExistsError):
        bundle(f, path.parent)
    monkeypatch.setenv("GAUSSIAN_HEAD_GNM_MODEL", str(source / "gnm_model.npz"))
    monkeypatch.setenv("GAUSSIAN_HEAD_VERTEX_GROUPS", str(groups))
    moved = tmp_path / "moved"
    path.parent.rename(moved)
    path = moved / "actor.json"
    ctx = AssetContext.from_json(path)
    assert ctx.resolve_calibration("specular_init").is_file()
    assert (
        ctx.resolve_calibration("mentalis_surface").read_bytes()
        == (surface / "surface.npz").read_bytes()
    )
    np.savez(groups / "unexpected.npz", zeros=np.zeros(1))
    with pytest.raises(ValueError, match="group set"):
        AssetContext.from_json(path)
    ctx.checkpoint.write_bytes(b"partial")
    with pytest.raises(ValueError, match="Asset mismatch"):
        AssetContext.from_json(path)


def test_signed_rgb_motion_and_reference():
    a = np.array([[[255, 0, 255]]], dtype="u1")
    b = 255 - a
    error, row = measure_frame(a, b)
    assert row == {"mae": 255.0}
    _, row = measure_frame(b, a, error, b)
    assert row == {
        "mae": 255.0,
        "delta_mae": 510.0,
        "reference_mae": 0.0,
        "reference_max": 0,
    }


def test_frame_ranges_and_regression_failure(tmp_path, monkeypatch):
    import gaussian_head.volumetric.replay as module

    frames = np.zeros((6, 720, 720, 3), dtype="u1")
    frames[2:] = 32
    split = SimpleNamespace(
        neutral_count=1, neutral_check=[0], segments=[(0, 2), (2, 4)]
    )
    seq = SimpleNamespace(
        size=5,
        dyn_size=4,
        scene={"W": [np.eye(4)], "K": [np.eye(3)]},
        split=split,
        check=np.array([True, False, False, True, False]),
        ranges=[*split.segments, (4, 5)],
        image=lambda j: frames[j],
    )
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_text("fixture")
    capture = SimpleNamespace(
        sequence=seq,
        driver=checkpoint,
        e=np.zeros((5, 383)),
        g=np.zeros((5, 2)),
        W=np.zeros((5, 4, 4)),
        K=np.zeros((5, 3, 3)),
        torso=np.ones((5, 6)),
        summary=lambda: {},
    )
    stream = list(camera_rows(capture))
    assert len(stream) == 6 and stream[-1][-1] is None
    assert np.all(stream[4][-1] == 1) and not stream[-1][0].any()
    monkeypatch.setattr(
        module.AssetContext,
        "from_json",
        lambda path: SimpleNamespace(checkpoint=checkpoint),
    )
    monkeypatch.setattr(module.RegisteredCapture, "from_json", lambda path: capture)
    monkeypatch.setattr(
        module,
        "VolumetricStage",
        lambda *a, **kw: SimpleNamespace(
            A=SimpleNamespace(x=[0]),
            render=lambda *a, **kw: frames[0],
            read=lambda img: img,
        ),
    )
    np.save(tmp_path / "ref.npy", frames)
    dest = tmp_path / "run"
    with pytest.raises(SystemExit) as err:
        main(
            [
                "volumetric-replay",
                "actor",
                "capture",
                "--reference",
                str(tmp_path / "ref.npy"),
                "--out",
                str(dest),
            ]
        )
    assert err.value.code == 2
    report = json.loads((dest / "report.json").read_text())
    assert report["differing_frames"] == 4 and report["reference_max"] == 32
    assert [s["transitions"] for s in report["segments"]] == [1, 1, 0, 0]
    assert [s["delta_mae"] for s in report["segments"]] == [0.0, 0.0, None, None]
    with pytest.raises(ValueError, match="new replay"):
        replay("actor", "capture", dest)


def test_acquired_sclera_and_skin_bounds(tmp_path):
    field = Opal()
    q = torch.zeros(2, 32)
    q[:, 7] = 1.0
    guide = torch.zeros(2, 5)
    base = torch.zeros(2, 3)
    q[1, 26:28] = 1.5
    y = field.resolve(q, base, guide)
    assert torch.equal(y[0], base[0])
    assert (y[1] > 0).all() and (y[1] < 1).all()
    asset = tmp_path / "skin.npz"
    avatar = SimpleNamespace(x=torch.zeros(3, 3), part=torch.tensor([0, 0, 1]))
    fields = {
        "center": (1, 3),
        "P": (3, 8),
        "H": (720, 28),
        "basis": (28, 1),
        "gate": (1,),
    }
    arrays = {k: np.ones(shape, dtype="f") for k, shape in fields.items()}
    np.savez(asset, ids=[0], landmarks=[1], scale=1.0, **arrays)
    skin = Relief(avatar, asset)
    c = torch.zeros_like(avatar.x)
    result = skin.apply(avatar.x, torch.eye(4), c)
    assert 0 < result[0, 0] <= 18 / 255 and not result[1:].any()
    np.savez(asset, ids=[2], landmarks=[1], scale=1.0, **arrays)
    with pytest.raises(ValueError, match="skin required"):
        Relief(avatar, asset)


def test_missing_cheek_support_is_an_error():
    rig = SimpleNamespace(V_rest_np=np.zeros((3, 3)), F_np=np.array([[0, 1, 2]]))
    avatar = SimpleNamespace(
        r=rig, x=torch.zeros(1, 3), part=torch.tensor([8]), b=torch.tensor([0])
    )
    with pytest.raises(ValueError, match="exterior skin"):
        CheekContact(avatar)
