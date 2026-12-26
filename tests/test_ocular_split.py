"""MIT. CPU-only tests for the boundary between angular rendering and calibration."""

from dataclasses import fields, replace
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as Bag

import numpy as np
import pytest
from scipy import sparse
import torch

from gaussian_head_actor.volumetric import optics
from gaussian_head_actor.volumetric.context import AssetContext
from gaussian_head_actor.volumetric.ocular import __main__ as cli
from gaussian_head_actor.volumetric.ocular import extract, photo, train
from gaussian_head_actor.volumetric.ocular.archive import read
from gaussian_head_actor.volumetric.ocular.basis import Layout, Sweep, visibility


def fixture(tmp_path, monkeypatch):
    # A private asset_root distinct from the config directory. Paths include spaces.
    root = tmp_path / "actor files"
    root.mkdir()
    path = tmp_path / "actor.json"
    keys = ("subject", "stage2", "rest_field", "rest_mesh", "actions", "checkpoint", "gnm_model")
    for key in keys:
        (root / key).write_bytes(key.encode())
    path.write_text(json.dumps(dict(asset_root=root.name, **dict(zip(keys, keys)))), encoding="utf-8")
    ctx = AssetContext.from_json(path)
    yaw = np.deg2rad([-34, -27, -20, -13, -6, 0, 9, 12, 28, 35])
    n = len(yaw)
    W = np.repeat(np.eye(4)[None], n, axis=0)
    W[:, 0, 0] = W[:, 2, 2] = np.cos(yaw)
    W[:, 0, 2], W[:, 2, 0], W[:, 2, 3] = np.sin(yaw), -np.sin(yaw), 100
    K = np.repeat(np.array([[[60, 0, 8], [0, 60, 6], [0, 0, 1.]]]), n, axis=0)
    rgb = np.broadcast_to(np.arange(n, dtype="u1")[:, None, None, None], (n, 12, 16, 3))
    hold = np.arange(n) == 2
    training = ~hold & (np.arange(n) != 5)  # row 5 was also excluded as a duplicate
    sweep = Sweep(rgb, np.zeros((n, 478, 2)), W, K, np.linspace(0, 1, 596, dtype="f"),
                  np.array([1.0, -27.0]), training, hold)
    ids = torch.arange(2)
    xyz = torch.zeros((2, 3))
    base = Bag(x=xyz, globe=ids, eps=0.09, bg=torch.zeros(3))
    layer = Bag(ids=ids[:0], side=ids[:0], top=ids[:0], env=torch.zeros(0))
    r = Bag(ids=ids, stroma=Bag(chart=torch.ones(2, 5)))
    net = Bag(A=base, reflection=r, planes=layer, lid_field=Bag(vertices=torch.arange(42).view(2, 21)),
              training=False)
    stage = Bag(net=net, ctx=ctx, graph=None, directional=True)

    def load(e, g, matrix):
        stage.e, stage.g, stage.W = (torch.as_tensor(v, dtype=torch.float32) for v in (e, g, matrix))

    def field(e, g, W, fade):
        assert not fade and len(e) == 596
        color = torch.full((2, 3), 0.3) + W[0, 2] / 10 + e[-1] / 10 + g[0] / 200
        r.packet = torch.zeros(2, 20), torch.ones(2, 3, 4, 4), torch.eye(2)
        values = xyz, torch.eye(3).repeat(2, 1, 1) * 10000, torch.full((2,), 0.94), color
        return values, None, None, torch.zeros(42, 3), None

    stage.load, net.field = load, field
    pixels = np.indices((8, 10)).reshape(2, -1).T[:, ::-1].copy() + [3, 2]
    monkeypatch.setattr(photo, "observed_region", lambda *a: (pixels, np.ones(len(pixels), "f")))
    monkeypatch.setattr(photo, "classify", lambda *a: np.zeros((2, len(pixels), 2), bool))

    def raster(field, W, K, bg, size, eps, globe, packet, *, extra, witness):
        assert size == (16, 12) and witness
        torch.testing.assert_close(extra, torch.eye(2))
        x, y = pixels.T
        X, cov, o, c = [a.numpy() for a in field]
        response = visibility(X, cov, o, W.numpy(), K.numpy(), eps, pixels)
        rgb, aux = torch.zeros(12, 16, 3), torch.zeros(12, 16, 6)
        aux[y, x, :3] = torch.tensor([0.04, 0.03, 0.02])
        aux[y, x, 3] = torch.from_numpy(response.sum(1).A1)
        aux[y, x, 4:] = torch.tensor([0.12, 0.21])
        rgb[y, x] = torch.from_numpy(response @ c) + aux[y, x, :3]
        return rgb, None, aux, None

    monkeypatch.setattr(optics, "integrate", raster)
    return path, stage, sweep


def test_primary_always_cpu_success_and_failure(tmp_path, monkeypatch):
    actor, stage, _ = fixture(tmp_path, monkeypatch)
    out = tmp_path / "result"
    monkeypatch.setattr(cli.RegisteredCapture, "from_json", lambda _: Bag(sequence=None))
    monkeypatch.setattr(extract.subprocess, "run", lambda *a, **kw: pytest.fail("Unexpected extraction"))

    def make_stage(ctx, **options):
        assert options["device"] == "cpu" and not any(options[k] for k in ("accelerate", "graph", "reuse"))
        return stage

    def fit(net, cap, primary, **kw):
        primary.mkdir()
        for name in ("corneal", "tarsal"):
            np.savez(primary / (name + ".npz"), values=np.ones(2))
        return {"steps": kw["steps"]}

    monkeypatch.setattr(extract, "VolumetricStage", make_stage)
    monkeypatch.setattr(cli, "fit_ocular", fit)
    monkeypatch.setattr(cli, "CalibratedEyes", lambda n, groups: None)
    with pytest.raises(ValueError, match="--extract-device"):
        cli.train(actor, "capture", out, sweeps=tmp_path, device="cpu")
    for bad in ([], "cmd", [42], [""]):
        with pytest.raises(ValueError, match="wrapper"):
            cli.train(actor, "capture", out, extract_wrapper=bad)
    for device in ("cuda", "cpu"):
        dest = out / device
        result = cli.train(actor, "capture", dest, device=device, steps=2)
        assert set(read(result, stage.ctx.rest_mesh)) == {"tarsal", "corneal"}
        with pytest.raises(FileExistsError):
            cli.train(actor, "capture", dest)


def test_failed_wrapper_does_not_publish_an_incomplete_archive(tmp_path, monkeypatch):
    actor, stage, sweep = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "open_stage", lambda ctx, device: stage)
    monkeypatch.setattr(cli.RegisteredCapture, "from_json", lambda _: Bag(sequence=None))
    monkeypatch.setattr(cli, "studies", lambda *a: (Bag(samples=sweep, receipt=lambda: {}),))

    def primary(net, cap, work, **kw):
        work.mkdir()
        for name in ("corneal", "tarsal"):
            np.savez(work / (name + ".npz"), values=np.ones(2))
        return {}

    monkeypatch.setattr(cli, "fit_ocular", primary)
    monkeypatch.setattr(cli, "fit_contact", lambda *a, **kw: train.fit_contact(*a, learn_follow=False, **kw))
    # Exercise actual argv handling through a wrapper that declines the job before any CUDA work.
    wrapper = [sys.executable, "-c", "raise SystemExit(17)"]
    output = tmp_path / "new actor"
    monkeypatch.setattr(sys, "argv", [
        "ocular", "--actor", str(actor), "--capture", "registered", "--sweeps", str(tmp_path),
        "--output", str(output), "--device", "cpu", "--extract-device", "cuda",
        "--extract-wrapper-json", json.dumps(wrapper),
    ])
    with pytest.raises(subprocess.CalledProcessError) as failure:
        cli.main()
    assert failure.value.returncode == 17
    assert not output.exists() and not list(tmp_path.glob("eye-fit-*"))


def test_split_matches_single_process_and_excludes_reserved_rows(tmp_path, monkeypatch):
    actor, stage, s = fixture(tmp_path, monkeypatch)
    work = tmp_path / "job folder"
    (work / "primary").mkdir(parents=True)
    for part in ("tarsal", "corneal"):
        np.savez(work / "primary" / (part + ".npz"), values=np.zeros(2))
    layout = Layout.actor(stage.net)
    schedule = [s.samples(6).tolist()] * 2
    sweeps = (s, replace(s, e=s.e * 0.5, g=-s.g))
    assert not set(schedule[0]) & {2, 5}

    def support(field, v, W):
        return (*field[:3], field[3] + 0.07)

    expected = [[photo.capture(stage, support, layout, sweep, i) for i in rows]
                for sweep, rows in zip(sweeps, schedule)]
    wrapper = ["lease with spaces", "--run"]
    active = False

    def run(argv, *, check):
        nonlocal active
        assert check and argv[:-1] == [
            *wrapper, sys.executable, "-m", "gaussian_head_actor.volumetric.ocular.extract", "--request"
        ]
        request = Path(argv[-1])
        plan = json.loads(request.read_text())
        assert plan["device"] == "cuda:1"
        for q, sweep, rows in zip(plan["studies"], sweeps, schedule, strict=True):
            assert set(q) == {"rows", "W", "K", "e", "g", "shape"} and q["rows"] == rows
            for key in ("W", "K", "e", "g"):
                data = getattr(sweep, key)
                np.testing.assert_array_equal(q[key], data[rows] if key in ("W", "K") else data)
        active = True
        extract.render_request(request)
        active = False

    def observe(*args, **kwargs):
        assert not active
        return photo.observe(*args, **kwargs)

    monkeypatch.setattr(extract.subprocess, "run", run)
    monkeypatch.setattr(extract, "open_stage", lambda ctx, device: stage)
    monkeypatch.setattr(extract, "Ocular", lambda net, root: support)
    monkeypatch.setattr(extract, "observe", observe)
    got = extract.extract_views(layout, sweeps, schedule, actor=actor, identity=extract.actor_identity(actor, stage.ctx),
                                stage=stage, work=work, device="cuda:1", wrapper=wrapper)
    train.validate_groups(sweeps, got)
    for batch, control, sweep in zip(got, expected, sweeps, strict=True):
        for row, ref in zip(batch, control, strict=True):
            for attr in fields(ref):
                a, b = getattr(row, attr.name), getattr(ref, attr.name)
                if sparse.issparse(a):
                    a, b = a.toarray(), b.toarray()
                np.testing.assert_array_equal(a, b)
            np.testing.assert_allclose(row.transport[0], [0.12, 0.21])
            np.testing.assert_allclose(row.light[0], [0.04, 0.03, 0.02])
            np.testing.assert_allclose(row.coverage[0], 1 - 0.06**2, atol=0.001)
            radiance = 0.37 + sweep.W[row.index, 0, 2] / 10 + sweep.e[-1] / 10 + sweep.g[0] / 200
            np.testing.assert_allclose(row.color, radiance, atol=1e-7)
            np.testing.assert_allclose(row.source, row.index / 255.0)
            np.testing.assert_allclose(row.primary, row.response @ row.color + row.light)
    for excluded in (2, 5):
        with pytest.raises(ValueError, match="Unadmitted"):
            extract._cameras(s, [excluded])
    with pytest.raises(ValueError, match="training schedule"):
        train.fit_contact(stage, None, [Bag(samples=s, receipt=lambda: {})], None,
                          learn_follow=False, limit=6, extract=lambda *_: [got[0][::-1]])
    request = work / "request.json"
    with pytest.raises(ValueError, match="camera row"):
        extract._read_sample(work, "other-request", 0, schedule[0][0], len(layout.ids))
    stage.ctx.actions.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed before"):
        extract.render_request(request)
