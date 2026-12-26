# SPDX-License-Identifier: MIT
"""Native oral calibration uses synthetic metric, sensor, and control fixtures only."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace as Box

import numpy as np
import pytest
import torch

from gaussian_head_actor.volumetric import AssetContext
from gaussian_head_actor.volumetric.oral_field import configure, install
from gaussian_head_actor.volumetric.oral_field.__main__ import parser, plan, run, studies
from gaussian_head_actor.volumetric.oral_field.optical import Optical, projection_args
from gaussian_head_actor.volumetric.oral_field.reference import measure_origin
from gaussian_head_actor.volumetric.oral_field.runtime import signature
from gaussian_head_actor.volumetric.oral_field.sources import digest, mapping, observation
from gaussian_head_actor.volumetric.oral_field.supplement import exposures


class Finish(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.contact = Box(upper_rim=torch.tensor([6]), lower_rim=torch.tensor([7]))

    def forward(self, net, vertices, field):
        return field


def fixture(path):
    positions = torch.tensor([[-0.7, -1.0, -1.0], [0.8, -0.5, -1.0], [0.4, -5.0, 1.0], [24.0, -20.0, -2.0]])
    tags = torch.tensor([9, 10, 4, 1])
    r = Box(sticky_up=torch.arange(8, 103), sticky_lo=torch.arange(103, 198))
    basis = torch.cat([torch.eye(3), -torch.eye(3)])
    net = Box(
        A=Box(x=positions, part=tags, r=r),
        inc0=torch.zeros(3),
        arch_c=torch.zeros(3),
        arch=torch.arange(6),
        localfit=0.5 * basis.T,
        enamel_finish=Finish(),
    )
    params = {"jaw_surface": np.zeros((2, 3, 2), "f"), "jaw_companion": np.zeros(2, "f")}
    stage = Box(
        ctx=AssetContext(calibration={"oral_field": path}), control=Box(d=params), net=net, graph=None
    )
    mask = np.array([True, True, True, False])
    crown = np.zeros((3, 16), "f")
    crown[:2, :3] = [[-0.75, -2.0, -2.0], [0.5, 0.5, -1.0]]
    crown[:2, 3:12] = np.diag([0.13, 0.27, 0.17]).ravel()
    crown[:2, 12:] = [0.76, 0.75, 0.72, 0.70]
    profile = np.empty((2, 129, 4), "f")
    profile[0] = [-4.0, 2.0, -2.0, 1.0]
    profile[1] = [0.0, 4.0, -1.0, 1.0]
    coverage = np.zeros((2, 8), "f")
    coverage[:, 0] = 4.0
    payload = {
        "version": 1,
        "mask": mask,
        "cloud": signature(positions.numpy()[mask], tags.numpy().astype("i")[mask]),
        "controls": signature(*params.values()),
        "jaw_surface": np.full((2, 3, 2), 0.125, "f"),
        "jaw_companion": np.array([0.1, -0.1], "f"),
        "delta": np.zeros((3, 10), "f"),
        "light": np.zeros((3, 15), "f"),
        "gain": np.zeros(3, "f"),
        "crown": crown,
        "gate": np.array([1.0, 1.0, 1.0, 0.8, 0.8, 0.9, 0.7, 0.15, 0.08], "f"),
        "occlusion": np.zeros(3, "f"),
        "coverage": coverage,
        "profile": profile,
        "rim": np.full((2, 129, 3), 0.45, "f"),
        "tissue": np.array([0.7, 0.8, 0.9, 0.85], "f"),
    }
    np.savez(path, **payload)
    field = (positions, torch.eye(3).expand(4, 3, 3).clone(), torch.full((4,), 0.5), torch.full((4, 3), 0.4))

    def vertices(angle, offset):
        s, c = float(np.sin(angle)), float(np.cos(angle))
        R = torch.tensor([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])
        ctr = torch.tensor([0.0, offset, 0.0])
        v = torch.zeros((198, 3))
        v[:6] = basis @ R + ctr
        v[6, 1] = -7.0
        v[7, 1] = offset
        v[8:103, 0] = torch.linspace(-24, 24, 19).repeat(5)
        v[103:198, 0] = -v[8:103, 0]
        return v, R, ctr

    return stage, payload, field, vertices


def test_explicit_stage_calibration_is_rigid_and_memoryless(tmp_path):
    stage, bundle, field, vertices = fixture(tmp_path / "material.npz")
    net = stage.net
    v, R, ctr = vertices(0.42, 22.0)
    assert net.enamel_finish(net, v, field) is field
    configure(stage)
    assert len(net.enamel_finish._forward_hooks) == 1
    np.testing.assert_allclose(stage.control.d["jaw_surface"], 0.125)
    np.testing.assert_allclose(stage.control.d["jaw_companion"], [0.1, -0.1])
    x, cov, alpha, color = net.enamel_finish(net, v, field)
    fitted = torch.from_numpy(bundle["crown"])
    torch.testing.assert_close(x[0], fitted[0, :3])
    torch.testing.assert_close(x[1], fitted[1, :3] @ R + ctr)
    torch.testing.assert_close(cov[1], R.T @ fitted[1, 3:12].reshape(3, 3) @ R)
    torch.testing.assert_close(x[2:], field[0][2:])
    torch.testing.assert_close(cov[2:], field[1][2:])
    for a, b in zip((x, cov, alpha, color), field, strict=True):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a[-1], b[-1])
    assert min(alpha[:2]) > 0.5
    closed, *_ = vertices(0.0, 0.0)
    quiet = net.enamel_finish(net, closed, field)
    assert not quiet[2][:2].any()
    for a, b in zip((x, cov, alpha, color), net.enamel_finish(net, v, field), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="once"):
        configure(stage)
    assert len(net.enamel_finish._forward_hooks) == 1


def test_absence_and_explicit_direct_registration(tmp_path):
    path = tmp_path / "material.npz"
    stage, _, field, vertices = fixture(path)
    stage.ctx.calibration = {}
    assert configure(stage) is stage
    assert not hasattr(stage, "_fitted_oral")
    assert not stage.net.enamel_finish._forward_hooks
    assert stage.net.enamel_finish(stage.net, vertices(0.0, 16.0)[0], field) is field
    stage.graph = object()
    with pytest.raises(RuntimeError, match="uncaptured"):
        install(stage, path)
    stage.graph = None
    install(stage, path, jaw=False)
    assert not stage.control.d["jaw_companion"].any()
    assert len(stage.net.enamel_finish._forward_hooks) == 1


@pytest.mark.parametrize(
    "bad", ["surface", "cloud", "cov", "position", "skin", "gain", "origin", "control", "missing"]
)
def test_archive_mismatches_fail_before_installation(tmp_path, bad):
    path = tmp_path / "material.npz"
    stage, p, _, _ = fixture(path)
    if bad == "surface":
        p["jaw_surface"][0, 0, 0] = np.nan
    if bad == "cloud":
        stage.net.A.x[0, 0] += 0.25
    if bad == "cov":
        p["crown"][0, 3] = -0.1
    if bad == "position":
        p["crown"][1, 0] = 58.0
    if bad == "skin":
        p["delta"][2, 0] = 0.1
    if bad == "gain":
        p["gain"][0] = np.inf
    if bad == "origin":
        p["origin"] = np.full(3, 50.0)
    if bad == "control":
        p["controls"] = "mismatched-controls"
    if bad == "missing":
        stage.control.d.pop("jaw_companion")
    np.savez(path, **p)
    with pytest.raises(ValueError):
        configure(stage)
    assert not stage.control.d["jaw_surface"].any()
    assert not stage.net.enamel_finish._forward_hooks


def test_dental_reference_is_topological():
    x, y, z = np.meshgrid(np.linspace(-4, 4, 5), np.linspace(-8, 0, 7), np.linspace(-3, 0, 5))
    upper = np.stack([x, y, z], -1).reshape(-1, 3)
    xyz = np.vstack([upper, upper + [0.2, 9.0, 0.7]]).astype("f")
    lower = np.arange(len(xyz)) >= len(upper)
    valid = np.ones(len(xyz), bool)
    ref = measure_origin(xyz, valid, lower)
    t = np.array([12.0, -25.0, 9.0], "f")
    order = np.random.default_rng(4).permutation(len(xyz))
    moved = measure_origin(xyz[order] + t, valid[order], lower[order])
    np.testing.assert_allclose(moved, ref + t, atol=1.0e-5)
    with pytest.raises(ValueError):
        measure_origin(xyz, valid, ~valid)


def test_source_split_and_sensor_coordinates():
    seq = Box(
        size=3,
        split=Box(segments=[1]),
        ranges=[0, 1],
        kind=np.array([0, 1, 1]),
        row=np.array([0, 0, 1]),
        check=np.array([False, True, False]),
        group=np.array([1, 2, 2]),
        meas=[
            {"frame": np.array([1]), "take": np.array([1])},
            {"frame": np.array([3, 7]), "index": np.array([0, 1])},
        ],
        fits=[None, {"f": np.array([3, 7])}],
    )
    assert mapping(seq, [0, 2]) == [{1: 0}, {7: 2}]
    assert mapping(seq, [1], True) == [{}, {3: 1}]
    with pytest.raises(ValueError):
        mapping(seq, [0, 1])
    seq.meas[0]["frame"][0] = 3
    # A training row and a reserved row can alias through two paths to the same video.
    with pytest.raises(ValueError, match="Repeated raw exposure"):
        mapping(seq, [0, 2], source_ids=["same", "same"])
    assert mapping(seq, [0, 2], source_ids=["first", "second"]) == [{3: 0}, {7: 2}]
    seq.meas[0]["frame"][0] = 1
    seq.fits[1]["f"][1] = 6
    with pytest.raises(ValueError):
        mapping(seq, [0, 2])


def test_registered_portrait_uses_native_color():
    pytest.importorskip("cv2", reason="Native video inputs require the raw extra")
    from gaussian_head_actor.raw.framing import registration_frame

    seq = Box()
    raw = np.full((960, 720, 3), 190, "u1")
    raw[455:515, 245:475] = [180, 32, 83]
    matte = registration_frame(raw)
    seq.image = lambda i: matte
    seq.observed = {"lip_xy": np.array([[[[300, 352], [420, 352]], [[300, 383], [420, 383]]]], "f")}
    roi = observation(seq, 0, raw, 2.0)
    x, y = roi["box"]
    h, w = roi["mask"].shape
    assert x == 272 and y == 461
    np.testing.assert_array_equal(np.rint(roi["goal"] * 255).astype("u1"), raw[y : y + h, x : x + w])
    assert roi["support"] == 1.0


def test_study_only_uses_a_declared_supplement(tmp_path):
    root = tmp_path / "sweeps"
    (root / "laugh").mkdir(parents=True)
    raw = root / "example.mp4"
    raw.write_bytes(b"Synthetic study binding fixture")
    rest = tmp_path / "rest.npz"
    np.savez(rest, dummy=[1])
    ctx = AssetContext(rest_mesh=rest)
    n = 17
    train = np.arange(n) < 14
    record = {"source": {"laugh": raw.name}, "sha256": {"laugh": digest(raw)}, "rest_sha256": digest(rest)}
    receipt = root / "inputs.json"
    receipt.write_text(json.dumps(record))
    reg = root / "laugh/registration.npz"
    table = {
        "f": np.arange(n),
        "yaw": np.linspace(-35.0, 35.0, n),
        "K": np.tile(np.eye(3), (n, 1, 1)),
        "W": np.tile(np.eye(4), (n, 1, 1)),
        "xy": np.zeros((n, 478, 2)),
        "train": train,
        "hold": ~train,
        "source_sha256": digest(raw),
        "rest_sha256": digest(rest),
    }
    np.savez(reg, **table)
    extra = studies(root, ctx)
    assert extra == {"laugh": raw, "registration": reg, "receipt": receipt}
    assert studies(None, ctx) == {}
    a = parser().parse_args(["--actor", "a", "--capture", "c", "--footage", "f", "--out", "o", "--evaluate"])
    stages = {task: argv for task, _, argv, _ in plan(a, extra)}
    assert "--evaluate" not in stages["prepare"] and "--evaluate" in stages["reserved"]
    assert stages["anatomy"][-1] == Path("o/work/study_geometry.npz")
    assert stages["response"][-1] == Path("o/work/study_aperture.npz")
    assert "study" not in [task for task, *_ in plan(a, {})]
    for name, value in [
        ("source_sha256", "0" * 64),
        ("rest_sha256", "0" * 64),
        ("hold", train),
        ("W", np.zeros_like(table["W"])),
        ("f", table["f"][::-1]),
        ("xy", table["xy"] * np.nan),
        ("yaw", np.zeros(n)),
    ]:
        np.savez(reg, **{**table, name: value})
        with pytest.raises(ValueError):
            exposures(digest(raw), rest, reg)
    raw.write_bytes(b"Unbound")
    with pytest.raises(ValueError, match="video changed"):
        studies(root, ctx)
    a.out = tmp_path
    with pytest.raises(ValueError, match="fresh"):
        run(a)


@pytest.mark.skipif(
    not shutil.which(os.environ.get("CXX", "g++")), reason="Optional C++17 reference compositor"
)
def test_cpu_optical_transmission_and_adjoint(tmp_path):
    engine = Optical(tmp_path)
    G = np.array(
        [
            [1.5, 1.5, 0.8, 0.0, 0.7, 8.0, 0.7, 0.3, 0.4, 0.5],
            [1.5, 1.5, 0.6, 0.0, 0.9, 4.0, 0.4, 0.7, 0.2, 0.6],
        ],
        "f",
    )
    bg = np.array([0.1, 0.12, 0.13], "f")
    rgb, parts, hits = engine.integrate(G, bg, (3, 3), [1, 0], 2, True)
    np.testing.assert_allclose(rgb[1, 1], 0.4 * G[1, 7:] + 0.6 * 0.7 * G[0, 7:] + 0.6 * 0.3 * bg, atol=2.0e-7)
    np.testing.assert_allclose(parts[1, 1, :, 0], [0.4, 0.42], atol=2.0e-7)
    derivative = np.arange(27, dtype="f").reshape(3, 3, 3) / 26.0
    grad = engine.backward(G, bg, hits, derivative)
    for index in (0, 1, 2, 3, 4, 6, 7, 8, 9):
        plus, minus = G.copy(), G.copy()
        plus[0, index] += 0.002
        minus[0, index] -= 0.002
        delta = engine.integrate(plus, bg, (3, 3))[0] - engine.integrate(minus, bg, (3, 3))[0]
        np.testing.assert_allclose(
            grad[0, index], np.sum(delta * derivative) / 0.004, atol=0.00013, rtol=0.001
        )
    row = {
        "G": G,
        "W": np.eye(4, dtype="f"),
        "K": np.eye(3, dtype="f"),
        "R": np.eye(3, dtype="f"),
        "box": np.zeros(2),
        "eps": 0.1,
        "contact": 0.5,
        "opening": 0.3,
        "index": np.array([0, 1], "i"),
        "tag": np.array([9, 10], "i"),
    }
    fit = np.zeros((2, 10), "f")
    fit[0, 0] = 0.5
    result = G.copy()
    engine.transform(row, fit, result, projection_args(row))
    np.testing.assert_allclose(result[0, 0], G[0, 0] + 0.5 / G[0, 5])
    with pytest.raises(ValueError):
        engine.transform({**row, "index": row["index"].astype("f")}, fit, result, projection_args(row))
    with pytest.raises(ValueError):
        engine.backward(G, bg, hits, derivative[:1])


def observations(enamel=True):
    x = np.arange(-26.0, 26.1, 0.5, dtype="f")
    z = 0.020 * x * x
    chart = np.stack([x, z, np.full_like(x, -0.85), z, np.full_like(x, 2.45)])
    rows = []
    Y, X = np.indices((154, 198), dtype="f")
    zoom = 1750.0
    lens = np.array([[zoom, 0.0, 99.0], [0.0, zoom, 70.0], [0.0, 0.0, 1.0]], "f")
    metric = np.zeros(31, "f")
    metric[21] = 23.0
    for angle in np.deg2rad(np.linspace(-34.0, 34.0, 13)):
        c, s = np.cos(angle), np.sin(angle)
        W = np.array([[c, 0.0, s, 0.0], [0.0, 1.0, 0.0, 0.0], [-s, 0.0, c, 480.0], [0.0, 0.0, 0.0, 1.0]], "f")
        u = (X + 0.5 - lens[0, 2]) / zoom
        v = (Y + 0.5 - lens[1, 2]) / zoom
        # Invert pinhole projection onto a quadratic test surface.
        x0 = u * 480.0 / c
        for _ in range(8):
            depth = 3.0 + 0.02 * x0 * x0
            x0 = (480.0 * u + (u * c - s) * depth) / (c + u * s)
        y0 = v * (480.0 - s * x0 + c * depth)
        roi = (abs(x0) < 23.0) & (y0 > -11.0) & (y0 < 16.0)
        mask = roi.astype("f")
        image = np.empty((*X.shape, 3), "f")
        image[:] = [0.25, 0.065, 0.04]
        board = (abs(x0) < 15.5) & (y0 > 9.12) & (y0 < 13.65) & enamel
        intensity = (0.71 - 0.15 * np.cos(x0 * np.pi / 5.0) ** 18 + 0.035 * np.cos(x0 * 3.2)).astype("f")
        image[board] = intensity[board, None] * np.array([1.0, 0.92, 0.83], "f")[None]
        # The opposite row must not be interpreted as the requested lower edge.
        image[(abs(x0) < 18.0) & (y0 < -2.0) & (y0 > -10.5)] = [0.81, 0.73, 0.68]
        rows.append(
            {
                "mask": mask,
                "goal": image,
                "W": W,
                "K": lens,
                "metric": metric,
                "R": np.eye(3, dtype="f"),
                "box": np.zeros(2, "i"),
                "scale": zoom / 480.0,
            }
        )
    return Box(
        row=rows.__getitem__,
        layout={"inc0": np.zeros(3, "f"), "chart": chart},
        receipt={"metric": np.broadcast_to(metric, (len(rows), len(metric)))},
        train_only=lambda: None,
    )


def test_rigid_alignment():
    pytest.importorskip("cv2")
    from gaussian_head_actor.volumetric.oral_field import alignment

    data = observations()
    before = data.row(0)["metric"].copy()
    recovered = alignment.recover(data)
    assert np.array_equal(data.row(0)["metric"], before)
    # Translation seeds the common registration. Sub-millimetre stereo then refines its local edge.
    i = int(np.argmin(np.abs(recovered["x"])))
    point = recovered["xyz"][0, i].copy()
    point[1] = recovered["margin"][i]
    np.testing.assert_allclose(point + recovered["registration_shift"], [0.0, 9.12, 3.0], atol=0.45)
    assert abs(float(recovered["central_x"])) < 0.7
    assert alignment.grade(recovered) > 0.45


def test_occluded_alignment():
    pytest.importorskip("cv2")
    from gaussian_head_actor.volumetric.oral_field import alignment

    with pytest.raises(ValueError, match="No held pose"):
        alignment.recover(observations(False))


def test_overlap_of_two_ambiguous_crowns():
    pytest.importorskip("cv2")
    from gaussian_head_actor.volumetric.oral_field import alignment

    x = np.linspace(-15.0, 15.0, 121)
    mask = np.zeros((30, len(x)), "f")
    mask[3:8, 8:62] = 1.0
    mask[3:8, 66:-8] = 1.0
    chart = {"x": x, "confidence_map": mask}
    assert alignment.disjoint(chart) == 0.0
    mask[15:20, 31:53] = 1.0
    assert alignment.disjoint(chart) > 5.0


def test_reselect_uses_training_only():
    pytest.importorskip("cv2")
    from gaussian_head_actor.volumetric.oral_field.anatomy import resolve_arch

    data = observations()
    layer = resolve_arch(data, np.arange(13), True, 0.295)
    assert "registration_shift" in layer

    # For malformed source caches the original error propagates.
    def corrupt():
        raise ValueError("rejected split")

    data.train_only = corrupt
    with pytest.raises(ValueError, match="rejected split"):
        resolve_arch(data, np.arange(13), True, 0.295)


def test_registered_raw_sequence_binds_contents_and_order(tmp_path):
    from gaussian_head_actor.volumetric.oral_field.sources import load_sources

    source = tmp_path / "raw.json"
    registry = tmp_path / "sources.json"
    seq = Box(paths=Box(training_frames=tmp_path / "training.npy"), split=Box(segments=[1, 2]), meas=[{}, {}])
    files = ["orbit_a", "orbit_b", "moving_a", "moving_b", "hold"]
    entries = []
    for i, k in enumerate(files):
        file = tmp_path / k
        file.write_bytes(bytes([i, 7, 42]))
        entries.append({"file": "original_" + k, "sha256": digest(file)})
    config = {"horizontal": files[0], "vertical": files[1], "dynamic_raw": files[2:4], "held_raw": [files[4]]}
    source.write_text(json.dumps(config), encoding="utf-8")
    registry.write_text(json.dumps(entries), encoding="utf-8")
    active, info = load_sources(source, seq)
    assert [f.name for f in active] == files[2:]
    assert all(r["registered"] for r in info)
    config["dynamic_raw"].reverse()
    source.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        load_sources(source, seq)
    registry.write_text(json.dumps(entries[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="count"):
        load_sources(source, seq)


def test_reserved_cache_entry_cannot_replace_training_ray(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    from gaussian_head_actor.volumetric.oral_field import photo

    monkeypatch.setattr(photo, "Optical", lambda folder: None)
    work = tmp_path / "work"
    work.mkdir()
    marker = work / "identity.json"
    marker.write_text("{}", encoding="utf-8")
    np.savez(work / "layout.npz", tag=np.array([9, 10]))
    for name, row, check in (("fit", 1, False), ("check", 3, True)):
        folder = work / name
        folder.mkdir()
        slot = folder / "v0000.npz"
        np.savez(slot, goal=np.array([row]))
        np.savez(
            folder / "complete.npz",
            count=1,
            check=check,
            stats=np.zeros((2, 2)),
            identity=digest(marker),
            rows=np.array([row]),
            sha256=np.array([digest(slot)]),
        )
    fit = photo.Data(tmp_path)
    held = photo.Data(tmp_path, True)
    assert int(fit.row(0)["goal"][0]) == 1
    assert int(held.row(0)["goal"][0]) == 3
    with pytest.raises(ValueError, match="Reserved"):
        held.train_only()
    shutil.copyfile(held.cache / "v0000.npz", fit.cache / "v0000.npz")
    with pytest.raises(ValueError, match="slot"):
        fit.row(0)
    shutil.copyfile(held.cache / "complete.npz", fit.cache / "complete.npz")
    with pytest.raises(ValueError, match="split"):
        photo.Data(tmp_path)
    marker.write_text('{"changed":true}', encoding="utf-8")
    with pytest.raises(ValueError, match="Stale"):
        photo.Data(tmp_path, True)
