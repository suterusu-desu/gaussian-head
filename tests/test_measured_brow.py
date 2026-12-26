# SPDX-License-Identifier: MIT
"""Synthetic CPU checks for the optional gaze-driven brow fit."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy import sparse

from gaussian_head_actor.volumetric.ocular.brow import (
    archive,
    fit,
    require_base,
    runtime,
    track,
)
from gaussian_head_actor.volumetric.ocular.brow.__main__ import write_actor


def example():
    return {
        "tx": [28.0, -17.0],
        "main": [-3.0, -4.0],
        "band": 4.0,
        "coord": [12.0, 21.0, 32.0, 43.0, 52.0],
        "target": [[-0.5] * 5, [-1.5] * 5],
        "coeff": np.zeros((242, 3), "f"),
        "cap": 0.70,
        "width": 0.08,
        "limit": 0.18,
    }


def test_archive_matches_exact_optics(tmp_path):
    optical = tmp_path / "ocular.npz"
    optical.write_bytes(b"calibrated")
    ctx = SimpleNamespace(calibration={"ocular": optical}, asset_root=tmp_path)
    path = tmp_path / "brow.npz"
    archive.save(path, ctx, example())
    assert archive.load(path, ctx)["target"].shape == (2, 5)
    old = {"calibration": {"ocular": "ocular.npz", "auxiliary": "original.npz"}}
    result = json.loads(write_actor(old, ctx, path).read_text())
    assert result["calibration"] == dict(old["calibration"], measured_brow="brow.npz")
    assert "measured_brow" not in old["calibration"]
    optical.write_bytes(b"other")
    with pytest.raises(ValueError, match="different ocular"):
        archive.load(path, ctx)


@pytest.mark.parametrize(
    "key,value",
    [
        ("tx", [5.0, -20.0]),
        ("target", [0.0, 0.0]),
        ("coord", [18.0, 16.0, 22.0, 32.0, 41.0]),
        ("cap", np.inf),
        ("width", 0.0),
        ("limit", 0.5),
        ("frame", 22.0),
    ],
)
def test_malformed_brow_fields(key, value):
    data = example()
    data[key] = value
    with pytest.raises(ValueError):
        archive.validate({k: np.asarray(v, "f") for k, v in data.items()})


def test_diagonal_is_symmetric_and_silent_at_rest():
    def weight(x, y):
        return runtime.activation(torch.tensor([x, y]), 4.0, 28.0, 17.0)

    for gx, gy in [(0.0, -30.0), (4.0, -20.0), (32.0, 0.0), (-30.0, 15.0)]:
        assert not weight(gx, gy).any()
    assert torch.equal(weight(28.0, -17.0), torch.tensor([1.0, 0.0]))
    assert torch.equal(weight(28.0, -17.0).flip(0), weight(-28.0, -17.0))
    assert 0.0 < weight(16.0, -8.0)[0] < 0.5


def test_independent_muscles_and_spatial_envelope():
    command = torch.tensor([1.0, 0.0])
    muscles = torch.zeros(2, 100)
    assert torch.equal(runtime.effort_weight(command, muscles), torch.tensor([0.0, 1.0]))
    muscles[1, 0] = 4.0
    assert not runtime.effort_weight(command, muscles).any()
    x = torch.tensor([[22.0, y, -81.0] for y in [-65.0, -45.0, -35.0, -34.0, -18.0, -4.0, 2.0]])
    assert torch.equal(runtime.envelope(x), torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]))
    basis = runtime.material_basis(np.array([[-24.0, -13.0, -82.0], [32.0, -13.0, -82.0]], "f")).toarray()
    np.testing.assert_allclose(basis.sum(1), 1.0, atol=1.0e-6)
    np.testing.assert_allclose(basis[0, :121], basis[1, 121:])
    assert not np.any(basis[1, :121]) and not np.any(basis[0, 121:])


def test_glabella_compensation_and_no_motion_history(monkeypatch):
    pytest.importorskip("cv2")
    # Six neutral and six raised exposures. A deliberately unavailable flow
    # observation should still leave the two independent landmark rows usable.
    count = 12
    shape = (count, 2, 5)
    valid = np.ones(count, bool)
    gaze = np.array([[0.0, 0.0]] * 6 + [[25.0, -19.0]] * 6, "f")
    study = SimpleNamespace(
        valid=valid,
        gaze=gaze,
        W=np.repeat(np.eye(4, dtype="f")[None], count, 0),
        K=np.repeat(np.eye(3, dtype="f")[None], count, 0),
        landmarks=None,
        rgb=[np.zeros((32, 32, 3), "u1")] * count,
    )
    stage = SimpleNamespace(net=SimpleNamespace(reflection=None), A=SimpleNamespace(r=SimpleNamespace(V_rest=None)))
    chart = torch.tensor([[-30.0, 0.0, 1.0], [30.0, 0.0, 1.0]])
    monkeypatch.setattr(track, "anchor", lambda *args: chart)

    def stations(c, q, l, ids):
        local = np.zeros((*shape, 2))
        local[6:, 0, :, 1] = -0.25
        local[6:, 1, :, 1] = -1.5
        pos = np.zeros((count, 2, 6, 2))
        pos[:, :, :5, 0] = np.array([[-11.0, -20.0, -30.0, -40.0, -50.0], [11.0, 20.0, 30.0, 40.0, 50.0]])
        return np.zeros((count, 2, 2)), np.zeros((count, 2, 6, 49, 2)), local, pos

    monkeypatch.setattr(track, "stations", stations)
    monkeypatch.setattr(track, "lk", lambda *args: np.full((2, 6, 5), [0.0, np.nan, 0.0, 0.0, 0.0]))
    rows = list(range(count))
    data, report = track.measure(stage, study, rows[:6], rows[6:])
    np.testing.assert_allclose(data["target"], [[-0.25] * 5, [-1.5] * 5])
    np.testing.assert_allclose(report["brow_flow_confidence"], 0.0)
    study.gaze[6:, 0] *= -1.0
    mirrored, _ = track.measure(stage, study, rows[:6], rows[6:])
    np.testing.assert_allclose(mirrored["target"], data["target"][::-1])
    study.valid[0] = False
    with pytest.raises(ValueError, match="qualified"):
        track.measure(stage, study, rows[:6], rows[6:])


def test_missing_base_and_robust_design():
    with pytest.raises(ValueError, match="chief-ray"):
        require_base(SimpleNamespace(net=SimpleNamespace()))
    groups = [(sparse.eye(3, format="csr"), np.eye(3, dtype="f") * 0.04, np.ones((3, 1), "f"))] * 6
    K, _, error = fit._estimate(groups)
    assert np.all(K.diagonal() > 0.0) and error < 0.01
    with pytest.raises(ValueError, match="Insufficient"):
        fit._estimate(groups[:5])
