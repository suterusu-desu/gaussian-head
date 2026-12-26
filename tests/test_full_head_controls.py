"""Synthetic full-sensor expression timing, split and control calibration tests."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw import pressure
from gaussian_head_actor.raw.control_evidence import ControlEvidence, full_head_evidence
from gaussian_head_actor.volumetric.train import calibrate_controls


def performance():
    """A repeated sequence with a deliberately different event order in each shot."""
    # Mouth opening, lip width, eye aperture, brow height, corner rise.
    poses = np.array(
        [
            [0.005, 0.53, 0.21, 0.19, 0.00],
            [0.005, 0.53, 0.01, 0.19, 0.00],
            [0.005, 0.53, 0.10, 0.19, 0.00],
            [0.005, 0.53, 0.14, 0.23, 0.00],
            [0.005, 0.53, 0.22, 0.27, 0.00],
            [0.005, 0.53, 0.07, 0.14, 0.00],
            [0.005, 0.53, 0.01, 0.14, 0.00],
            [0.005, 0.53, 0.30, 0.19, 0.00],
            [0.005, 0.73, 0.17, 0.19, 0.05],
            [0.095, 0.75, 0.17, 0.19, 0.05],
            [0.22, 0.79, 0.17, 0.19, 0.05],
            [0.11, 0.53, 0.21, 0.19, 0.00],
            [0.26, 0.53, 0.21, 0.19, 0.00],
            [0.005, 0.30, 0.21, 0.19, 0.00],
            [0.09, 0.30, 0.21, 0.19, 0.00],
            [0.19, 0.30, 0.21, 0.19, 0.00],
        ]
    )
    block = np.repeat(poses, 5, axis=0)
    size = len(block)
    n = 9 * size
    ranges = [(i, i + size) for i in range(0, n, size)]
    values = np.vstack([np.roll(block, k * 4, axis=0) for k in range(9)])
    xy = np.zeros((n, 478, 2), dtype="f")
    gap, width, lid, height, corners = values.T
    xy[:, [33, 133], 0] = -100
    xy[:, [263, 362], 0] = 100
    xy[:, [53, 52, 65, 55, 285, 295, 282, 283], 1] = -200 * height[:, None]
    xy[:, [145, 374], 1] = 100 * lid[:, None]
    xy[:, 13, 1] = 100 - 100 * gap
    xy[:, 14, 1] = 100 + 100 * gap
    xy[:, 61, 0] = -100 * width
    xy[:, 291, 0] = 100 * width
    xy[:, [61, 291], 1] = 100 - 200 * corners[:, None]
    xy[slice(*ranges[2]), 1, 0] = 27
    xy[slice(*ranges[3]), 1, 0] = -27
    xy += 350
    closed = np.repeat((lid < 0.02)[:, None], 2, axis=1)
    check = np.arange(n) % 19 == 17
    seq = SimpleNamespace(hints=xy, check=check, ranges=ranges, observed={"eye_closed": closed})

    def training(k):
        i = np.arange(*ranges[k - 1])
        return i[~check[i]]

    seq.training = training
    expr = np.zeros((n, 383), "f")
    expr[:, :3] = np.column_stack([lid, height, corners])
    expr[:, 200:202] = values[:, :2]
    gaze = np.zeros((n, 2), "f")
    seq.data = lambda _: (expr, gaze)
    seq.cameras = lambda _: (np.tile(np.eye(4), (n, 1, 1)), np.tile(np.eye(3), (n, 1, 1)))
    W, K = seq.cameras(None)
    return SimpleNamespace(sequence=seq, e=expr, g=gaze, W=W, K=K)


def test_full_head_selects_training_poses_by_anatomy():
    cap = performance()
    mask = cap.sequence.check
    cap.e[mask] = cap.g[mask] = cap.sequence.hints[mask] = np.nan
    ev = ControlEvidence(cap, {})
    assert ev.mean("lift")[1] > 0.24
    assert ev.mean("squeeze")[1] < 0.16
    assert ev.mean("blink")[0] < 0.03
    assert ev.mean("closed")[200] < 0.015
    assert ev.mean("teeth")[200] < ev.mean("laugh")[200]
    assert ev.mean("hold")[200] < ev.mean("deep")[200]
    assert ev.mean("jaw_mid")[200] < ev.mean("jaw_full")[200]
    assert ev.mean("smile_l", gaze=True).shape == (385,)
    assert ev.blink_at(0.55)[0] > ev.blink_at(0.81)[0]
    assert not mask[ev.rows].any()
    op, cl = ev.quiet_pairs()[0]
    assert len(np.unique(ev.take[np.r_[op, cl]])) == 1
    assert ev.open[op].all() and ev.shut[cl].all()
    assert np.all(np.diff(np.sort(ev.f[cl])) == 1)
    cap.sequence.training = lambda k: np.arange(*cap.sequence.ranges[k - 1])
    with pytest.raises(ValueError, match="split"):
        ControlEvidence(cap, {})


def test_full_head_supplement_uses_only_valid_training_rows(tmp_path, monkeypatch):
    from gaussian_head_actor.raw import supplement

    cap = performance()
    directory = tmp_path / "capture"
    directory.mkdir()
    cap.sequence.paths = SimpleNamespace(features_npz=directory / "features.npz")
    assert full_head_evidence(cap) is None
    (directory / "sources.json").write_text("[]")
    (directory / "full_head.json").write_text("[1]")
    with pytest.raises(ValueError, match="marker"):
        full_head_evidence(cap)
    (directory / "full_head.json").write_text("[]")
    (tmp_path / "raw.json").write_text(json.dumps({"supplement": "example"}))
    monkeypatch.setattr(supplement, "validate", lambda root: {"clips": [{"id": "slow"}]})
    out = tmp_path / "supplement" / "slow"
    out.mkdir(parents=True)
    n = 60
    train = np.arange(n) < 30
    hold = np.arange(n) >= 50
    expr = cap.e[:n].copy()
    expr[~train] = np.nan
    np.save(out / "raw.npy", np.zeros((n, 4, 4, 3), "u1"))
    values = {
        "xy": cap.sequence.hints[:n],
        "closed": cap.sequence.observed["eye_closed"][:n],
        "e": expr,
        "g": cap.g[:n],
        "W": cap.W[:n],
        "K": cap.K[:n],
        "train": train,
        "hold": hold,
        "f": np.arange(n),
        "valid": train | hold,
    }
    np.savez(out / "registration.npz", **values)
    ev = full_head_evidence(cap)
    np.testing.assert_array_equal(ev.f[ev.take == 5], np.flatnonzero(train))
    hold[12] = True
    np.savez(out / "registration.npz", **values)
    with pytest.raises(ValueError, match="split"):
        full_head_evidence(cap)


def test_measured_pressure_does_not_invent_unsupported_opposite_folds(monkeypatch):
    evidence = ControlEvidence(performance(), {})
    monkeypatch.setattr(pressure, "_pressure", lambda ev, rig, rows: np.full(len(rows), 15.0))
    commands = {"up": np.ones(383), "down": -np.ones(383)}
    bank, _, _ = pressure._measured_pressures(evidence, None, commands)
    assert isinstance(evidence.receipt["pressure_0"], list)
    assert np.any(bank.e[0, :100]) and not bank.e[:, 200:].any()
    np.testing.assert_array_equal(bank.e[1, :100], bank.e[0, :100])
    assert not bank.e[1, 100:].any()
    np.testing.assert_array_equal(bank.e[3, 100:200], np.ones(100))


def test_appearance_calibration_detects_full_head_without_legacy_timestamps(tmp_path, monkeypatch):
    cap = performance()
    root = tmp_path
    tmp_path = root / "capture"
    tmp_path.mkdir()
    cap.sequence.paths = SimpleNamespace(features_npz=tmp_path / "features.npz")
    (tmp_path / "full_head.json").write_text("[]")
    (tmp_path / "sources.json").write_text("[]")
    (tmp_path.parent / "raw.json").write_text("{}")
    cap.e[cap.sequence.check] = np.nan
    names = [f"channel_{i}" for i in range(68)]
    names[12:14] = ["eyes_closed_l", "eyes_closed_r"]
    groups = {k: np.ones(6, bool) for k in ("left_brow_region", "right_brow_region")}
    rig = SimpleNamespace(
        openxr_W=torch.zeros((68, 383)),
        openxr_names=names,
        mirror_np=np.arange(6),
        eye_rims=[(np.arange(3), np.arange(3, 6))],
        G=groups,
    )
    monkeypatch.setattr(calibrate_controls, "OfficialGNMRig", lambda ctx, device: rig)
    monkeypatch.setattr(calibrate_controls, "upper_basis", lambda r, source: torch.zeros((383, 6, 3)))
    ctx = SimpleNamespace(resolve_subject=lambda: None)
    target = calibrate_controls.calibrate_actor_controls(ctx, cap.sequence, "driver", tmp_path / "base")
    with np.load(target) as result:
        assert result["up"][1] > 0.06
        assert result["closed"][200] < 0.02
        assert result["teeth"][200] < result["laugh"][200]
        assert all(np.isfinite(v).all() for v in result.values() if v.dtype.kind == "f")


def test_full_head_playback_tracks_canthi_at_the_observed_scale(tmp_path):
    from gaussian_head_actor.raw.playback import _flow_window

    seq = performance().sequence
    seq.paths = SimpleNamespace(features_npz=tmp_path / "features.npz")
    seq.split = SimpleNamespace(segments=seq.ranges[:5])
    widths = np.full((len(seq.check), 2), 58.0)
    widths[slice(*seq.ranges[1])] = 130.0
    widths[seq.check] = np.nan
    seq.observed["eye_span"] = widths
    assert _flow_window(seq, 2) == 11
    (tmp_path / "full_head.json").write_text("[]")
    assert _flow_window(seq, 2) == 15
    assert _flow_window(seq, 5) == 9


def test_eyelid_donors_exclude_unilateral_and_downward_gaze():
    cap = performance()
    cap.g[10:12, 1] = 26
    cap.sequence.observed["eye_closed"][12:14, 0] = True
    ev = ControlEvidence(cap, {})
    ev.blink_at(0.53)
    used = ev.receipt["blink_0.530"]
    assert all(k != "take-1" or i not in (10, 11, 12, 13) for k, i in used)
    assert not ev.bilateral[(ev.take == 0) & np.isin(ev.rows, [10, 11, 12, 13])].any()
