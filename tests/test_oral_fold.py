# SPDX-License-Identifier: MIT
"""Synthetic CPU checks for an optional upper fold after the opposed solve."""

from types import SimpleNamespace as Box

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.measured_oral.fold import verify, verify_triangles
from gaussian_head_actor.raw.measured_oral.fold_fit import direction, neighbors
from gaussian_head_actor.volumetric.oral_field import fold, runtime
from gaussian_head_actor.volumetric.oral_field.sources import digest


def mouth(scale=1.0):
    up = np.arange(95).reshape(5, 19)
    lo = up + 95
    rest = np.zeros((195, 3), "f")
    rest[up, 0] = np.linspace(-15, 15, 19)
    rest[up, 1] = np.array([-3.6, -1, 0, 0, 0.8])[:, None]
    rest[lo, 0] = rest[up, 0]
    rest[lo, 1] = 0.4
    basis = np.zeros((383, len(rest), 3), "f")
    basis[200, :, 1] = -1
    basis[200, up, 1] = np.array([-0.45, -0.75, -1, -0.94, -0.76])[:, None]
    protected = ["teeth", "lower_teeth_and_gums", "upper_teeth_and_gums", "tongue", "lower_lip"]
    rig = Box(
        V_rest_np=rest * scale,
        F_np=np.array([[0, 1, 19]]),
        B_exp_np=basis * scale,
        sticky_up=torch.as_tensor(up.ravel()),
        sticky_lo=torch.as_tensor(lo.ravel()),
        G={name: np.arange(len(rest)) == i for i, name in enumerate(protected, 190)},
    )
    rig.V_rest = torch.from_numpy(rig.V_rest_np)
    pose = rest.copy()
    pose[up, 1] = np.array([-5, -3, -2, -1, -0.2])[:, None]
    pose[up[:, 6:13], 1] = np.array([-6.2, -3, -2.1, -1, -0.2])[:, None]
    pose[lo, 1] = 15
    profile = np.zeros((2, 129, 4), "f")
    profile[0, :, 0] = -8 * scale
    profile[0, :, 3] = 1
    return rig, profile, np.zeros(3, "f"), np.eye(1, 150, dtype="f")[0], torch.from_numpy(pose * scale)


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
def test_lift_scales_with_the_mouth_and_never_moves_protected_sites(scale):
    rig, profile, origin, mode, pose = mouth(scale)
    guard = fold.Fold(rig, profile, origin, mode)
    assert torch.equal(guard.apply(rig.V_rest), rig.V_rest)
    before = pose.clone()
    released = guard.apply(pose)
    assert float(guard.lift(pose)) == pytest.approx(scale * (4.1 - 1.8) / 0.55)
    assert torch.equal(released[95:], pose[95:])
    assert torch.equal(pose, before)
    assert guard.lift(released) == 0
    material = Box(geometry=lambda e, g, w: pose)
    fold.bind(material, guard)
    assert torch.equal(material.geometry(None, None), released)


def test_no_lift_when_closed_rounded_compliant_or_insufficiently_exposed():
    rig, profile, origin, mode, pose = mouth()
    guard = fold.Fold(rig, profile, origin, mode)
    poses = pose.repeat(5, 1, 1)
    up = guard.upper[:, 6:13]
    poses[0, guard.lower, 1] = 2
    poses[1, up[4], 1] += 1
    poses[2, up[0], 1] += 2
    poses[3, up, 1] += 2.1
    lift = guard.lift(poses)
    assert torch.equal(lift[:4], torch.zeros(4))
    assert lift[-1] > 0


def test_partial_release_counts_the_same_deformation_once():
    upper = torch.full((5, 19), -2.5)
    lower = torch.full((7,), 14.0)
    upper[0] -= 2.7
    upper[0, 6:13] -= 0.6
    upper[4] += 0.85
    # 3.3 / 4.0 front roll and 0.25 / 0.5 reserve both produce half
    # response. A product would cause a spurious quarter-lift at release.
    limits = torch.tensor([0.0, 8.0, 0.5, 4.0, 0.5])
    lift = fold.response(upper, lower, *limits.unbind())
    assert float(lift) == pytest.approx(1.3, abs=1.0e-5)
    upper[0, 6:13] += 0.6
    assert fold.response(upper, lower, *limits.unbind()) == 0


def test_fold_requires_consistent_central_crowns_and_resolved_direction():
    rig, profile, origin, mode, _ = mouth()
    with pytest.raises(ValueError, match="unit"):
        fold.Fold(rig, profile, origin, mode * 3)
    with pytest.raises(ValueError, match="Degenerate"):
        fold.Fold(rig, profile, origin, np.roll(mode, 1))
    profile[0, 58:71, 3] = 0
    with pytest.raises(ValueError, match="coverage"):
        fold.Fold(rig, profile, origin, mode)


def test_archive_is_tied_to_the_untouched_opposed_package_and_rig(tmp_path):
    rig, profile, origin, mode, _ = mouth()
    archive = tmp_path / "fold.npz"
    oral = tmp_path / "rigid.npz"
    np.savez(oral, version=3, profile=profile, origin=origin)
    before = digest(oral)
    np.savez(archive, version=1, oral=before, rig=fold.rig_signature(rig), mode=mode)
    assert isinstance(fold.load(rig, archive, oral), fold.Fold)
    assert digest(oral) == before
    rig.B_exp_np[201, 0, 0] += 0.1
    with pytest.raises(ValueError, match="match"):
        fold.load(rig, archive, oral)
    rig.B_exp_np[201, 0, 0] = 0
    np.savez(oral, version=2, profile=profile, origin=origin)
    with pytest.raises(ValueError, match="match"):
        fold.load(rig, archive, oral)
    np.savez(archive, version=1, oral=digest(oral), rig=fold.rig_signature(rig), mode=mode)
    with pytest.raises(ValueError, match="opposed"):
        fold.load(rig, archive, oral)


def test_ordinary_opposed_actor_retains_its_original_behavior(monkeypatch):
    ctx = Box(calibration={"oral_field": "original"}, resolve_calibration=lambda k: ctx.calibration[k])
    stage = Box(ctx=ctx)
    monkeypatch.setattr(runtime, "install", lambda stage, field: (stage, field))
    assert runtime.configure(stage) == (stage, "original")
    ctx.calibration = {"oral_fold": "orphan"}
    with pytest.raises(ValueError, match="opposed"):
        runtime.configure(stage)


def test_all_training_triggers_require_source_evidence_and_check_poses_are_untouched():
    rig, profile, origin, mode, pose = mouth()
    rig.B_exp_np[0] = pose.numpy() - rig.V_rest_np
    guard = fold.Fold(rig, profile, origin, mode)
    driver = np.zeros((8, 383), "f")
    driver[:, 0] = 1
    driver[2] = np.nan
    seq = Box(dyn_size=7, check=np.arange(8) == 2)
    cap = Box(e=driver, sequence=seq)
    basis = torch.from_numpy(rig.B_exp_np)
    rows = np.array([0, 1, 3, 4, 5, 6])
    report = verify(rig, cap, basis, guard, rows)
    assert report["active_training_rows"] == rows.tolist()
    assert np.isnan(driver[2]).all()
    with pytest.raises(ValueError, match="evidence"):
        verify(rig, cap, basis, guard, rows[:-1])


def test_temporal_terms_never_bridge_check_rows_shot_boundaries_or_gaps():
    take = np.repeat([1, 2], 10)
    frame = np.tile(np.arange(10), 2)
    frame[16:] += 2
    seq = Box(
        dyn_size=20,
        check=np.arange(20) == 6,
        meas=[{"take": take, "frame": frame}],
        glr={"dyn_ok": np.arange(20) != 12},
    )
    selected = np.array([4, 5, 7, 9, 10, 14, 15, 16])
    sub, active, pair, triples = neighbors(seq, selected)
    assert np.array_equal(sub[active], selected)
    assert not np.isin([6, 12], sub).any()
    assert np.array_equal(take[sub[pair]], take[sub[pair + 1]])
    assert (frame[sub[pair + 1]] - frame[sub[pair]] == 1).all()
    assert (frame[sub[triples + 2]] - frame[sub[triples]] == 2).all()
    with pytest.raises(ValueError, match="training"):
        neighbors(seq, np.arange(7))
    with pytest.raises(ValueError, match="detections"):
        neighbors(seq, np.arange(10, 16))


def test_reject_conflicting_fold_directions_or_damaged_triangles():
    rows = np.zeros((10, 150), "f")
    rows[:, 3] = -2
    mode, confidence = direction(rows)
    assert mode[3] == pytest.approx(1)
    assert confidence == pytest.approx(1)
    rows[5:, 3:5] = [0, 2]
    with pytest.raises(ValueError, match="disagree"):
        direction(rows)
    triangle = np.array([[[0, 0, 0], [0, 1, 0], [1, 0, 0]]], "f")
    assert verify_triangles(triangle, triangle + 5) == [1, 1]
    with pytest.raises(ValueError, match="invert"):
        verify_triangles(triangle, triangle[:, ::-1])
    with pytest.raises(ValueError, match="distortion"):
        verify_triangles(triangle, triangle * 2)
