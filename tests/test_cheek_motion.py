# SPDX-License-Identifier: MIT
"""CPU-only synthetic checks for the moving grin witness and projected cheek response."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw import cheek_motion as fold


def evidence():
    return SimpleNamespace(
        names=["take-1", "take-2"], f=np.arange(6), rows=np.arange(6),
        take=np.zeros(6, dtype=int), e=np.zeros((6, 383), "f"), g=np.zeros((6, 2), "f"),
        gap=np.full(6, .17), width=np.full(6, .75), turn=np.zeros(6),
        eye=np.full(6, .17), open=np.ones(6, dtype=bool), rise=np.zeros(6), lift=np.zeros(6),
    )


def test_moving_grin_excludes_closed_eyes_extreme_angles_and_holds():
    e = evidence()
    e.open[2] = False
    e.turn[3] = .5
    e.width[4] = .45
    e.eye[5] = .04
    e.e[:2, 8] = 2
    e.e[2:, 8] = 1.e5
    seq = SimpleNamespace(check=np.array([False, False, True, True, True, True]))
    p, rows = fold._active_grin(e, seq)
    assert rows == [["take-1", 0], ["take-1", 1]]
    assert p[8] == pytest.approx(2.)
    seq.check[1] = True
    with pytest.raises(ValueError, match="Held"):
        fold._active_grin(e, seq)
    e.open[1] = False
    with pytest.raises(ValueError, match="Insufficient"):
        fold._active_grin(e, seq)


def test_pressure_uses_lower_lid_and_leaves_brow_and_upper_rim():
    n = 10
    b = torch.zeros((383, n, 3))
    b[1, 1, 1] = 1.0
    b[2, :2, 1] = 1.0
    b[3, 3, 1] = 1.0
    rig = SimpleNamespace(V_rest_np=np.zeros((n, 3)), B_exp=b.flatten(1))
    regions = {k: np.array([8]) for k in ("eye", "lid", "upper", "bridge", "malar", "cheek")}
    regions.update(high=np.array([0]), low=np.array([1]), brow=np.array([3]), rest=np.arange(n))
    base = np.zeros(200, "f")
    active = np.zeros(385, "f")
    active[[1, 2, 3]] = -1.
    actual = fold._pressure(rig, regions, base, active)
    assert actual[1] < -1.6
    assert abs(actual[2]) < .01
    assert abs(actual[3]) < .01
    assert np.max(np.abs(actual)) < 3.5
    regions["low"] = np.array([], dtype=int)
    with pytest.raises(ValueError, match="Missing"):
        fold._pressure(rig, regions, base, active)


def test_projection_keeps_the_measured_mouth_tangent_fixed_without_freezing_cheek():
    axis = np.linspace(0., 1., 81)
    target = np.tile([1., 0., 1., 0.], (len(axis), 1))
    lock = np.diag([1., 1., 1., .5])
    jac = np.array([[1., -1., 0., 0.], [2., -2., 0., 0.], [0., 0., 0., 1.]])
    delta = fold._curl(target, np.zeros_like(target), axis, np.eye(4), lock, tangent=jac)
    np.testing.assert_allclose(delta @ jac.T, 0., atol=1.e-11)
    assert delta[-1, 2] > .45
    assert delta[-1, 0] > .20
    prior = np.zeros_like(target)
    prior[30, 0] = 3.48
    no_clip = fold._curl(target, prior, axis, np.eye(4), lock, tangent=jac)
    np.testing.assert_allclose(no_clip[:, :2], 0., atol=1.e-11)
    assert no_clip[-1, 2] > .45


def test_phased_grin_uses_measured_openings_for_effort(monkeypatch):
    poses = np.eye(8, 385, dtype="f")
    active = np.eye(9, 385, dtype="f")[-1]
    base = np.zeros(200, "f")
    monkeypatch.setattr(fold, "_aperture", lambda n, p: np.array([11., 15., 21.]))
    result, pressure, held, finish, laugh = fold._phased(None, poses, active, base)
    assert (held, finish, laugh) == (11., 15., 21.)
    np.testing.assert_array_equal(result[3:], poses[3:])
    np.testing.assert_array_equal(result[0], poses[0])
    np.testing.assert_allclose(result[2], .6 * poses[1] + .4 * active)
    np.testing.assert_allclose(pressure, .4 * active[:200])
    np.testing.assert_array_equal(poses, np.eye(8, 385, dtype="f"))
    np.testing.assert_array_equal(base, 0.)
    for order in ([11., 8., 21.], [11., 22., 21.], [11., 11., 11.]):
        monkeypatch.setattr(fold, "_aperture", lambda n, p, row=order: np.array(row))
        with pytest.raises(ValueError, match="Moving grin"):
            fold._phased(None, poses, active, base)



def test_cheek_surface_protects_tongue_neutral_and_quiet_smiles(monkeypatch):
    monkeypatch.setattr(fold, "_controller", lambda d: lambda **q: (np.zeros(383, "f"),))
    monkeypatch.setattr(fold, "_aperture", lambda n, p: np.r_[1., 10., 22., np.linspace(1., 25., 81)])
    monkeypatch.setattr(fold, "_metric", lambda *a: np.eye(150))
    monkeypatch.setattr(fold, "_mouth_tangent", lambda n, p: np.eye(1, 150))
    axis = np.linspace(0, 1, 81)
    d = {
        "jaw_knots": axis, "smile_knots": axis, "jaw_surface": np.zeros((81, 81, 182), "f"),
        "canthus_poses": np.zeros((8, 385), "f"),
    }
    d["canthus_poses"][[0, 2, 3], 201] = [.20, .56, .81]
    net = SimpleNamespace(A=SimpleNamespace(r=None))
    surface = fold._cheek_surface(net, d, {}, 11., 16.)
    np.testing.assert_array_equal(surface[0], 0.)
    np.testing.assert_array_equal(surface[:, 0], 0.)
    np.testing.assert_array_equal(surface[:, :, 150:], 0.)
    assert surface[-1, -1, 1] > .25
    assert abs(surface[24, -1, 1]) < .001
    np.testing.assert_array_equal(d["jaw_surface"], 0.)
    monkeypatch.setattr(fold, "_aperture", lambda net, poses: np.zeros(len(poses)))
    with pytest.raises(ValueError, match="ordered"):
        fold._cheek_surface(net, d, {}, 11., 16.)


def test_mouth_tangent_uses_actual_articulation_under_no_grad(monkeypatch):
    monkeypatch.setattr(fold, "body", lambda n, p: 3 * p[:, 200:210] ** 2)
    monkeypatch.setattr(fold, "measure", lambda n, v: v)
    with torch.no_grad():
        jac = fold._mouth_tangent(None, np.ones((2, 383), "f"))
    np.testing.assert_allclose(jac, np.eye(150)[[0, 0, 2, 2, 3, 3, 4, 4, 5, 5]] * 6)


def test_fit_rejects_stacked_missing_or_irregular_controls(monkeypatch):
    a = {}
    for bad in (False, 1.0, "false", [True], None):
        with pytest.raises(ValueError, match="aligned"):
            fold.fit_cheek(None, None, {"canthus_aligned": bad}, evidence())
    a["canthus_aligned"] = np.bool_(True)
    with pytest.raises(ValueError, match="canthus_poses"):
        fold.fit_cheek(None, None, a, evidence())
    a.update(canthus_poses=np.zeros((8, 385)), smile_pressure=np.zeros(200),
             jaw_knots=np.linspace(0., 1., 81), smile_knots=np.zeros(81), jaw_surface=np.zeros((81, 81, 182), "f"))
    with pytest.raises(ValueError, match="smile_knots"):
        fold.fit_cheek(None, None, a, evidence())
    a["smile_knots"] = a["jaw_knots"].copy()
    with pytest.raises(ValueError, match="evidence"):
        fold.fit_cheek(None, None, a, None)

    monkeypatch.setattr(fold, "witnesses", lambda *args, **kwargs: {"canthus_poses": np.ones((8, 385))})
    with pytest.raises(ValueError, match="registered training donors"):
        fold.fit_cheek(None, None, a, evidence())


def test_projection_outside_physical_interval_reselects_only_valid_training_grins(monkeypatch):
    e = evidence()
    e.e[:, 2] = [1., 2., 4., 6., 14., 18.]
    seq = SimpleNamespace(check=np.zeros(6, dtype=bool))
    monkeypatch.setattr(fold, "_aperture", lambda net, poses: poses[:, 2])
    pose, rows = fold._active_grin(e, seq, bounds=(11., 21.))
    assert rows == [["take-1", 4], ["take-1", 5]]
    assert pose[2] == pytest.approx(16.)
    e.eye[4] = .01
    with pytest.raises(ValueError, match="No training grin"):
        fold._active_grin(e, seq, bounds=(11., 21.))


def test_final_geometry_rejects_off_target_lips_and_keeps_source_bank_unchanged(monkeypatch):
    e = evidence()
    e.e[:, 2] = 15.
    cap = SimpleNamespace(sequence=SimpleNamespace(check=np.zeros(6, dtype=bool)))
    net = SimpleNamespace(A=SimpleNamespace(r=None))
    poses = np.zeros((8, 385), "f")
    poses[[1, 3], 2] = [11., 21.]
    a = {"canthus_poses": poses.copy(), "canthus_aligned": np.bool_(True), "smile_pressure": np.zeros(200, "f"),
             "jaw_knots": np.linspace(0., 1., 81), "smile_knots": np.linspace(0., 1., 81),
             "jaw_surface": np.zeros((81, 81, 182), "f")}
    monkeypatch.setattr(fold, "witnesses", lambda source, evidence: {"canthus_poses": poses})
    monkeypatch.setattr(fold, "_aperture", lambda n, p: p[:, 2])
    monkeypatch.setattr(fold, "_regions", lambda rig: None)
    monkeypatch.setattr(fold, "_pressure", lambda r, b, base, lid: lid)
    monkeypatch.setattr(fold, "_cheek_surface", lambda n, data, *args: data["jaw_surface"].copy())
    amount = .16

    def measured(n, data):
        return np.array([[0., 0., 0. if data["canthus_aligned"] else amount]])

    monkeypatch.setattr(fold, "_drive_landmarks", measured)
    changes, receipt = fold.fit_cheek(net, cap, a, e)
    assert set(changes) == {"canthus_poses", "canthus_aligned", "smile_pressure", "jaw_surface"}
    assert not changes["canthus_aligned"] and a["canthus_aligned"]
    assert receipt["peak_aperture_change_mm"] == pytest.approx(.16)
    np.testing.assert_array_equal(a["canthus_poses"], poses)
    amount = .7
    with pytest.raises(ValueError, match="wet lip aperture"):
        fold.fit_cheek(net, cap, a, e)
