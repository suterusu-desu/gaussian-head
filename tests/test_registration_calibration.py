"""Synthetic contracts for the neutral-relative registration and temporal calibration."""

from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_head_actor.volumetric.train.registration_calibration import (
    calibrated_seeds, centered_expressions, estimate_correction, merge_registration,
)


def test_subject_driver_keeps_the_same_basis_through_lid_contact():
    seq = SimpleNamespace(ranges=((0, 6), (6, 8)))
    track = np.full((8, 383), 1.15, dtype="f")
    track[2:4, :2] += 0.7
    track[:, 271] = np.arange(8) * 0.13
    flags = np.array([False, False, True, True, False, False, True, True])
    result, rows = calibrated_seeds(seq, track, flags, metric=True)
    np.testing.assert_array_equal(result, track)
    np.testing.assert_array_equal(rows, [2, 3, 6, 7])
    assert not np.shares_memory(result, track)
    with pytest.raises(ValueError, match="contact map"):
        calibrated_seeds(seq, track, None, metric=True)
    with pytest.raises(ValueError, match="finite metric"):
        calibrated_seeds(seq, track[:, :-1], flags, metric=True)
    track[0, 80] = np.nan
    with pytest.raises(ValueError, match="finite metric"):
        calibrated_seeds(seq, track, flags, metric=True)


def test_a_driver_from_before_the_resting_correction_is_refused(tmp_path):
    from gaussian_head_actor.volumetric.train.registration_calibration import (
        calibrated_registration,
    )

    cap = SimpleNamespace(sequence=None, driver=tmp_path / "driver.npz", prediction_seeds=lambda _: (None, None))
    np.savez(cap.driver, measured_margins=np.zeros(8, bool))
    with pytest.raises(ValueError, match="no resting correction"):
        calibrated_registration(None, cap, None, None, (), tmp_path)


def test_temporal_solve_leaves_a_resting_face_at_its_measured_neutral(tmp_path, monkeypatch):
    """The detector sees the chin 4 mm lower than the mesh. That must not open the jaw."""
    torch = pytest.importorskip("torch")
    from collections import defaultdict

    from gaussian_head_actor.volumetric.train import register

    rng = np.random.default_rng(3)
    rest = rng.uniform((-60, -60, -80), (60, 100, -40), (17821, 3)).astype("f")
    basis = np.zeros((383, 17821, 3), "f")
    basis[200, :, 1] = rest[:, 1] > 50
    groups = defaultdict(lambda: np.zeros(17821, bool), skin_exterior=np.ones(17821, bool))
    rims = np.arange(800, 876).reshape(2, 2, 19)
    rig = SimpleNamespace(V_rest_np=rest, V_rest=torch.tensor(rest), B_exp=None, G=groups, eye_rims=rims,
                          sticky_up=torch.arange(900, 995), sticky_lo=torch.arange(1000, 1095),
                          J_rest=torch.zeros(4, 3))
    monkeypatch.setattr(register, "OfficialGNMRig", lambda ctx, device: rig)
    monkeypatch.setattr(register, "upper_basis", lambda r, path: torch.tensor(basis).reshape(383, -1))
    n, segments = 24, ((0, 12), (12, 24))
    W, K = np.tile(np.eye(4), (n, 1, 1)), np.tile([[1500.0, 0, 360], [0, 1500, 360], [0, 0, 1]], (n, 1, 1))
    W[:, 2, 3] = 900
    seen = rest[:729] + 4 * basis[200, :729]
    uv = (seen + [0, 0, 900]) @ K[0].T
    zeros = {"eye_xy": (2, 2, 19, 2), "eye_conf": (2,), "eye_closed": (2,), "iris_xy": (2, 2), "iris_conf": (2,),
             "lip_xy": (2, 19, 2), "lip_conf": (), "lip_closed": ()}
    observed = {k: np.zeros((n, *shape), bool if "closed" in k else "f") for k, shape in zeros.items()}
    observed["eye_xy"][..., 0] = observed["lip_xy"][..., 0] = np.arange(19)
    iris = (rest[[17689, 17303]] + [0, 0, 900]) @ K[0].T
    observed["iris_xy"][:], observed["iris_conf"][:] = iris[:, :2] / iris[:, 2:], 1.0
    seq = SimpleNamespace(pts=np.arange(729), observed=observed, kpi=K, wpi=W, ranges=segments, dyn_size=n,
                          split=SimpleNamespace(segments=segments), raw={"e": np.zeros((n, 383), "f")},
                          xy=np.tile(uv[:, :2] / uv[:, 2:], (n, 1, 1)).astype("f"), sigma=np.ones((n, 729), "f"),
                          check=np.zeros(n, bool), portraits={}, kind=np.zeros(n, int))
    np.savez(tmp_path / "driver.npz", e=np.zeros((n, 383), "f"), W=W)
    flow = np.zeros((n, 180, 180, 3), "f2")
    np.save(tmp_path / "flow.npy", flow)
    flow[..., 2] = 1  # nothing moves in time
    np.save(tmp_path / "timing.npy", flow)
    ctx = SimpleNamespace(resolve_subject=lambda: None)

    def jaw():
        path = register.register_temporal_tracks(
            ctx, seq, tmp_path / "driver.npz", tmp_path / "flow.npy", tmp_path / "timing.npy",
            np.zeros((n, 383), "f"), np.zeros((n, 2), "f"), tmp_path / "out", steps=80, device="cpu")
        with np.load(path) as track:
            return abs(track["e"][:, 200]).max()

    assert jaw() < 0.1
    offsets = register.landmark_offsets
    monkeypatch.setattr(register, "landmark_offsets", lambda *a, **k: 0 * offsets(*a, **k))
    assert jaw() > 1.0


def test_identity_offset_cancels_per_take_without_suppressing_mouth_motion():
    sequence = SimpleNamespace(
        dyn_size=12,
        split=SimpleNamespace(segments=((0, 6), (6, 12))),
        raw={"e": np.zeros((12, 383), dtype="f")},
        ranges=((0, 6), (6, 12), (12, 14)),
        fits=[None, {"u": np.ones(385)}],
    )
    fitted = np.full((14, 383), 1.3, dtype="f")
    fitted[6:12] -= 2
    fitted[[5, 11], 234] += 1
    before = fitted.copy()
    result = centered_expressions(sequence, fitted)
    np.testing.assert_allclose(result[[0, 6], :350], 0, atol=1e-6)
    np.testing.assert_allclose(result[[5, 11], 234], 0.48, atol=1e-6)
    np.testing.assert_array_equal(result[:6, 350:], 0)
    np.testing.assert_array_equal(result[6:, 350:], fitted[6:, 350:])
    np.testing.assert_array_equal(result[12:, :350], 1)
    np.testing.assert_array_equal(fitted, before)
    ordinary, no_marks = calibrated_seeds(sequence, fitted, None)
    np.testing.assert_array_equal(ordinary, result)
    assert no_marks is None
    mask = np.zeros(len(fitted), bool)
    mask[[5, 12, 13]] = True
    calibrated, ids = calibrated_seeds(sequence, fitted, mask)
    np.testing.assert_array_equal(ids, [5, 12, 13])
    np.testing.assert_array_equal(calibrated[5, :200], fitted[5, :200])
    np.testing.assert_array_equal(calibrated[5, 200:], result[5, 200:])
    np.testing.assert_array_equal(calibrated[~mask], result[~mask])
    np.testing.assert_array_equal(calibrated[12:], fitted[12:])
    with pytest.raises(ValueError, match="boolean contact"):
        calibrated_seeds(sequence, fitted, ids)


def test_sensor_support_excludes_padded_columns_for_held_only():
    torch = pytest.importorskip("torch")
    from gaussian_head_actor.volumetric.train.register import sensor_support

    seq = SimpleNamespace(portraits={1: None, 3: None}, kind=np.array([0, 1, 2, 3]))
    uv = torch.tensor([[60, 42], [94, 57], [600, 55], [670, 33], [360, 9.0]]).expand(4, -1, -1)
    mask = sensor_support(seq, uv)
    assert mask[[0, 2]].all()
    assert mask[1].tolist() == [False, True, True, False, True]
    assert sensor_support(seq, uv, border=10)[3].tolist() == [False, False, True, False, False]


def test_correction_ignores_excluded_targets_and_keeps_source_events():
    x = np.zeros((10, 2))
    valid = np.arange(10) % 2 == 0
    delta = np.full((10, 2), 2.0)
    delta[~valid] = 1e6
    np.testing.assert_allclose(estimate_correction(delta, x, valid, 1, 2), 2)
    with pytest.raises(ValueError, match="calibration frame"):
        estimate_correction(delta, x, ~np.ones_like(valid), 1, 2)

    seq = SimpleNamespace(ranges=((0, 5), (5, 10)), check=~valid,
                          split=SimpleNamespace(segments=((0, 5), (5, 10))))
    ref = dict(e=np.zeros((10, 383)), g=np.zeros((10, 2)), W=np.tile(np.eye(4), (10, 1, 1)),
               K=np.tile(np.eye(3), (10, 1, 1)))
    ref["g"][3, 0] = 20
    photo = {k: v.copy() for k, v in ref.items()}
    photo["e"][:5, :200] += .4
    photo["e"][~valid] = 8
    photo["W"][:5, 0, 3] += 2
    calibrated = merge_registration(seq, photo, ref)
    np.testing.assert_allclose(calibrated["e"][:5, :200], .4)
    np.testing.assert_allclose(calibrated["e"][5:], 0)
    np.testing.assert_allclose(calibrated["g"], ref["g"])
    np.testing.assert_allclose(calibrated["W"][:5, 0, 3], 2)
    np.testing.assert_allclose(calibrated["W"][5:], ref["W"][5:])
