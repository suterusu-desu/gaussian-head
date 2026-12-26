"""Native camera and held-image isolation checks without subject assets."""
import numpy as np
import pytest

from gaussian_head_actor.raw.sweep_fit import admitted, angles, project, solve, withheld
from gaussian_head_actor.raw.sweeps import clearance


def test_supplementary_tracking_must_finish_before_being_used(tmp_path):
    from gaussian_head_actor.raw.sweeps import check_predictions

    joy = tmp_path / "joy"
    joy.mkdir()
    np.savez(joy / "glr.npz", preset="vit_large", refinement_steps=1)
    with pytest.raises(FileNotFoundError):
        check_predictions(joy)
    for keys in ([0, 239], [0, 130, 131, 238], [0, 130, 131, 239]):
        np.savez(joy / "gmr.npz", keyframes=keys, gmr=np.zeros((len(keys), 383)), K=np.eye(3))
        if len(keys) < 4 or keys[-1] != 239:
            with pytest.raises(ValueError, match="GMR"):
                check_predictions(joy)
        else:
            check_predictions(joy)


def test_laugh_key_selection_and_fitting_share_a_reserve(tmp_path):
    import json

    from gaussian_head_actor.raw.joy.observations import boundary
    from gaussian_head_actor.raw.sweeps import FRAMES, JOY_STOP, declare_joy_split

    src = {"source": {"joy": "studio.mp4"}, "sha256": {"joy": "ab" * 32}}
    declare_joy_split(tmp_path, src)
    assert boundary(tmp_path, FRAMES, None) == JOY_STOP
    assert FRAMES - JOY_STOP == 109
    with pytest.raises(ValueError, match="reserve"):
        boundary(tmp_path, FRAMES, JOY_STOP + 1)
    scope = tmp_path / "scope.json"
    doc = json.loads(scope.read_text())
    doc["partition"] = "0..135 development, 136..239 reserve"
    scope.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="reserve"):
        declare_joy_split(tmp_path, src)


def test_study_bounds_include_thin_hair_crossing_an_edge():
    frame = np.full((960, 720, 3), 196, dtype=np.uint8)
    frame[90:840, 50:650] = [155, 122, 106]
    assert clearance(frame) == (50, 90, 70, 120)
    frame[420, 649:] = 178
    assert clearance(frame)[2] == 0


def test_admission_excludes_both_signs_and_return_segment():
    a = np.array([0, 8, 12, 16, 20, 24, 28, 31, 38, 43, 48, 52])
    angle = np.tile(np.r_[a, -a], 10)
    margins = np.full((240, 4), 22)
    margins[0, 2] = 0
    for role in ("high", "temple", "laugh"):
        training = admitted(angle, margins, role)
        assert not training[withheld(angle)].any()
        assert training[6] and training[18]
        assert not training[0]
        assert training[180:].any() == (role != "laugh")


def test_held_expression_priors_and_repeated_laugh_do_not_reach_the_fit():
    pytest.importorskip("cv2")
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(2612)
    n = 240
    X = rng.uniform([-35, -24, -92], [37, 84, -48], size=(96, 3))
    M = np.tile(np.eye(4), (n, 1, 1))
    M[:, :3, :3] = Rotation.from_euler("y", np.linspace(-52, 52, n)[:, None], degrees=True).as_matrix()
    M[:, :3, 3] = [0, 0, 1600] - M[:, :3, :3] @ np.array([5, 30, 0])
    K = np.tile(np.array([[3200, 0, 360], [0, 3200, 480], [0, 0, 1.0]]), (n, 1, 1))
    basis = np.zeros((383, len(X), 3))
    basis[0, 64:, 1] = 3
    rigid = np.ones(len(X))
    rigid[64:] = 0
    xy = project(M, X + basis[0] * 0.8, K)
    margins = np.full((n, 4), 30)
    margins[31] = 0
    mask = withheld(angles(M)[0]) | (np.arange(n) >= 180) | (margins.min(1) == 0)
    keys = np.arange(0, n, 8)
    prior = np.zeros((len(keys), 383))
    prior[mask[keys]] = np.nan
    xy[mask, 64:] += 82
    W, e, yaw, elev, fit, score = solve(X, basis, rigid, M, K, xy, np.ones(xy.shape[:2]),
                                         margins, keys, prior, "laugh")
    assert not fit[mask].any()
    assert fit.sum() >= 50
    assert e[0] == pytest.approx(0.8, abs=0.015)
    assert np.median(score[fit]) < 0.01
    np.testing.assert_allclose(W, M, atol=0.005)
