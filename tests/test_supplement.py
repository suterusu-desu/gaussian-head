"""CPU-only supplemental reconstruction checks using synthetic evidence."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gaussian_head_actor.raw import pipeline, supplement as s
from gaussian_head_actor.raw.supplement_fit import Evidence, fill_gaze, fit_bite, motion, orbit
from gaussian_head_actor.raw.supplement_prediction import key_indices, prior_intrinsic, stamp, verify
from gaussian_head_actor.raw.sweep_fit import project, withheld


def test_native_clearance_and_thin_strands():
    image = np.full((960, 720, 3), 204, "u1")
    image[22:920, 32:658] = [90, 80, 70]
    assert tuple(s.check_margin(image)) == (22, 40, 32, 62)
    image[0, 365] = 170
    with pytest.raises(ValueError, match="fringe"):
        s.check_margin(image)
    image[:40, 300:400] = 95
    with pytest.raises(ValueError, match="margin"):
        s.check_margin(image)


def test_transition_samples_and_temporal_isolation():
    xy = np.ones((192, 478, 2))
    xy[77, 13] = [1, 35]
    i = s.sample_indices(xy, False)
    assert {0, 76, 77, 78, 191} <= set(i)
    xy[s.motion_hold(np.arange(len(xy)), len(xy)), 13] *= 500
    np.testing.assert_array_equal(s.sample_indices(xy, False), i)
    np.testing.assert_array_equal(s.sample_indices(xy, True), np.rint(np.linspace(0, 191, 81)))
    assert len(key_indices(len(i), "motion")) == len(i)


def test_iris_fallback_never_uses_the_other_split():
    f = np.arange(7)
    train = np.array([1, 1, 1, 0, 0, 0, 0], bool)
    measured = np.array([1, 0, 1, 1, 0, 1, 0], bool)
    g = np.array([[1, 5], [0, 0], [3, 1], [31, 29], [0, 0], [33, 33], [0, 0]], float)
    out = fill_gaze(f, g, measured, train, ~train)
    np.testing.assert_allclose(out[[1, 4, 6]], [[2, 3], [32, 31], [33, 33]])
    assert not fill_gaze(f, g, measured & ~train, train, ~train)[train].any()


def fixture(yaw, strength):
    n = len(yaw)
    X = np.random.default_rng(169).uniform([-31, -18, -77], [42, 75, -34], size=(110, 3))
    W = np.tile(np.eye(4), (n, 1, 1))
    W[:, :3, :3] = Rotation.from_euler("y", yaw[:, None], degrees=True).as_matrix()
    W[:, :3, 3] = [0, 0, 1350] - W[:, :3, :3] @ np.array([5, 30, 0])
    K = np.tile(prior_intrinsic((720, 720, 3)).astype(float), (n, 1, 1))
    basis = np.zeros((383, len(X), 3))
    basis[0, 75:, 1] = 3
    xy = project(W, X + strength[:, None, None] * basis[0], K)
    vis = np.ones((n, len(X)), bool)
    weights = np.ones_like(vis, float)
    rigid = weights.copy()
    rigid[:, 75:] = 0
    return Evidence(X, basis, K, xy, rigid, weights, vis, vis, vis), W


def test_bounded_opening_redistributes_clipped_increment_within_lower_face():
    data, W = fixture(np.zeros(1), np.zeros(1))
    data.basis[200:202, 75:, 1] = 2
    data.basis[350, 75:, 1] = 3
    e = np.zeros(383)
    e[200] = 7.0
    truth = e.copy()
    truth[201] = 1
    data.xy = project(W, data.points(truth), data.K)
    updated = fit_bite(data, W, e)
    assert .95 < updated[201] <= 1
    np.testing.assert_array_equal(updated[:201], e[:201])
    np.testing.assert_array_equal(updated[202:], e[202:])


def test_motion_uses_bounded_fit_when_the_main_jaw_mode_saturates():
    frames = np.arange(0, 120, 4)
    data, W = fixture(np.zeros(len(frames)), np.full(len(frames), 7.5))
    data.basis[200] = data.basis[0]
    data.basis[201] = data.basis[0] / 2
    data.basis[0] = 0
    prior = np.zeros((len(frames), 383))
    prior[:, 200] = 7.0
    result = motion(data, prior, frames, 120, 1)
    np.testing.assert_allclose(result["W"], W, atol=1e-4)
    np.testing.assert_allclose(result["e"][:, 200], 7.0)
    assert (result["e"][:, 201] > .9).all()
    assert (result["lip_score"] < .1).all()


def test_orbit_withheld_priors_and_moving_features_cannot_drive_training():
    yaw = np.linspace(-52, 52, 81)
    data, W = fixture(yaw, np.full(81, 0.81))
    keys = key_indices(len(yaw), "orbit")
    prior = np.zeros((len(keys), 383))
    mask = withheld(yaw)
    data.xy[mask, 75:] += 3
    prior[mask[keys]] = 3.5
    result = orbit(data, keys, prior)
    assert not result["train"][mask].any()
    assert result["hold"].sum() >= 16
    np.testing.assert_allclose(result["W"], W, atol=1e-4)
    np.testing.assert_allclose(result["e"][:, 0], 0.81, atol=0.01)
    np.testing.assert_array_equal(result["e"][:, 1:], 0)


def test_study_codes_start_from_the_measured_neutral(tmp_path):
    from collections import defaultdict
    from types import SimpleNamespace

    from gaussian_head_actor.raw.supplement_fit import evidence, refine

    small, W = fixture(np.zeros(1), np.zeros(1))
    ids = np.arange(729)
    groups = defaultdict(lambda: np.zeros(729, bool))
    groups["eyelid_keepabove"] = ids < 76
    groups["middle_brow_region"] = (ids >= 76) & (ids < 109)
    X = np.random.default_rng(0).uniform([-31, -18, -77], [42, 75, -34], size=(729, 3))
    basis = np.zeros((383, 729, 3))
    basis[0, 500:, 1] = 3
    rig = SimpleNamespace(V_rest_np=X, B_exp_np=basis, G=groups)
    rest, truth = np.zeros(383), np.zeros(383)
    rest[0], truth[0] = 1.2, 0.5
    xy = project(W, X[None] + (rest + truth)[0] * basis[0], small.K)
    np.savez(tmp_path / "glr.npz", lm=ids, xy=xy, sigma=np.ones(xy.shape[:2]))
    found = refine(evidence(rig, tmp_path, (720, 720, 3), rest[0] * basis[0]), 0 * rest)
    np.testing.assert_allclose(found, truth, atol=0.02)
    biased = refine(evidence(rig, tmp_path, (720, 720, 3), 0.0), rest)
    np.testing.assert_allclose(biased, rest + truth, atol=0.02)


def test_moving_performance_uses_each_exposures_own_pose():
    frames = np.arange(0, 120, 4)
    strength = np.sin(frames / 20.0)
    data, W = fixture(frames / 7.0 - 10, strength)
    result = motion(data, np.zeros((len(frames), 383)), frames, 120, 1)
    np.testing.assert_array_equal(result["hold"], s.motion_hold(frames, 120))
    np.testing.assert_allclose(result["e"][:, 0], strength, atol=0.04)
    np.testing.assert_allclose(result["W"], W, atol=1e-4)


def test_prediction_resume_fails_on_changed_measurements(tmp_path):
    (tmp_path / "measure.json").write_text("{}")
    np.savez(tmp_path / "glr.npz", preset="vit_large", refinement_steps=1)
    pipeline._write(tmp_path / "glr.json", stamp(tmp_path, "glr"))
    verify(tmp_path, "glr")
    (tmp_path / "measure.json").write_text('{"version":2}')
    with pytest.raises(ValueError, match="prediction cache"):
        verify(tmp_path, "glr")


def test_manifest_excludes_primary_inputs_and_rejects_untrusted_keys(tmp_path):
    video = tmp_path / "test.mp4"
    video.write_bytes(b"synthetic")
    clip = dict(id="tilt", bucket="orbit", frames=120, path=video.name, sha256=s.digest(video))
    source = tmp_path / "study.json"
    pipeline._write(source, dict(fps=24, clips=[clip]))
    assert s.clips(source)[0]["path"] == str(video)
    with pytest.raises(ValueError, match="duplicated"):
        s.clips(source, {clip["sha256"]})
    for change in (dict(id="../escape"), dict(bucket="mix"), dict(flags=["crop"]), dict(sha256="fake")):
        pipeline._write(source, dict(fps=24, clips=[clip | change]))
        with pytest.raises(ValueError):
            s.clips(source)


def test_resume_checks_source_subject_registration_and_rgb(tmp_path):
    def asset(name):
        path = tmp_path / name
        path.write_bytes(name.encode())
        return str(path)

    config = {key: asset(key) for key in (*pipeline.PRIOR[:-1], "horizontal", "vertical")}
    config.update(vertex_groups_dir=str(tmp_path), dynamic_raw=[asset(f"m{i}") for i in range(5)],
                  held_raw=[asset(f"s{i}") for i in range(4)])
    source = tmp_path / "study.json"
    path = asset("test.mp4")
    clip = dict(id="trial", bucket="motion", frames=120, path=path, sha256=s.digest(tmp_path / "test.mp4"))
    pipeline._write(source, dict(fps=24, clips=[clip]))
    config.update(supplement=str(source))
    root = tmp_path / "run"
    pipeline.initialize(root, config)
    (root / "field").mkdir()
    (root / "capture").mkdir()
    subject = root / "capture/subject.npz"
    subject.write_bytes(b"subject")
    (root / "field/field.npz").write_bytes(b"field")
    neutral = root / "capture/tracks/stereo4.npz"
    neutral.parent.mkdir()
    neutral.write_bytes(b"resting expression")
    binding = s.binding(root, config)
    folder = root / "supplement/trial"
    folder.mkdir(parents=True)
    np.save(folder / "raw.npy", np.zeros((3, 720, 720, 3), "u1"))
    train = np.array([1, 0, 1], bool)
    np.savez(folder / "registration.npz", W=np.tile(np.eye(4), (3, 1, 1)), K=np.tile(np.eye(3), (3, 1, 1)),
             f=np.array([0, 77, 119]), xy=np.zeros((3, 478, 2)), e=np.zeros((3, 383)), g=np.zeros((3, 2)),
             yaw=np.zeros(3), elev=np.zeros(3), score=np.zeros(3), train=train, hold=~train, valid=train | ~train,
             lid_score=np.zeros(3), lip_score=np.zeros(3), closed=np.zeros((3, 2), bool), gaze_valid=np.ones(3, bool),
             upper_score=np.zeros(3), lower_score=np.zeros(3),
             source_sha256=clip["sha256"], rest_sha256=binding["rest_sha256"])
    row = s.describe(folder, clip, binding["rest_sha256"])
    pipeline._write(folder.parent / "manifest.json", dict(**binding, clips=[row]))
    assert s.validate(root)["clips"][0]["train"] == 2
    for file in (subject, neutral, folder / "raw.npy", folder / "registration.npz", source, tmp_path / "test.mp4"):
        before = file.read_bytes()
        file.write_bytes(before + b" ")
        with pytest.raises(ValueError):
            s.validate(root)
        file.write_bytes(before)
    assert s.validate(root, source)["clips"][0]["hold"] == 1


def test_paired_margin_solve_preserves_slits_and_does_not_fit_held_lashes():
    from types import SimpleNamespace
    from gaussian_head_actor.raw.supplement_margin import Margins

    # One upper and one lower arc per eye. The two controls can only move
    # an arc vertically. The trailing skin and brow anchors are stationary.
    rest = np.zeros((80, 3))
    rest[:, 2] = -40
    basis = np.zeros((383, len(rest), 3))
    mask = np.arange(len(rest))
    groups = dict(eyelid_keepabove=mask < 76, right=mask < 38, left=mask >= 38,
                  skin_exterior=mask >= 76, eye_sockets=mask < 76, middle_brow_region=mask == 78,
                  left_brow_region=mask == 77, right_brow_region=mask == 79)
    loops = []
    for side in range(2):
        pair = []
        for arc in range(2):
            ix = np.arange(19) + 38 * side + 19 * arc
            rest[ix, 0] = np.linspace(-13, 13, 19)
            rest[ix, 1] = 4 * (2 * arc - 1)
            basis[2 * side + arc, ix, 1] = 2
            pair.append(ix)
        loops.append(pair)
    rig = SimpleNamespace(G=groups, V_rest_np=rest, B_exp_np=basis, W_lbs_np=np.zeros((4, 80)), eye_rims=loops)
    margins = Margins(rig)
    K = np.tile(np.diag([2000, 2000, 1]), (2, 1, 1))
    W = np.tile(np.eye(4), (2, 1, 1))
    W[:, 2, 3] = 1040
    result = dict(e=np.zeros((2, 383)), W=W, yaw=np.zeros(2), train=np.array([True, False]))
    edges = np.zeros((2, 2, 2, 19, 2))
    edges[:, :, :, :, 0] = np.linspace(-26, 26, 19)
    edges[:, 0, 0, :, 1], edges[:, 0, 1, :, 1] = -2, 6
    quality = np.zeros((2, 2, 4))
    quality[:, :, 3] = quality[:, 1, 2] = 1
    xy = np.zeros((2, 76, 2))
    xy[:, [13, 51], 0] = 52
    xy[:, 15:18, 1] = 8
    width = margins.widths(np.arange(76), xy, result["yaw"])
    first = margins.apply(result, edges, quality, K, width, True)
    edges[1, ..., 1] += 7
    second = margins.apply(result, edges, quality, K, width, True)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first[0], first[1])
    np.testing.assert_array_equal(first[:, 4:], 0)
    gap = 8 + 2 * (first[0, 1:4:2] - first[0, 0:4:2])
    assert 4.45 < gap[0] < 5.5
    assert 0.07 < gap[1] < .6
    # Unmeasured curves cannot change the pose.
    quality.fill(0)
    np.testing.assert_array_equal(margins.apply(result, edges, quality, K, width, True), 0)


def test_closed_crease_and_narrow_slit_differ_even_without_iris_contrast():
    from gaussian_head_actor.raw.supplement_margin import closure_flags

    quality = np.ones((2, 2, 4))
    quality[1, :, 2] = 0
    observed = closure_flags(quality, np.array([[4.2, -1.1], [-.3, 6.0]]))
    np.testing.assert_array_equal(observed[..., 2], [[0, 1], [1, 0]])
    np.testing.assert_array_equal(observed[..., 3], [[0, 1], [0, 1]])


def test_bounded_contact_reassigns_motion_when_one_control_saturates():
    from gaussian_head_actor.raw.supplement_margin import robust_step

    # An unconstrained step followed by clipping would lose half the travel.
    seed = np.array([6.99, 0.0])
    terms = [(np.array([[1., 1.]]), np.array([1.]), np.ones(1))]
    gap = [(np.zeros((1, 2)), np.ones(1))]
    update = robust_step(.001 * np.eye(2), terms, gap, seed)
    assert np.max(np.abs(seed + update)) <= 7.0
    assert update[1] > .97
    assert update.sum() == pytest.approx(1., abs=.003)


def test_arch_mismatch_is_not_hidden_by_the_face_or_lip_median():
    data, W = fixture(np.zeros(3), np.zeros(3))
    ids = np.arange(len(data.X))
    data.xy[:, :11, 1] += 5
    data.expression_weight[0, 11:20] = 0
    arches = {"upper": ids < 11, "lower": (ids >= 11) & (ids < 22)}
    scores = data.errors(W, np.zeros(383), arches)
    np.testing.assert_allclose(scores["lip_score"], 0)
    np.testing.assert_allclose(scores["upper_score"], 5)
    np.testing.assert_allclose(scores["lower_score"], [999, 0, 0])
