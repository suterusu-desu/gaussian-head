"""CPU-only synthetic capture tests. No actor or model files are needed."""

import numpy as np
import pytest

from gaussian_head_actor.volumetric.train.data import (
    CaptureDatasetPaths,
    CaptureSequence,
    SplitSpec,
    read_motion,
)


def test_lip_measurements_follow_tissue_beyond_both_rows_of_teeth():
    cv = pytest.importorskip("cv2")
    from gaussian_head_actor.raw.measure_contours import MX, enamel_return

    im = np.full((176, len(MX), 3), (169, 76, 85), "f")
    im[38:51] = [166, 143, 121]
    im[51:124] = [31, 10, 8]
    im[124:139] = [174, 149, 130]
    r, g, b = cv.GaussianBlur(im, (7, 5), 1.55, sigmaY=1.0).transpose(2, 0, 1)
    prior = np.broadcast_to(np.array([[39.0], [135.0]]), (2, len(MX)))
    previous = np.broadcast_to(np.array([[44.0], [130.0]]), prior.shape)
    upper, lower = enamel_return(r, g, b, prior, previous)
    np.testing.assert_allclose(upper, 37.5, atol=1.6)
    np.testing.assert_allclose(lower, 138.5, atol=1.2)
    # No ivory signal or small opening must leave both edges untouched.
    np.testing.assert_array_equal(enamel_return(r, g, g + 10, prior, previous), previous)
    np.testing.assert_array_equal(enamel_return(r, g, b, prior * 0.4, previous), previous)


def test_projected_lip_does_not_reverse_through_visible_teeth():
    pytest.importorskip("cv2")
    from gaussian_head_actor.raw.measure_contours import MOUTH, MX, mouth_prior, pairs

    q = np.zeros((478, 2))
    q[MOUTH[0], 0] = [56, 48, 44, 45, 50, 61, 80, 103, 125, 146, 160]
    q[MOUTH[0], 1] = [75, 58, 46, 37, 34, 34, 37, 44, 55, 71, 89]
    q[MOUTH[1], 0] = [56, 51, 49, 51, 57, 72, 96, 119, 138, 153, 160]
    q[MOUTH[1], 1] = [75, 98, 116, 133, 145, 154, 155, 146, 130, 113, 89]
    old = pairs(q, MOUTH, MX)
    new = mouth_prior(q)
    x = list(MX).index(56)
    assert old[1, x] - old[0, x] < 10
    assert new[1, x] - new[0, x] > 100
    np.testing.assert_allclose(new[:, x + 2 :], old[:, x + 2 :])
    q[14, 1] = q[13, 1] + 3
    np.testing.assert_array_equal(mouth_prior(q), pairs(q, MOUTH, MX))


def test_motion_sign_and_correspondence():
    cv = pytest.importorskip("cv2")
    from gaussian_head_actor.raw.measure import pair

    rng = np.random.default_rng(37)
    img = cv.GaussianBlur(rng.integers(0, 256, (720, 720, 3), dtype=np.uint8), (5, 5), 1.2)
    flow, trust, err = pair(img, np.roll(img, (1, 3), axis=(0, 1)))
    np.testing.assert_allclose(np.median(flow[50:-50, 50:-50], axis=(0, 1)), [3, 1], atol=0.15)
    assert np.median(trust) > 0.7 and np.median(err) < 3
    assert not np.any(trust[:, -1])


def test_capture_measurements_and_residual_row_order(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    from gaussian_head_actor.raw import measure
    from gaussian_head_actor.raw.measure_contours import LIDS, MOUTH, observations

    root = tmp_path
    split = SplitSpec(segments=((0, 2), (2, 4)), blocks=(((1, 2),), ()), neutral_count=1, neutral_check=())
    p = np.full((478, 2), 360, "f")
    for organ, center, y, w in [(LIDS[0], 260, 290, 90), (LIDS[1], 460, 290, 90), (MOUTH, 360, 440, 125)]:
        for ids, dy in zip(organ, [-3, 3], strict=True):
            p[ids] = np.stack(
                [
                    np.linspace(center - w / 2, center + w / 2, len(ids)),
                    y + dy * np.sin(np.linspace(0, np.pi, len(ids))),
                ],
                1,
            )
    p[61] = [295, 440]
    p[291] = [425, 440]
    p[468:473] = [260, 290]
    p[473:478] = [460, 290]
    xy = np.tile(p, (4, 1, 1))
    W = np.tile(np.eye(4), (4, 1, 1))
    W[:, 2, 3] = 800
    K = np.array([[1200, 0, 360], [0, 1200, 360], [0, 0, 1]])
    rgb = np.full((5, 720, 720, 3), 95, np.uint8)
    rgb[:, 0, 0, 0] = [1, 2, 4, 8, 16]
    np.save(root / "training.npy", rgb)
    np.savez(root / "features.npz", xy=xy)
    np.savez(root / "aligned.npz", W=W)
    np.savez(root / "subject.npz", v=np.random.default_rng(33).normal(size=(32, 3)))
    np.savez(root / "scene.npz", K=K[None], W=W[:1])
    np.savez(
        root / "model.npz",
        vertex_group_names=["right", "left", "eyes"],
        vertex_groups=[[1, 1, 0, 0], [0, 0, 1, 1], [1, 1, 1, 1]],
    )
    np.savez(root / "eyelid_keepabove.npz", eyelid_keepabove=np.ones(4))
    glr = {"landmark_indices": np.arange(4), "dyn_xy": xy[:, [33, 133, 362, 263]], "dyn_sig": np.ones((4, 4))}
    for i in range(1, 5):
        glr[f"stereo{i}_xy"] = glr["dyn_xy"]
        glr[f"stereo{i}_sig"] = glr["dyn_sig"]
        np.savez(
            root / f"fit{i}.npz",
            valid=[False, True, False, True],
            xy=xy,
            W=W,
            K=K,
            yaw=np.zeros(4),
            f=np.arange(4),
        )
        np.save(root / f"matte{i}.npy", rgb[:4] + i * 10)
    np.savez(root / "glr729_landmarks.npz", **glr)
    observations(root, root / "model.npz", root, split=split)
    seq = CaptureSequence(
        CaptureDatasetPaths(
            root / "training.npy",
            root / "scene.npz",
            root / "aligned.npz",
            root / "features.npz",
            root / "glr729_landmarks.npz",
            root / "measure",
            root / "tracks",
            root / "motion",
            [root / f"matte{i}.npy" for i in range(1, 5)],
            [root / f"fit{i}.npz" for i in range(1, 5)],
            split,
        )
    )
    assert seq.size == 12 and seq.observed["eye_xy"].shape == (12, 2, 2, 19, 2)
    assert np.flatnonzero(seq.check).tolist() == [1]
    assert not seq.meas[0]["flow"][[0, 2], :, 6].any()
    assert not seq.meas[1]["iris_conf"].any()
    np.testing.assert_allclose(seq.meas[0]["rigid_eye_offset"], 0, atol=1e-5)

    def fake_pair(a, b):
        f = np.broadcast_to(np.array([a[0, 0, 0], b[0, 0, 0]], "f"), (720, 720, 2))
        return f, np.full((720, 720), 0.5, "f"), np.zeros((720, 720), "f")

    monkeypatch.setattr(measure, "pair", fake_pair)
    timing = measure.motion(root, workers=2, segments=split.segments)
    flow = read_motion(timing, 4)
    np.testing.assert_array_equal(flow[:, 0, 0, :], [[1, 2, 0.5], [0, 0, 0], [4, 8, 0.5]])
    assert not np.load(timing)[-1].any()

    np.save(root / "render.npy", np.full((13, 720, 720, 3), 7, np.uint8))
    out = measure.motion(root, workers=2, segments=split.segments, renders=root / "render.npy")
    rows = np.load(out)
    assert len(rows) == seq.size
    np.testing.assert_array_equal(rows[:, 0, 0, 0], 7)
    np.testing.assert_array_equal(rows[:, 0, 0, 1], [seq.image(i)[0, 0, 0] for i in range(seq.size)])
