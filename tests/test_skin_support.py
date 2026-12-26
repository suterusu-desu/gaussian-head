from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.diagonal_gaze import down_follow
from gaussian_head_actor.raw.skin_support import driver_support, regression, schedule, solve
from gaussian_head_actor.volumetric.context import file_sha256
from gaussian_head_actor.volumetric.skin_support import SkinSupport, uncertainty


def test_observations_are_occlusion_weighted_and_robust():
    B = np.ones((11, 1), dtype="f")
    samples = np.ones((2, 11, 4), dtype="f")
    samples[:, :, :3] *= .4
    samples[0, -1, :3] = .95
    samples[1] = 0
    weights, conf = regression(B, samples)
    assert .40 < weights[0, 0, 0] < .412
    assert not weights[1].any() and conf[1] == 0


def test_driver_support_preserves_interpolation_and_detects_broken_correlations():
    rng = np.random.default_rng(17)
    data = rng.normal(size=(480, 182))
    data[:, -9:] = 1. + data[:, :9]
    fit = driver_support(data)
    pose = (data[7] + data[100]) * .5

    def distance(e):
        return np.linalg.norm(fit["driver_normal"] @ (e - fit["driver_center"]))

    assert distance(pose) < .001
    pose[-1] += 1.
    assert distance(pose) > 2.
    with pytest.raises(ValueError):
        driver_support(data[:40])


def test_reserved_rows_cannot_enter_either_clock():
    seq = SimpleNamespace(
        size=9, split=SimpleNamespace(neutral_train=lambda: [0, 27, 28]),
        check=np.zeros(9, bool), training=lambda i: [i],
    )
    np.testing.assert_array_equal(schedule(seq), [9, 37, *range(1, 9)])
    seq.check[4] = True
    with pytest.raises(ValueError):
        schedule(seq)


def test_far_camera_or_motion_strictly_less_supported():
    q, v = torch.zeros(9), torch.tensor([0., 0., -1.])
    sites = torch.cat((q, v / .57))[None]
    precision = torch.eye(1) / 1.013
    assert uncertainty(q, v, sites, precision) < .02
    assert uncertainty(q, -v, sites, precision) > .99
    assert uncertainty(q + 6., v, sites, precision) > .99


def test_missing_down_diagonals_count_the_rest_pose_once(monkeypatch):
    from gaussian_head_actor.raw import control_evidence

    sequence = SimpleNamespace(
        ranges={4: (0, 8), 8: (8, 16)}, check=np.zeros(16, bool),
        observed={"eye_closed": np.zeros((16, 2), bool)}, hints=np.arange(16),
        training=lambda take: np.arange(8) + (8 if take == 9 else 0),
    )
    z = np.zeros(16)
    monkeypatch.setattr(control_evidence, "_measure",
                        lambda _: (None, None, z + .21, z, None, z, z))
    cap = SimpleNamespace(
        sequence=sequence, e=np.zeros((16, 383)),
        g=np.repeat([[0, 0], [0, 20], [-35, 0], [30, 0]], 4, axis=0),
    )
    cap.e[:, 0] = np.repeat([1., 1.5, .75, 1.25], 4)
    prior = np.full((6, 383), .33, dtype="f")
    result = down_follow(cap, prior)
    np.testing.assert_array_equal(result[4:, 0], [1.25, 1.75])
    np.testing.assert_array_equal(result[:4], prior[:4])
    np.testing.assert_array_equal(result[:, 200:], prior[:, 200:])
    assert np.all(prior == .33)

    cap.g[4] = [30, 20]
    np.testing.assert_array_equal(down_follow(cap, prior), prior)
    cap.g[4] = [0, 20]
    sequence.observed["eye_closed"][1] = True
    np.testing.assert_array_equal(down_follow(cap, prior), prior)
    sequence.check[0] = True
    with pytest.raises(ValueError, match="split"):
        down_follow(cap, prior)


def _fixture(tmp_path):
    rng = np.random.default_rng(1234)
    n, m = 50, 63
    rest = rng.uniform([-15., 58., -72.], [22., 90., -61.], (m, 3)).astype("f")
    motion = rest + rng.normal(size=(n, m, 3)).astype("f")
    motion[:12] = rest
    views = rng.normal(size=(n, 3)).astype("f")
    views /= np.linalg.norm(views, axis=1, keepdims=True)
    chart = dict(rows=np.arange(n), ids=np.arange(m), neutral=np.arange(n)<12,
                 points=rest, probes=np.arange(m), motion=motion, views=views)
    observations = np.full((n, m, 7), .6, dtype="f")
    observations[:, :, 3] = 1.
    data = solve(chart, observations)
    source, archive = tmp_path / "source", tmp_path / "material.npz"
    source.write_bytes(b"test")
    np.savez(archive, ids=chart["ids"], rest=rest, checkpoint=file_sha256(source),
             driver_center=np.zeros(182, "f"), driver_normal=np.eye(9, 182, dtype="f"), **data)
    A = SimpleNamespace(x=torch.from_numpy(rest), part=torch.zeros(m, dtype=torch.long))
    return A, archive, source


def test_skin_pipeline_neutral_protection_and_history_independence(tmp_path):
    A, archive, source = _fixture(tmp_path)
    model = SkinSupport(A, archive, source)
    c, W = torch.full_like(A.x, .3), torch.eye(4)
    x = A.x.clone()
    x[model.probe] += 18. * model.proj[0].reshape(-1, 3) * len(model.probe)
    e = torch.zeros(383)
    initial = model.apply(x, W, c, e)
    assert initial.isfinite().all() and (initial-c).abs().max() > .05
    assert torch.equal(model.apply(A.x, W, c, e), c)
    assert torch.equal(model.apply(x, W, c, e), initial)
    assert torch.all(c == .3)


def test_only_unfamiliar_lower_drivers_limit_excess_shadow(tmp_path):
    A, archive, source = _fixture(tmp_path)
    model = SkinSupport(A, archive, source)
    # Isolate the second check with a well-supported surface pose.
    model.flank.fill_(1.)
    model.sites.zero_()
    model.precision.zero_()
    model.precision[0, 0] = 1.
    x = A.x.clone()
    x[model.probe] += 3. * model.proj[0].reshape(-1, 3) * len(model.probe)
    W = torch.eye(4)
    q = model.proj @ (x[model.probe] - model.center).flatten()
    model.sites[0] = torch.cat((q / 3.6, -W[2, :3] / .57))
    e = torch.zeros(383)
    c = torch.full_like(A.x, .12)
    e[:200] = 1.
    assert torch.equal(model.apply(x, W, c, e), c)
    e[200:382] = 1.
    assert model.apply(x, W, c, e).min() > .4
    assert torch.equal(model.apply(A.x, W, c, e), c)
    assert torch.equal(model.apply(x, W, c+1., e), c+1.)


def test_skin_fit_rejects_cross_actor_and_cross_part(tmp_path):
    A, archive, source = _fixture(tmp_path)
    A.part[3] = 1
    with pytest.raises(ValueError, match="non-skin"):
        SkinSupport(A, archive, source)
    source.write_bytes(b"other")
    with pytest.raises(ValueError, match="checkpoint"):
        SkinSupport(A, archive, source)
