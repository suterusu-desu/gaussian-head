"""Synthetic fixtures for the full-head capture protocol and extra-view gradient path."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.performance import performance
from gaussian_head_actor.raw.pipeline import steps
from gaussian_head_actor.raw.prepare import check_full_head
from gaussian_head_actor.volumetric.train.data import SplitSpec
from gaussian_head_actor.volumetric.train import supplemental


def face():
    t = np.linspace(0, 2 * np.pi, 478)
    xy = np.stack([80 + 68 * np.cos(t), 96 + 80 * np.sin(t)], 1).astype("f")
    xy[[33, 133, 159, 145]] = [[36, 72], [62, 72], [50, 68], [50, 76]]
    xy[[263, 362, 386, 374]] = [[124, 72], [98, 72], [110, 68], [110, 76]]
    xy[[13, 14, 61, 291, 1]] = [[80, 120], [80, 121], [56, 120], [104, 120], [80, 99]]
    return xy


def test_clear_border():
    frame = np.full((192, 160, 3), 202, "u1")
    frame[25:-8, 18:-18] = 90
    check_full_head(frame)
    for edge in ((3, 80), (110, -1), (-1, 48), (77, 0)):
        bad = frame.copy()
        bad[edge] = 158
        with pytest.raises(ValueError, match="margin"):
            check_full_head(bad)


def test_cues_are_measured_and_train_only():
    split = SplitSpec()
    check = split.dyn_check()
    xy = np.tile(face(), (len(check), 1, 1))
    xy[256:290, 14, 1] += 36
    xy[460:505, 61, 0] -= 19
    xy[460:505, 291, 0] += 19
    xy[690:735, [159, 386], 1] += 8
    result = performance(xy, split)
    assert set(result["vowel"]).issubset(range(256, 290))
    assert set(result["blink"]).issubset(range(690, 735))
    assert set(result["grin"]).issubset(range(460, 505))
    xy[check] = np.nan
    for key, ids in performance(xy, split).items():
        assert not check[ids].any()
        np.testing.assert_array_equal(result[key], ids)


def test_raw_manifest_dispatch():
    data = dict(gnm_model="g", vertex_groups_dir="v", landmarks="l", mesh_tflite="m",
                horizontal="h", vertical="v")
    base = steps(data)
    assert "supplement" not in base and "--guided-surface" not in base["attach"]
    assert "--supplement-root" not in base["response"]
    extra = steps(dict(data, full_head=True, surface_guide="neutral.npz", supplement="takes.json"))
    assert "--guided-surface" in extra["attach"] and "neutral.npz" in extra["subject"]
    assert list(extra).index("prediction") < list(extra).index("supplement") < list(extra).index("parent")
    for stage in ("response", "refine"):
        assert "--supplement-root" in extra[stage]


@pytest.mark.parametrize("bucket", ["motion", "orbit"])
def test_supplement_native_camera_backprop(tmp_path, monkeypatch, bucket):
    directory = tmp_path / "supplement/a"
    directory.mkdir(parents=True)
    (directory.parent / "manifest.json").write_text("{}")
    monkeypatch.setattr(supplemental, "validate", lambda _: {"clips": [{"id": "a", "bucket": bucket}]})
    monkeypatch.setattr(supplemental.ArchProjection, "from_context",
                        lambda ctx: SimpleNamespace(boundary=lambda rows, j: None))
    train = np.array([True, True, False, False, True])
    zeros = np.zeros(5, "f")
    targets = np.full((5, 192, 160, 3), 202, "u1")
    targets[:, 24:162, 20:142] = 102
    np.save(directory / "raw.npy", targets)
    np.savez(directory / "registration.npz", train=train, hold=~train, valid=np.ones(5, bool),
             f=np.arange(5) * 2, W=np.tile(np.eye(4), (5, 1, 1)), K=np.tile(np.eye(3), (5, 1, 1)),
             xy=np.tile(face(), (5, 1, 1)), lid_score=zeros, lip_score=zeros, upper_score=zeros, lower_score=zeros,
             gaze_valid=train, closed=np.zeros((5, 2), bool), yaw=zeros, e=np.zeros((5, 383)), g=np.zeros((5, 2)))
    data = SimpleNamespace(paths=SimpleNamespace(training_frames=tmp_path / "capture/training.npy"))
    ctx = SimpleNamespace(subject=tmp_path / "capture/subject.npz", rest_mesh=tmp_path / "field/field.npz")
    samples = supplemental.AdditionalViews(tmp_path, data, ctx, 319)
    y = torch.full((192, 160, 3), .5, requires_grad=True)

    def draw(field, W, K, size):
        assert size == (160, 192)
        return field, torch.ones_like(field[..., :1])

    net = SimpleNamespace(A=SimpleNamespace(bg=torch.zeros(3)), field=lambda *a, **kw: (y,), raster=draw)
    for step in range(1, 19):
        samples.accumulate(net, step)
    report = {}
    samples.report(report)
    assert {item[2] for item in report["supplement_frames"]} == {0, 2, 8}
    assert y.grad.isfinite().all() and y.grad[75:124, 40:120].abs().sum() > 0
    assert not y.grad[:4].any() and not y.grad[:, -4:].any()


def test_arch_support_is_independent_of_lip_support():
    xy = face()
    upper = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
    lower = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
    x = np.linspace(60, 100, len(upper))
    depth = np.sin(np.linspace(0., np.pi, len(x))) * 12
    xy[upper] = np.column_stack((x, 120 - depth))
    xy[lower] = np.column_stack((x, 120 + depth))
    args = xy, (192, 160), .3, .2, True, (False, False)
    full = supplemental.support(*args, .2, .2, np.full(160, 120.))
    partial = supplemental.support(*args, 5., .2, np.full(160, 120.))
    assert partial[115, 80] < .05 * full[115, 80]
    assert partial[125, 80] == full[125, 80] > 0
    assert partial[104, 80] == full[104, 80] > 0
    upper_only = supplemental.support(*args, .2, 25., np.full(160, 138.))
    assert upper_only[125, 80] == full[125, 80]
