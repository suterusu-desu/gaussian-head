"""Only synthetic fixtures may generate their own reprojection targets."""

import json

import numpy as np
import pytest

from gaussian_head_actor import fit
from gaussian_head_actor.cli import build_parser
from gaussian_head_actor.dataset import CAPTURE_FORMAT, KIND_DYNAMIC


@pytest.fixture
def observations(tmp_path):
    np.save(tmp_path / "frames.npy", np.zeros((3, 16, 16, 3), np.uint8))
    np.savez(
        tmp_path / "cameras.npz",
        W=np.tile(np.eye(4), (3, 1, 1)),
        K=np.tile(np.eye(3), (3, 1, 1)),
        kind=np.full(3, KIND_DYNAMIC, dtype=np.uint8),
    )
    (tmp_path / "capture.json").write_text(
        json.dumps(dict(format=CAPTURE_FORMAT, width=16, height=16, fps=24,
                        cameras_file="cameras.npz", frames_file="frames.npy")),
        encoding="utf-8",
    )
    return tmp_path


def test_prediction_is_the_default_for_rgb(observations, monkeypatch):
    def record(ds, **kwargs):
        assert ds.num_frames == 3 and ds.landmarks is None
        return kwargs

    monkeypatch.setattr(fit, "_fit_capture_official_gnm_v4", record)
    args = build_parser().parse_args(["fit", "demo", "--capture", str(observations)])
    opts = fit.fit_capture(args.capture, backend=args.backend, steps=args.steps)
    assert opts["temporal"] and not opts["multiview_shared_pose"]
    assert opts["steps"] == 650 and opts["landmark_preset"] == "VIT_LARGE"
    assert fit.fit_capture(observations, steps=32)["steps"] == 32
    assert fit.fit_capture(observations, landmark_workers=3)["landmark_workers"] == 3
    with pytest.raises(ValueError, match="positive"):
        fit.fit_capture(observations, landmark_workers=0)


def test_inference_options_preserve_gpu_and_bound_cpu(monkeypatch):
    from types import SimpleNamespace
    import sys

    assert fit._prediction_options("gpu") == {"accelerator": "gpu"}
    monkeypatch.setitem(
        sys.modules, "gnm.prediction.predictors.backends.tflite",
        SimpleNamespace(TFLiteOptions=SimpleNamespace),
    )
    for n, expected in [(None, 1), (3, 3), (64, 12)]:
        monkeypatch.setattr(fit.os, "cpu_count", lambda: n)
        options = fit._prediction_options(None)["backend_options"]
        assert options.accelerator == "cpu" and options.num_threads == expected


def test_missing_prediction_does_not_fall_back_to_self_projection(observations, monkeypatch):
    def missing(*_, **kwargs):
        raise RuntimeError("Missing GNM Prediction")

    monkeypatch.setattr(fit, "_fit_capture_official_gnm_v4", missing)
    with pytest.raises(RuntimeError, match="Missing GNM Prediction"):
        fit.fit_capture(observations)
    assert not (observations / "gnm_v4_fits.npz").exists()


def test_torch_fitting_requires_measured_landmarks(observations):
    # A stray synthetic file without a matching synthetic manifest must not change this.
    np.savez(observations / "synthetic_rig.npz", stale=True)
    with pytest.raises(ValueError, match="measured landmarks"):
        fit.fit_capture(observations, backend="torch")
    with pytest.raises(ValueError, match="Unknown fitting backend"):
        fit.fit_capture(observations, backend="gnm")
    assert not (observations / "gnm_v4_fits.npz").exists()
