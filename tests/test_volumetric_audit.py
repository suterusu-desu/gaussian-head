"""Independent CPU fixtures for the full-head replay audit."""

import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from gaussian_head.volumetric.parity import fixed_blink_audit, unmasked_band_displacement_audit


class _Stage:
    """Mimic mutable CUDA Graph storage with a differentiable RGB composite."""

    def __init__(self, *, entering=False, camera_drift=False, count=4):
        self.A = SimpleNamespace(x=torch.zeros(count, 3), part=torch.zeros(count, dtype=torch.int64))
        # First point has the hair label but no motion. Other points are skin.
        self.A.part[0] = 1
        self.x = self.A.x.clone()
        self.W = torch.eye(4)
        self.entering = entering
        self.camera_drift = camera_drift
        self.seen = []

    def prepare(self, q, n):
        self.seen.append(q)
        K = np.diag([n, n * 2, 1]).astype("f")
        W = np.eye(4, dtype="f")
        W[0, 3] = q["yaw"]
        if self.camera_drift:
            W[0, 3] += q.get("blink", 0)
        return q, None, W, K

    def field(self, q, g, W):
        self.W.copy_(torch.from_numpy(W))
        self.level = q.get("blink", 0.0)
        self.x[:, 1] = -45.0
        self.x[:, 2] = 100.0
        self.x[0, 1] += q.get("brow", 0.0)
        if self.entering:
            self.x[1, 1] = -35 - self.level * 5  # enters at peak and becomes visible
            self.x[2, 1] = -60 - self.level * 2  # exits and becomes occluded
        self.x[3, 1] -= self.level * 14  # behind the front layer throughout
        return self.x, None, torch.ones(len(self.x)), torch.full_like(self.x, (1 + self.level) / 4)

    def raster(self, field, W, K, n):
        color = field[-1]
        weight = torch.ones(len(color))
        if self.entering:
            weight[1:3] = torch.tensor([self.level, 1 - self.level])
        weight[3] = 0
        rgb = (color * weight[:, None]).sum(0) / weight.sum()
        return rgb.expand(n, n, 3), None, None, {}


def test_audit_counts_entering_and_exiting_skin_and_excludes_occluded_points():
    result = unmasked_band_displacement_audit(
        _Stage(entering=True), {}, "blink", np.array([0.0, 1.0]), yaws=(0.0,), res=100,
    )
    start, peak = result["per_yaw"]["+0"]["levels"]
    assert start["visible"] == 2
    assert peak["visible"] == 3
    assert peak["entered"] == 1
    assert peak["moved_over_0_1mm"] == 2
    assert result["max_mm"] == pytest.approx(5.0)
    assert result["max_px"] == pytest.approx(10.0)


def test_audit_rejects_camera_drift_and_vacuous_inputs():
    with pytest.raises(ValueError, match="Camera changed"):
        unmasked_band_displacement_audit(_Stage(camera_drift=True), {}, "blink", [0, 1], res=8)
    for levels in ([], [np.nan]):
        with pytest.raises(ValueError, match="finite levels"):
            unmasked_band_displacement_audit(_Stage(), {}, "blink", levels, res=8)


def test_fixed_audit_panels_and_round_trip(tmp_path):
    stage = _Stage(count=1001)
    movie = []

    def observe(name, yaw, level, image, diff):
        movie.append((name, yaw, level, int(image[0, 0, 0]), int(diff[0, 0, 0])))

    report = fixed_blink_audit(stage, tmp_path, res=80, on_frame=observe)
    assert report["passed"]
    assert json.loads((tmp_path / "volumetric_verify.json").read_text())["passed"]
    assert len(movie) == 4 * 3 * 56
    assert movie[0] == ("Blink", 0.0, 0.0, 64, 0)
    assert movie[10] == ("Blink", 0.0, 0.5, 96, 192)
    assert movie[20] == ("Blink", 0.0, 1.0, 128, 255)
    for first in range(0, len(movie), 56):
        assert movie[first] == movie[first + 55]
    assert any(q.get("wide") == 0.91 and q["brow"] == q.get("blink") == 1.0 for q in stage.seen)
    for yaw in ("+0", "-30", "+30"):
        key = f"Blink_{yaw}"
        panel = np.asarray(Image.open(tmp_path / f"{key}.png"))
        raw = [np.asarray(Image.open(tmp_path / f"{key}_{n:02d}.png")) for n in (0, 10, 20)]
        np.testing.assert_array_equal(panel[36:116], np.hstack(raw))
        for i, val in enumerate((192, 255, 192)):
            assert np.all(panel[-80:, i * 80:(i + 1) * 80] == val)
        assert len(report["pure_blink"]["per_yaw"][yaw]["levels"]) == 21


def test_fixed_audit_does_not_pass_with_too_few_visible_gaussians():
    report = fixed_blink_audit(_Stage(), res=8)
    assert report["pure_blink"]["max_mm"] == 0
    assert report["brow_lift_positive_control"]["max_mm"] == 1
    assert not report["passed"]
