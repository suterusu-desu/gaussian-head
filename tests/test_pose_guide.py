# SPDX-License-Identifier: MIT
"""Paired semantic and OpenXR cage exports, using synthetic CPU fixtures."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.volumetric.context import file_sha256
from gaussian_head_actor.volumetric.pose_guide import _validate, _write, export

REST = {"name": "neutral", "actor": {}}


class Driver:
    def __call__(self, values):
        e = np.zeros(596, "f")
        e[5] = values.get("jaw", 0)
        e[595] = values.get("press", 0)
        return e, np.zeros(2, "f")

    def openxr(self, values):
        e, _ = self({"jaw": 0.4 * values["jaw_drop"]})
        return e, np.array([[4., -1.], [8., 2.]], "f")


class Stage:
    control = Driver()
    device = "cpu"

    def __init__(self):
        self.net = SimpleNamespace(field=self.field)
        self.buffer = torch.ones(17821, 3)

    def load(self, e, g, W):
        assert g.shape == (2,)
        self.e, self.g, self.W = map(torch.as_tensor, (e, g, W))

    def field(self, e, g, W, *, fade):
        assert not fade and W.shape == (4, 4)
        self.buffer[0, 0] = e[5] + 1
        self.buffer[0, 1] = e[595] + 2
        self.buffer[0, 2] = g.reshape(-1)[-1] + 3
        return None, None, None, self.buffer


def test_guide_distinguishes_requested_pca_from_measured_upper_motion(tmp_path):
    class Measured(Stage):
        upper_slot = slice(614, 620)

        def control(self, values):
            request = np.zeros(383, "f")
            request[5] = values.get("brow", 0.0)
            packet = np.r_[request, np.zeros(596, "f"), [request[5]] * 2, np.zeros(4, "f")]
            return packet, np.zeros(2, "f")

        def load(self, e, g, W):
            super().load(e[383:-6], g, W)
            self.e = self.e[:383]
            self.signal = e[-6:]

        def field(self, e, g, W, *, fade):
            self.buffer[0, 0] = 1.0 + 2.0 * float(self.signal[0])
            return None, None, None, self.buffer

    _write(Measured(), [REST, {"name": "lift", "actor": {"brow": 0.5}}], tmp_path, {})
    with np.load(tmp_path / "0001.npz", allow_pickle=False) as f:
        assert f["pca"][5] == 0.5 and f["carrier_pca"][5] == 0.0
        np.testing.assert_array_equal(f["upper_controls"], [0.5, 0.5, 0, 0, 0, 0])
        assert f["motion"][0, 0] == 1.0


def test_guide_preserves_extra_channels_separate_eyes_and_neutral(tmp_path):
    rows = [REST, {"name": "bite", "actor": {"jaw": 0.5, "press": 1.}},
            {"name": "other", "openxr": {"jaw_drop": 1.}}]
    _validate(rows)
    _write(Stage(), rows, tmp_path, {"input": "abc"})
    meta = json.loads((tmp_path / "manifest.json").read_text())
    assert meta["sources"] == {"input": "abc"}
    for i, row in enumerate(meta["poses"]):
        p = tmp_path / row["file"]
        assert row["sha256"] == file_sha256(p)
        with np.load(p, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["pca"], f["pose"][:383])
            assert f["pca"].shape == (383,)
            assert f["pose"].shape == (596,)
            np.testing.assert_allclose(f["motion"][0], [[0., 0., 0.], [.5, 1., 0.], [.4, 0., 2.]][i])
            np.testing.assert_allclose(f["vertices"][0] - f["motion"][0], [1., 2., 3.])
            if i == 2:
                np.testing.assert_array_equal(f["gaze"], [[4., -1.], [8., 2.]])


@pytest.mark.parametrize("rows", [
    [], [{"name": "neutral", "actor": {"jaw": 0.1}}],
    [REST, {"name": "bad", "actor": {}, "openxr": {}}],
    [REST, {"name": "Neutral", "actor": {}}],
    [REST, {"name": "../other", "actor": {}}],
    [REST, {"name": "bad", "actor": {"jaw": float("nan")}}],
    [REST, {"name": "bad", "openxr": {"jaw_drop": 1.3}}],
    [REST, {"name": "bad", "actor": {"jaw": True}}],
])
def test_reject_ambiguous_guide(rows):
    with pytest.raises(ValueError):
        _validate(rows)


def test_guide_never_replaces_existing_output(tmp_path):
    with pytest.raises(FileExistsError):
        export(tmp_path / "missing", tmp_path / "missing", tmp_path)


def test_bad_cage_is_rejected(tmp_path):
    stage = Stage()
    stage.buffer[1, 2] = float("inf")
    with pytest.raises(ValueError, match="finite GNM"):
        _write(stage, [REST], tmp_path, {})
