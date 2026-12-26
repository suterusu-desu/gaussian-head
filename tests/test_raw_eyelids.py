"""Synthetic checks for closure selection, continuous controls and side isolation."""

from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_head_actor.raw.eyelids import blink_pose, release, resample, training_rows
from gaussian_head_actor.volumetric.controls import (
    _CONTACT_AXIS,
    _CONTACT_GRID,
    VolumetricController,
)


def _actions():
    b = np.linspace(-1.0, 1.0, 383, dtype="f")
    b[200:] = 0.0
    zeros = np.zeros(383, "f")
    d = {
        key: zeros.copy()
        for key in (
            "jaw_mid",
            "jaw_full",
            "closed",
            "teeth",
            "grin",
            "laugh",
            "kiss",
            "oh",
            "clench",
            "curl",
            "right",
            "left",
            "low",
            "high",
            "smile_eye",
            "wrath",
            "squint",
            "wide",
            "squeeze",
            "up",
            "down",
        )
    }
    d.update(
        blink=b,
        blink_axis=np.array([0.0, 0.32, 0.76, 1.0]),
        blink_arc=np.stack([zeros[:200], b[:200] * 0.07, b[:200] * 0.1, zeros[:200]]),
        blink_follow=np.zeros(200, "f"),
        lash_finish=np.float32(0.66),
        xr=np.zeros((68, 383), "f"),
        names=np.arange(68).astype(str),
    )
    return d


def test_calibration_scopes_serial_reductions_even_on_failure(monkeypatch):
    import torch
    from gaussian_head_actor.raw import eyelids

    threads = torch.get_num_threads()

    def stop(ctx):
        assert torch.get_num_threads() == 1
        raise ValueError("test interruption")

    monkeypatch.setattr(eyelids, "load_geometry", stop)
    with pytest.raises(ValueError, match="test interruption"):
        eyelids.eyelid_controls(None, None, {})
    assert torch.get_num_threads() == threads


def test_release_detects_training_event_and_ignores_test_event():
    gaps = np.ones((240, 2)) * 20
    gaps[130:146] = 0
    gaps[166:183] = 0
    held = np.zeros(240, bool)
    held[138:151] = True
    seq = SimpleNamespace(check=held, ranges=[(0, 120), (120, 240)], observed={"eye_gap": gaps})
    assert release(seq, 2) == 183
    with pytest.raises(ValueError, match="held-out"):
        training_rows(seq, 2, [35, 36, 123])
    with pytest.raises(ValueError, match="held-out"):
        training_rows(seq, 2, [19, 21])
    held[179] = True
    with pytest.raises(ValueError, match="release"):
        release(seq, 2)


def test_c1_resampling_preserves_endpoints_and_winks(tmp_path):
    actions = _actions()
    path = tmp_path / "actions.npz"
    np.savez(path, **actions)
    ctrl = VolumetricController(path)
    for t in np.linspace(0.0, 1.0, 51):
        np.testing.assert_allclose(blink_pose(actions, t), ctrl(blink=float(t))[0][:200], atol=1e-6)
    poses = np.stack([blink_pose(actions, t) for t in _CONTACT_AXIS])
    poses[3:9] += 0.02
    values = resample(actions, poses)
    assert values.shape == (61, 200) and not values[[0, -1]].any()
    ctrl.d["blink_contact"] = values
    for i, t in enumerate(_CONTACT_GRID):
        expected = blink_pose(actions, t) + values[i]
        actual = ctrl(blink=float(t))[0]
        np.testing.assert_allclose(actual[:200], expected, atol=2e-6)
        assert not actual[200:].any()
        wink = ctrl(blink_l=float(t))[0]
        np.testing.assert_allclose(wink[:100], expected[:100], atol=2e-6)
        assert not wink[100:].any()
