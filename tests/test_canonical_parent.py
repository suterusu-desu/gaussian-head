"""Canonical seed loading from a synthetic parent with one volumetric hair point."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.volumetric import AssetContext, base_rig
from gaussian_head_actor.volumetric.train.canonical_stage import seed_canonical


@pytest.fixture
def checkpoint():
    return {
        "binding": torch.tensor([0, 0]),
        "part_id": torch.tensor([0, 1]),
        "model": {
            "mu_local": torch.tensor([[0.0, 0.1, 1.0], [2.0, 0.0, 0.0]]),
            "q_local": torch.tensor([[1.0, 0, 0, 0], [1.0, 0, 0, 0]]),
            "log_s_local": torch.zeros(2, 2),
            "op_logit": torch.zeros(2),
            "sh0": torch.ones(2, 1, 3),
            "shN": torch.full((2, 15, 3), 0.1),
            "max_scale_tbl": torch.tensor([1.25, 12.5]),
            "bg": torch.zeros(3),
            "jbs_self_logit": torch.zeros(2),
            "lid_ao_w": torch.zeros(2),
            "lid_ao_log_sig": torch.zeros(2),
        },
        "deltas": {},
    }


@pytest.fixture
def rig():
    return SimpleNamespace(
        T_c=torch.tensor([[1.0, 0.0, 0.0]]),
        R_c=torch.eye(3)[None],
        k_c=torch.tensor([2.0]),
    )


def test_training_load_restores_original_anisotropic_volumes(tmp_path, monkeypatch, rig, checkpoint):
    ctx = AssetContext(asset_root=tmp_path)
    torch.save(checkpoint, tmp_path / "stage2.pt")
    monkeypatch.setattr(base_rig, "OfficialGNMRig", lambda ctx, device: rig)
    monkeypatch.setattr(base_rig, "BlockDiagonalDeltas", lambda d, device: None)
    _, compact, _, _ = base_rig.load_base_state(ctx, device="cpu")
    assert not hasattr(compact, "shN")
    _, parent, _, _ = base_rig.load_base_state(ctx, device="cpu", training=True)
    seed = seed_canonical(parent, restore_hair=False)
    x, _, s, o, _, H = seed
    torch.testing.assert_close(x, torch.tensor([[1.0, 0.2, 2.0], [5.0, 0.0, 0.0]]))
    torch.testing.assert_close(s, torch.tensor([[1.25, 1.25, 0.45], [2.0, 2.0, 0.72]]))
    torch.testing.assert_close(o, torch.full_like(o, 0.5))
    torch.testing.assert_close(H, checkpoint["model"]["shN"])

    raw = {key: value.numpy().copy() for key, value in zip("xqsocH", seed)}
    raw["x"][1] = [5.25, 0.05, 0.0]
    raw["q"][1] = [0.6, 0.0, 0.8, 0.0]
    raw["s"][1] = [6.0, 0.07, 0.2]
    raw["o"][1] = 0.71
    raw["c"][1] = [0.02, 0.12, 0.07]
    raw["H"][1] = -0.15
    field_path = tmp_path / "field.npz"
    np.savez(field_path, count=1, **raw)
    for key, actual in zip("xqsocH", seed_canonical(parent, field_path)):
        np.testing.assert_array_equal(actual.numpy(), raw[key])


@pytest.mark.parametrize("name", ["shN", "max_scale_tbl"])
def test_training_rejects_missing_parent_channels(rig, checkpoint, name):
    del checkpoint["model"][name]
    with pytest.raises(ValueError, match=name):
        base_rig.BaseAvatarState(rig, checkpoint, device="cpu", training=True)
