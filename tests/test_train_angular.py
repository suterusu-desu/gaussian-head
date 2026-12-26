# SPDX-License-Identifier: MIT
"""Angular fit, preservation of measured expressions and split boundaries, CPU only."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.volumetric.train.angular import Observations, constrained_basis, mobile_indices, rows
from gaussian_head_actor.volumetric.train.data import SplitSpec


def test_only_restored_mobile_tissue():
    parts = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 0])
    mobile = torch.ones_like(parts, dtype=torch.bool)
    mobile[-1] = False
    assert mobile_indices(parts, mobile).tolist() == [0, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        mobile_indices(parts, mobile[:-1])
    with pytest.raises(ValueError):
        mobile_indices(parts, mobile.float())


def test_angular_constraint_shields_observed_rays_preserves_nullspace():
    gen = torch.Generator().manual_seed(412)
    dtype = torch.float64
    rays = torch.randn((4, 7, 16), generator=gen, dtype=dtype)
    scale = torch.linspace(1, 0.65, 16, dtype=dtype)
    design = rays * scale
    gram = design.mT @ design / 7.0
    eye = torch.eye(16, dtype=dtype).expand(4, -1, -1)
    proj = constrained_basis(gram, scale, strength=1200)
    v = proj / scale[None, :, None]
    torch.testing.assert_close((eye + 1200 * gram) @ v, eye)
    torch.testing.assert_close(v, v.mT)
    null = torch.linalg.svd(design)[2].mT[:, :, 7:]
    torch.testing.assert_close(v @ null, null)
    assert (rays @ proj).norm() < (rays * scale).norm() * 0.01
    with pytest.raises(ValueError):
        constrained_basis(gram, scale, strength=float("nan"))
    with pytest.raises(ValueError):
        constrained_basis(gram, scale * 0)
    with pytest.raises(ValueError):
        constrained_basis(gram[:, :3], scale)
    with pytest.raises(ValueError):
        constrained_basis(gram * float("nan"), scale)


def _synthetic():
    def cameras(count):
        return {"W": np.repeat(np.eye(4)[None], count, 0)}

    split = SplitSpec(3, (1,), ((0, 4),), (((2, 3),),))
    fits = [None] + [dict(cameras(6), valid=np.array([1, 0, 1, 1, 1, 1]), K=i * np.eye(3))
                     for i in range(1, 5)]
    frames = np.arange(7, dtype=np.uint8).reshape(7, 1, 1, 1)
    scene = dict(cameras(3), K=np.array([i * np.eye(3) for i in (7, 8, 9)]))
    seq = SimpleNamespace(split=split, fits=fits, scene=scene, source=frames, dyn_size=4,
                          raw=cameras(4), held=[None] + [frames[:6] + i * 10 for i in range(1, 5)])
    poses = dict(e_dyn=torch.arange(4), g_dyn=torch.arange(4) + 4,
                 stereo_e={1: 11, 2: 22, 3: 33, 4: torch.arange(6) + 40},
                 stereo_g={1: 15, 2: 25, 3: 35, 4: torch.arange(6) + 50})
    return seq, SimpleNamespace(P=poses, e0=-1, eye0=-2, x=torch.zeros(3))


def test_angular_original_indices_only_and_no_check_images():
    seq, material = _synthetic()
    obs = Observations(seq, material)
    assert obs.ids[0].tolist() == [0, 1, 3]
    assert obs.ids[5].tolist() == [0, 2]
    assert obs.ids[4].tolist() == [0, 2, 3, 5]
    for k, i, e, g, lens, pixel in [(4, 5, 45, 55, 4, 45), (3, 2, 33, 35, 3, 32),
                                    (0, 3, 3, 7, 7, 3), (5, 2, -1, -2, 9, 6)]:
        expr, gaze, w, intrinsics, target = obs.sample(k, i)
        assert (int(expr), int(gaze), int(intrinsics[0, 0])) == (e, g, lens)
        assert target.item() == pytest.approx(pixel / 255)
        torch.testing.assert_close(w, torch.eye(4))
    for key, i in [(0, 2), (1, 1), (2, 4), (3, 4), (4, 4), (5, 1), (8, 1)]:
        with pytest.raises(ValueError, match="outside training"):
            obs.sample(key, i)
    seq.raw["K"] = np.repeat(np.eye(3)[None], 3, 0)
    with pytest.raises(ValueError, match="camera table"):
        Observations(seq, material)
    seq.fits[1]["valid"][:] = 0
    with pytest.raises(ValueError, match="nonempty"):
        rows(seq)
    seq.fits.pop()
    with pytest.raises(ValueError, match="four"):
        rows(seq)
