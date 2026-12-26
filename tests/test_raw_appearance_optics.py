"""Exercise the full CPU optical chain through material radiance, before CUDA rasterization."""

from types import SimpleNamespace as Obj

import numpy as np
import torch

from gaussian_head_actor.raw.appearance_eyes import _mount_directional, _parameters
from gaussian_head_actor.volumetric.base_rig import (
    CORNEAL_APEX_INDEX,
    LIMBUS_POINT_INDEX,
    SCLERA_SIDE_INDICES,
)
from gaussian_head_actor.volumetric.optics import (
    Reflection,
    ScleraNetwork,
    attach_lens,
    material_radiance,
)


def _fixture(root):
    v = np.zeros((17821, 3), "f")
    rims, globe = [], []
    for i, side in enumerate(("right", "left")):
        x = 5. + (i * 2 - 1) * 31
        v[list(SCLERA_SIDE_INDICES[side])] = [[x - 12, 0, -52], [x + 12, 0, -52]]
        v[CORNEAL_APEX_INDEX[side]] = [x, 0, -65]
        v[LIMBUS_POINT_INDEX[side]] = [x + 5.5, 0, -63]
        pair = []
        for k in (0, 1):
            ids = torch.arange(9) + i * 18 + k * 9
            v[ids, 0] = np.linspace(x - 9, x + 9, 9)
            v[ids, 1] = 4. * (2 * k - 1)
            v[ids, 2] = -63
            pair.append(ids)
        rims.append(pair)
        globe.extend([[x + y, 1., -63] for y in np.linspace(-8, 8, 12)])
    r = Obj(device="cpu", V_rest=torch.from_numpy(v), V_rest_np=v, eye_rim_tensors=rims)
    cloud = torch.tensor(np.vstack([globe, v[:36]]), dtype=torch.float32)
    ctx = Obj(resolve_calibration=lambda k, *a, **kw: root / (k + ".npz"))
    a = Obj(r=r, x=cloud, c=torch.full_like(cloud, .4), I=torch.eye(3), ctx=ctx,
            part=torch.tensor([6] * 24 + [0] * 36), globe=torch.arange(24),
            eye_r=torch.arange(12), eye_l=torch.arange(12, 24))
    np.savez(root / "ocular_pigment.npz", ids=np.arange(24), measured=np.full((24, 5), .5, "f"))
    np.savez(root / "ocular_beam.npz", coeff=np.zeros((400, 2), "f"))
    np.savez(root / "ocular_beam_trust.npz", factor=np.eye(400, dtype="f"))
    state = {k: u.numpy() for k, u in ScleraNetwork().state_dict().items()}
    np.savez(root / "ocular_irradiance.npz", index=np.arange(24), confidence=np.ones((24, 1), "f"), **state)
    net = torch.nn.Module()
    net.A, net.fmt = a, {}
    net.reflection = Reflection(a)
    return attach_lens(net)


def test_measured_pigment_material_angular_and_lid_gradients(tmp_path):
    net = _fixture(tmp_path)
    a = net.A
    w = torch.eye(4)
    w[2, 3] = 300.
    k = torch.tensor([[196., 0., 32.], [0., 196., 32.], [0., 0., 1.]])
    field = (a.x, torch.eye(3).repeat(len(a.x), 1, 1), torch.full((len(a.x),), .3), a.c)
    _mount_directional(net, np.full((1, 3, 36, 36), -2., "f"))
    net.requires_grad_(False)
    params = [p.requires_grad_() for group, _ in _parameters(net, True) for p in group]
    assert len(params) == len({id(p) for p in params})
    field, lens_reg = net.lens(*field, a.r.V_rest, w)
    (x, cov, o, c), lid_reg = net.lid_field(*field, a.r.V_rest)
    color, reflection_reg = net.reflection(x, a.r.V_rest, w, c)
    geo, emission, weights = net.reflection.packet
    assert weights.shape == (24, 2)
    transport = torch.zeros(64, 64, 2)
    transport[32, 8, 0] = transport[32, 57, 1] = .8
    radiance = material_radiance(transport, w, k, geo, emission)
    loss = (lens_reg + lid_reg + reflection_reg + color.mean() + o.mean() + x.mean() + cov.mean()
            + radiance.square().sum())
    assert torch.isfinite(loss)
    loss.backward()
    for p in (net.lens.ocular, net.lid_field.common, net.reflection.pigment.adjust):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
