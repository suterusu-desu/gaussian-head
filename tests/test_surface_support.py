import torch

from gaussian_head_actor.volumetric.surface_support import coverage, inside_surface, rigid_slivers


def test_taper_retains_anterior_folds_and_protects_neck():
    pos = torch.tensor([[5., 94., -84.], [30., 60., -75.], [45., 92., -46.],
                        [45., 86., -16.], [-43., 106., 0.], [40., 125., -67.]])
    weights = coverage(pos).flatten()
    assert weights[:2].tolist() == [1., 1.]
    assert 0 < weights[2] < 1
    assert not weights[3:].any()


def test_pale_sheet_excludes_filament_fringe_and_moving_skin():
    pos = torch.tensor([[56., 49., -68.]]).repeat(5, 1)
    pos[1, 1] = -42.
    scales = torch.tensor([[1.7, 4.6, .012]]).repeat(5, 1)
    scales[2, 0] = .05
    color = torch.tensor([[.40, .29, .25]]).repeat(5, 1)
    color[3] *= .2
    fixed = torch.tensor([True] * 4 + [False])
    assert rigid_slivers(pos, scales, color, fixed).tolist() == [True] + [False] * 4


def test_root_tuck_uses_variance_along_normal_without_moving_open_mouth():
    pos = torch.tensor([[1., 0., 0.], [-5., 0., 0.], [1., 0., 0.]], requires_grad=True)
    normal = torch.tensor([[1., 0., 0.]]).expand_as(pos)
    cov = torch.diag(torch.tensor([.04, 2., 4.])).expand(3, 3, 3)
    result = inside_surface(pos, cov, pos.detach() * 0., normal, torch.tensor([1., 1., 0.]))
    torch.testing.assert_close(result[:, 0], torch.tensor([-1.05, -5., 1.]))
    torch.testing.assert_close(result[:, 1:], pos[:, 1:])
    result.sum().backward()
    assert torch.isfinite(pos.grad).all()


def test_crown_shell_rejects_missing_contact_or_incomplete_arch():
    from types import SimpleNamespace

    import numpy as np
    import pytest

    from gaussian_head_actor.volumetric.crown_shell import CrownShell, shell

    with pytest.raises(ValueError, match="contact"):
        CrownShell(SimpleNamespace())
    teeth = np.ones(3, dtype=bool)
    rig = SimpleNamespace(F_np=np.array([[0, 1, 2]]), V_rest_np=np.eye(3),
                          G={"teeth": teeth, "upper_teeth_and_gums": teeth})
    with pytest.raises(ValueError, match="sixteen"):
        shell(rig, "upper")


def test_forehead_child_does_not_inherit_mobile_parent():
    from types import SimpleNamespace

    from gaussian_head_actor.volumetric.shared_skin import SharedSkin

    skin = SimpleNamespace(mask=torch.tensor([True, True]), mobility=torch.tensor([[0.], [1.]]),
                           skin=torch.arange(2), shade=lambda *_: torch.zeros(2, 3))
    ones = torch.ones(2, 3)
    extra = (ones, ones, ones, ones[:, 0], ones)
    _, (pos, rotation, size, color) = SharedSkin.transport(skin, extra, (ones,) * 4, None, None)
    for field in (pos, rotation):
        assert not field[0].any() and field[1].eq(1).all()
    assert not size.any() and not color.any()


def test_lateral_lining_above_gum_line_is_buried_but_center_stays_free():
    from types import SimpleNamespace

    import numpy as np

    from gaussian_head_actor.volumetric.surface_support import RootContact

    x = torch.tensor([[26., 70., -85.], [4., 70., -85.], [25., 70., -85.],
                      [6., 80., -85.], [25., 80., -85.]])
    rig = SimpleNamespace(contact=SimpleNamespace(skin=torch.arange(5)),
                          G={"gums": np.array([False, False, False, True, False])},
                          F_np=np.repeat(np.arange(5)[:, None], 3, axis=1), V_rest=x)
    contact = RootContact(SimpleNamespace(r=rig, x=x, b=torch.arange(5),
                                          part=torch.tensor([8, 8, 5, 10, 10])))
    assert contact.roots.tolist() == [0, 3]
    assert contact.weight.tolist() == [1., 1.]


def test_retracted_lip_cannot_eject_lining_out_of_the_face():
    from types import SimpleNamespace

    from gaussian_head_actor.volumetric.surface_support import RootContact

    surface = torch.tensor([[35., 70., -71.]]).repeat(4, 1)
    pos = surface[:1].clone()
    state = (pos, torch.eye(3)[None])
    roots = object.__new__(RootContact)
    roots.roots = torch.tensor([0])
    roots.area = torch.arange(4)
    roots.weight = torch.ones(1)
    normal = torch.tensor([[0., 0., 1.]]).expand_as(surface)
    roots.contact = SimpleNamespace(sign=1., _normals=lambda v: normal)
    torch.testing.assert_close(roots.apply(surface, state)[0], pos)
    roots.contact.sign = -1.
    assert roots.apply(surface, state)[0][0, 2] > pos[0, 2]
