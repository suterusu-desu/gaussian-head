"""CPU regressions for cloud growth, parent fitting and volumetric restoration."""

from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw import field_train
from gaussian_head_actor.raw.field_attach import _inside, _lid_radiance, _photo, _sample
from gaussian_head_actor.raw.field_cloud import _grow, read_scene, write_npz
from gaussian_head_actor.raw.field_delta import BlockDiagonalDeltas
from gaussian_head_actor.raw.field_densify import BindingDensifier
from gaussian_head_actor.raw.field_model import SurfHeadAvatar, deform_2d_surfels_exact
from gaussian_head_actor.raw.field_train import DatasetBank, _save, load_stage1_into_model
from gaussian_head_actor.volumetric import base_rig
from gaussian_head_actor.volumetric.train.canonical_stage import seed_canonical
from gaussian_head_actor.volumetric.train.data import SplitSpec


def test_occluded_lids_cannot_inherit_sclera_or_cross_sides():
    points = np.zeros((9, 3))
    points[4:, 0] = 10
    lid = np.arange(9) < 8
    exterior = lid & (np.arange(9) % 4 != 3)
    weight = np.full((9, 1), 2.0)
    total = np.ones_like(points) * 2
    total[:3] = [1.0, .8, .7]
    total[4:7] = [.8, .6, .5]
    color = np.ones_like(total)
    _lid_radiance(points, color, lid, exterior, total, weight)
    np.testing.assert_allclose(color[3], [.5, .4, .35])
    np.testing.assert_allclose(color[7], [.4, .3, .25])
    assert (color[8] == 1.).all()
    with pytest.raises(ValueError, match="lid support"):
        _lid_radiance(points, color, lid, exterior, total, weight * 0)


def test_scene_uses_mm_and_single_calibration(tmp_path):
    path = tmp_path / "scene.npz"
    frames = tmp_path / "n.npy"
    W = np.eye(4)[None]
    W[:, 2, 3] = 1100.0
    write_npz(
        path, W=W, K=np.eye(3), xyz=np.ones((6, 3)), rgb=np.zeros((6, 3), np.uint8)
    )
    np.save(frames, np.zeros((1, 720, 720, 3), np.uint8))
    w, k, x, c, im = read_scene(path, frames)
    assert w[0, 2, 3] == 1100 and k.shape == (1, 3, 3) and x.shape == c.shape == (6, 3)
    assert im.dtype == np.uint8
    with pytest.raises(ValueError, match="Invalid array"):
        write_npz(path, x=np.array([np.inf]))
    assert np.load(path)["W"][0, 2, 3] == 1100


def test_free_split_conserves_center_and_inherits_optimizer():
    params = [
        torch.zeros(6, 3),
        torch.tensor([[1.0, 0, 0, 0]]).repeat(6, 1),
        torch.tensor([[0.001, 0.004, 0.002]]).repeat(6, 1).log(),
        torch.zeros(6),
        torch.zeros(6, 3),
    ]
    opt = torch.optim.Adam([{"params": [t.requires_grad_()]} for t in params], lr=0)
    sum(t.sum() for t in params).backward()
    opt.step()
    old = params[0]
    moments = opt.state[old]["exp_avg"].clone()
    scores = torch.ones(6, 2)
    scores[2, 0] = 10
    scores[-1] = 0.0
    _grow(params, opt, scores, 6)
    assert all(g["params"][0] is t for g, t in zip(opt.param_groups, params))
    assert old not in opt.state
    assert params[0].shape == (6, 3)
    assert params[0][-1, 1] > 0.001 and params[0][-1, 0] == params[0][-1, 2] == 0
    torch.testing.assert_close((params[0][2] + params[0][-1]) * 0.5, old[2])
    torch.testing.assert_close(opt.state[params[0]]["exp_avg"][:-1], moments[:5])
    assert opt.state[params[0]]["exp_avg"][-1].abs().max() == 0


def test_material_area_sampling_and_visible_projection():
    tri = np.array(
        [
            [[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0]],
            [[0.0, 0, 1], [3.0, 0, 1], [0, 1.0, 1]],
        ]
    )
    ids, bary = _sample(tri, np.arange(2), 400, np.random.default_rng(5))
    assert np.bincount(ids).tolist() == [100, 300]
    assert (bary >= 0).all()
    np.testing.assert_allclose(bary.sum(1), 1.0, atol=1e-6)
    im = np.zeros((4, 4, 3), np.uint8)
    im[1, 1] = 255
    rgb, ok, uv = _photo(
        np.array([[0.5, 0.5, 1.0], [2.0, 2.0, 1.0], [0.0, 0.0, -1.0]]),
        np.eye(4),
        np.eye(3),
        im,
    )
    polygon = np.array([[0.0, 0], [1.0, 0], [1.0, 1], [0, 1.0]])
    assert (ok & _inside(uv, polygon)).tolist() == [True, False, False]
    np.testing.assert_allclose(rgb[0], 0.25)


def test_circular_tangents_have_finite_gradients_and_world_caps():
    j = torch.eye(3).repeat(2, 1, 1)
    j[1, 0, 0] = 9
    j.requires_grad_()
    x = torch.ones(2, 3)
    t = torch.tensor([[1.0, 2.0, 3.0]]).repeat(2, 1)
    s = torch.full((2, 2), 0.5, requires_grad=True)
    p, q, size, n, _ = deform_2d_surfels_exact(
        j, x, t, torch.eye(3).repeat(2, 1, 1), s, torch.tensor([1.0, 0.81])
    )
    torch.testing.assert_close(p[0], t[0] + x[0])
    torch.testing.assert_close(size[1, 0], torch.tensor(0.81))
    (p.sum() + q.sum() + size.sum() + n.sum()).backward()
    assert j.grad.isfinite().all() and s.grad.isfinite().all()


def test_train_split_excludes_validation_frames_and_adjacent_pose_gradients(
    tmp_path, monkeypatch
):
    # Broadcast synthetic RGB arrays so this test allocates no large video files.
    n, d = 361, 1152
    W = np.tile(np.eye(4), (d, 1, 1))
    K = np.eye(3)
    xy = np.zeros((d, 478, 2), "f")
    data = {
        "scene.npz": {"W": W[:n], "K": K},
        "aligned.npz": {
            "W": W,
            "K": K * 2,
            "e": np.zeros((d, 383)),
            "look": np.zeros((d, 2)),
        },
        "features.npz": {"xy": xy},
        "training.npy": np.broadcast_to(np.uint8(1), (d + n, 720, 720, 3)),
    }
    for k in range(1, 5):
        data[f"matte{k}.npy"] = data["training.npy"][:9]
        data[f"fit{k}.npz"] = {
            "W": W[:9],
            "K": K,
            "valid": np.ones(9, bool),
            "xy": xy[:9],
            "u": np.zeros(385 if k < 4 else (9, 385)),
        }
    from contextlib import nullcontext

    data["scene.npz"] = nullcontext(data["scene.npz"])
    monkeypatch.setattr(np, "load", lambda path, *args, **kwargs: data[path.name])
    bank = DatasetBank(tmp_path, "cpu")
    split = SplitSpec()
    assert not split.dyn_check()[bank.key_ids].any()
    assert not split.dyn_check()[bank.macro_ids].any()
    for k, j in ((0, 21), (5, 31), (2, 3), (4, 3)):
        with pytest.raises(ValueError, match="validation"):
            bank.get_sample(k, j)
    assert bank.get_sample(0, 0)[3][0, 0].item() == 2
    with torch.no_grad():
        bank.e_dyn[20] = 1.0
    bank.rig_reg(0, 20).backward()
    assert not bank.e_dyn.grad[21].any()


def test_landmark_loss_vanishes_on_the_measured_neutral_not_on_the_detector_bias():
    from gaussian_head_actor.volumetric.train.losses import glr729_reprojection_loss

    bank = object.__new__(DatasetBank)
    bank.has_glr, bank.take_ends = True, np.array(SplitSpec().segments)[:, 1]
    bank.glr_rest = torch.arange(6.0)[:, None, None] * torch.tensor([0.0, 1.0, 0.0]).expand(6, 6, 3)
    vertices = torch.tensor([[x, y, 900.0] for x in (-30.0, 30.0) for y in (-20.0, 0.0, 40.0)])
    K, W = torch.tensor([[2000.0, 0, 360], [0, 2000, 360], [0, 0, 1]]), torch.eye(4)

    def photo(row):
        """The detector sees each take of the same neutral face displaced in its own way."""
        uv = (vertices + bank.glr_rest[row]) @ K.T
        return uv[:, :2] / uv[:, 2:]

    bank.dyn_glr_ok = np.ones(1152, bool)
    bank.dyn_glr_xy = torch.stack([photo(r) for r in range(5)]).repeat_interleave(
        torch.tensor([192, 240, 240, 240, 240]), 0
    )
    bank.dyn_glr_sig = torch.ones(1152, 6)
    bank.stereo_glr = {k: (photo(5)[None], torch.ones(1, 6), [True]) for k in (1, 2, 3, 4)}
    for k, i in ((0, 0), (0, 191), (0, 192), (0, 1151), (1, 0), (4, 0)):
        xy, sigma, rest = bank.get_glr(k, i)
        args = vertices, W, K, torch.arange(6), torch.ones(6), xy, sigma
        assert glr729_reprojection_loss(*args, rest=rest) < 1e-6
        if rest.any():
            assert glr729_reprojection_loss(*args) > 1e-4
    assert bank.get_glr(5, 0) == (None, None, None)


def _parent_fixture():
    centers = np.array(
        [
            [0, -46, -60],
            [14, 0, -88],
            [-14, 0, -88],
            [0, 73, -84],
            [16, 0, -90],
            [16, 0, -91],
            [0, -12, -60],
            [2, 50, -80],
            [4, -80, -25],
        ],
        "f",
    )
    n = len(centers)
    faces = np.arange(n * 3).reshape(n, 3)
    rig = SimpleNamespace(
        device=torch.device("cpu"),
        F_np=faces,
        V_rest_np=np.repeat(centers, 3, axis=0),
        G=defaultdict(lambda: np.zeros(n * 3, bool)),
        J_rest_np=np.zeros((4, 3), "f"),
        tri_part_np=np.array([0, 2, 3, 11, 6, 7, 0, 0, 1]),
        n_c=torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1),
        k_c=torch.ones(n),
        R_c=torch.eye(3).repeat(n, 1, 1),
        T_c=torch.from_numpy(centers),
    )
    rig.G["forehead_region"][faces[6]] = True
    scales = np.full((n, 3), 0.2, "f")
    scales[-1] = [0.12, 0.23, 3.75]
    field = {
        "x": centers,
        "q": np.tile(np.array([1.0, 0, 0, 0], "f"), (n, 1)),
        "s": scales,
        "o": np.full(n, 0.6, "f"),
        "c": np.full((n, 3), 0.51, "f"),
        "H": np.zeros((n, 15, 3), "f"),
        "face": np.arange(n),
        "count": np.int64(n - 1),
        "kind": np.array([0, 1, 1, 8, 3, 4, 0, 0, 0]),
    }
    return rig, field


@pytest.mark.parametrize("volumetric,predicted", [(False, False), (True, True)])
def test_parent_densification_checkpoint_roundtrip_keeps_free_hair(tmp_path, volumetric, predicted):
    rig, field = _parent_fixture()
    model = SurfHeadAvatar(rig, field, volumetric=volumetric)
    n = len(model.binding)
    opt = torch.optim.Adam(model.parameters(), lr=0.0)
    densify = BindingDensifier(model, max_splats=n + 1)
    densify.grad2d_sum[1] = 1
    densify.grad2d_cnt[1] = 3
    stats = densify.step(opt)
    assert stats["n_dup"] == 1 and len(model.binding) == n + 1
    assert model.binding[-1] == model.binding[1]
    assert torch.where(model.part_id == base_rig.PART_HAIR)[0].numel() == 1
    assert 0 in model.hair_idx  # bright forehead point above the brow zone
    deltas = BlockDiagonalDeltas(model)
    bank = SimpleNamespace(
        predicted=predicted, dev=rig.device, closure_hash=None,
        e_dyn=torch.zeros(1, 383),
        g_dyn=torch.zeros(1, 2),
        stereo_e={k: torch.zeros(383) for k in range(1, 5)},
        stereo_g={k: torch.zeros(2) for k in range(1, 5)},
    )
    write_npz(tmp_path / "field.npz", **field)
    _save(tmp_path / "stage1.pt", model, bank)
    restored = SurfHeadAvatar(rig, field, volumetric=volumetric)
    with pytest.raises(ValueError, match="pose source"):
        load_stage1_into_model(restored, SimpleNamespace(predicted=not predicted), tmp_path / "stage1.pt")
    with pytest.raises(ValueError, match="rasterizer"):
        load_stage1_into_model(SurfHeadAvatar(rig, field, volumetric=not volumetric), bank, tmp_path / "stage1.pt")
    with pytest.raises(ValueError, match="measured closure"):
        load_stage1_into_model(restored, SimpleNamespace(predicted=predicted, closure_hash="changed"), tmp_path / "stage1.pt")
    load_stage1_into_model(restored, bank, tmp_path / "stage1.pt")
    assert torch.equal(restored.binding, model.binding)
    if volumetric:
        np.testing.assert_array_equal(restored.free_scales, field["s"][-1:])
    _save(tmp_path / "stage2.pt", model, bank, deltas)
    ckpt = torch.load(tmp_path / "stage2.pt", weights_only=True, map_location="cpu")
    parent = base_rig.BaseAvatarState(rig, ckpt, "cpu", training=True)
    loaded = base_rig.BlockDiagonalDeltas(ckpt["deltas"], "cpu")
    assert all(
        torch.count_nonzero(t) == 0
        for t in loaded.evaluate(torch.zeros(383), len(model.binding))[:4]
    )
    cloud = seed_canonical(parent, tmp_path / "field.npz")
    for key, t in zip("xqsocH", cloud):
        np.testing.assert_array_equal(t[parent.part_id == 1].numpy(), field[key][-1:])


def test_neck_volume_preserves_transmittance_at_the_junction():
    from gaussian_head_actor.volumetric.train.freespace import _cervical_share, _share_opacity

    weights = np.array([0, 0.42, 0.56, 0.70, 1], "f")
    triangles = np.array([[0, 1, 2], [2, 3, 4]])
    face = np.array([0, 0, 0, 1, 1, 1])
    bary = np.tile(np.eye(3, dtype="f"), (2, 1))
    share = _cervical_share(weights, triangles, face, bary)
    np.testing.assert_allclose(share, [0, 0, .5, .5, 1, 1], atol=1.e-6)
    alpha = np.array([.81, .9, .81, .07, .001, 1], "f")
    measured = _share_opacity(alpha, share)
    bound = _share_opacity(alpha, 1 - share)
    np.testing.assert_allclose((1.0 - measured) * (1.0 - bound), 1.0 - alpha, atol=1.e-6)
    np.testing.assert_array_equal(measured[:2], 0.0)
    np.testing.assert_array_equal(bound[-2:], 0.0)


def test_guided_densification_holds_the_budget_and_covers_every_face():
    rig, field = _parent_fixture()
    copies = 5
    n = int(field["count"])
    ids = np.r_[np.repeat(np.arange(n), copies), n]
    field = {k: v if k == "count" else v[ids] for k, v in field.items()}
    field["count"] = np.int64(n * copies)
    model = SurfHeadAvatar(rig, field, volumetric=True)
    total = len(model.binding)
    model.glossy = model.part_id == base_rig.PART_SKIN
    before = torch.bincount(model.binding, minlength=len(rig.F_np))
    parts = torch.bincount(model.part_id, minlength=13)
    fixed = [(model.part_id == p) for p in (base_rig.PART_HAIR, base_rig.PART_CORNEA)]
    static = [model.mu_local[m].detach().clone() for m in fixed]
    opt = torch.optim.Adam(model.parameters(), lr=0.0)
    sum(p.sum() for p in model.parameters()).backward()
    opt.step()
    asked = {}

    def redundant(eligible):
        asked["donors"] = eligible.clone()
        return eligible

    def sources(gradient, count, eligible):
        ids = torch.where(eligible)[0]
        asked["count"] = count
        return ids[torch.arange(count) % len(ids)][:count].unique()

    moved = []
    guide = SimpleNamespace(redundant=redundant, sources=sources, reset=lambda count: asked.update(reset=count),
                            volume=SimpleNamespace(relocate=lambda: moved.append(1)))
    densify = BindingDensifier(model, max_splats=total, guide=guide)
    densify.grad2d_cnt += 3
    stats = densify.step(opt)
    # Donors are outer tissue alone, and one splat survives on every face that had any.
    assert set(model.part_id.unique().tolist()) == set(torch.where(parts)[0].tolist())
    assert asked["donors"].sum() < total and stats["n_pruned"] == asked["count"]
    after = torch.bincount(model.binding, minlength=len(rig.F_np))
    assert ((before > 0) == (after > 0)).all()
    assert len(model.binding) == asked["reset"] <= total and moved == [1]
    # The flag that lets a splat change with the view follows its copies.
    assert torch.equal(model.glossy, model.part_id == base_rig.PART_SKIN)
    for part, old in zip((base_rig.PART_HAIR, base_rig.PART_CORNEA), static):
        torch.testing.assert_close(model.mu_local[model.part_id == part].detach(), old)
    for p in (model.mu_local, model.op_logit):
        assert len(opt.state[p]["exp_avg"]) == len(model.binding)
    assert model.mu_local.isfinite().all() and model.op_logit.isfinite().all()


def test_face_cover_keeps_the_most_opaque_splat():
    rig, field = _parent_fixture()
    ids = np.r_[np.repeat(np.arange(8), 3), 8]
    field = {k: v if k == "count" else v[ids] for k, v in field.items()}
    field["count"] = np.int64(24)
    field["o"] = np.linspace(0.1, 0.9, len(ids)).astype("f")
    model = SurfHeadAvatar(rig, field, volumetric=True)
    keep = BindingDensifier(model)._cover_faces(torch.zeros(len(model.binding), dtype=torch.bool))
    for face in model.binding.unique():
        rows = torch.where(model.binding == face)[0]
        kept = rows[keep[rows]]
        assert len(kept) == 1 and model.op_logit[kept] == model.op_logit[rows].max()


def test_lining_that_comes_through_the_cheek_is_hidden_but_not_between_the_lips():
    # A square of cheek at z = -10 facing the camera, and lips beside it.
    v = torch.tensor([[0.0, 0, -10], [10, 0, -10], [10, 10, -10], [0, 10, -10], [20, 0, -10], [20, 10, -10]])
    faces = torch.tensor([[0, 2, 1], [0, 3, 2], [1, 5, 4], [1, 2, 5]])
    rig = SimpleNamespace(F=faces, tri_part=torch.tensor([base_rig.PART_SKIN] * 2 + [base_rig.PART_LIP_UPPER] * 2))
    sock, skin = base_rig.PART_MOUTH_SOCK, base_rig.PART_SKIN
    x = torch.tensor([[4.0, 6, -8], [6, 4, -8], [16, 5, -8], [5, 5, -9.9]])

    def forward_field(e, g, W):
        moved = x.clone()
        moved[1:3, 2] -= 3.0 * e[0]  # the open jaw pushes these two forward
        return moved, None, None, None, None, v, None

    model = SimpleNamespace(rig=rig, part_id=torch.tensor([sock, sock, sock, skin]), forward_field=forward_field,
                            op_logit=torch.nn.Parameter(torch.ones(4)))
    bank = SimpleNamespace(e_dyn=torch.zeros(48, 383), g_dyn=torch.zeros(48, 2), W_dyn=torch.eye(4).expand(48, 4, 4))
    assert field_train.hide_lining(model, bank).tolist() == []
    bank.e_dyn[24, 0] = 1.0
    assert field_train.hide_lining(model, bank).tolist() == [1]
    assert model.op_logit.sigmoid()[1] < 1e-4
    assert model.op_logit[[0, 2, 3]].tolist() == [1.0, 1.0, 1.0]
