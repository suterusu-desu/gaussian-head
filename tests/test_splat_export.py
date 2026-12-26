import json
import struct
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from gaussian_head_actor.raw import field_model
from gaussian_head_actor.raw.volume_parent import thickness
from gaussian_head_actor.volumetric import base_rig
from gaussian_head_actor.volumetric import splat_export as export

FLIP = export.FLIP


def head(count=400):
    """A closed bumpy mesh with trained-looking splats, in the terms of the trainer."""
    rng = np.random.default_rng(4)
    v = rng.normal(size=(90, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    f = ConvexHull(v).simplices.astype(np.int64)
    inward = (
        np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]) * v[f].mean(1)
    ).sum(1) < 0
    f[inward] = f[inward][:, ::-1]
    v = (v * [70, 100, 85] * rng.uniform(0.95, 1.05, (90, 1))).astype("f")
    rig = SimpleNamespace(
        device="cpu",
        F_np=f,
        F=torch.from_numpy(f),
        V_rest_np=v,
        W_lbs_np=np.tile([[0.2], [0.8], [0], [0]], (1, 90)).astype("f"),
        J_rest_np=np.array([[0, 90, 0], [0, 40, 0], [30, 0, -60], [-30, 0, -60]], "f"),
        tri_part_np=(v[f].mean(1)[:, 1] < 0).astype(int) * 4,
    )
    frames = MethodType(base_rig.OfficialGNMRig.triangle_frames, rig)
    rig.triangle_frames = frames
    E, rig.T_c, rig.k_c, _ = frames(torch.from_numpy(v))
    rig.E_c_inv = torch.linalg.inv(E)
    rig.R_c = torch.from_numpy(export.triangle_frames(v, f)[1]).float()
    near = np.arange(len(f))[:, None].repeat(6, 1)
    mask = np.zeros((len(f), 6), "f")
    mask[:, 0] = 1
    for i in range(len(f)):
        other = [j for j in range(len(f)) if len(set(f[i]) & set(f[j])) == 2]
        other = [j for j in other if rig.tri_part_np[j] == rig.tri_part_np[i]]
        near[i, 1 : 1 + len(other)], mask[i, 1 : 1 + len(other)] = other, 1
    rig.nbr_idx_np, rig.nbr_mask_np = near, mask
    rig.nbr_idx, rig.nbr_mask = torch.from_numpy(near), torch.from_numpy(mask)

    t = rng.integers(0, len(f), count)
    part = np.where(rng.random(count) < 0.2, base_rig.PART_HAIR, rig.tri_part_np[t])
    draw = lambda *shape, s=1.0: torch.from_numpy(rng.normal(0, s, shape)).float()
    hair = torch.from_numpy(np.flatnonzero(part == base_rig.PART_HAIR))
    model = SimpleNamespace(
        rig=rig,
        binding=torch.from_numpy(t),
        part_id=torch.from_numpy(part),
        mu_local=draw(count, 3, s=0.05),
        q_local=torch.nn.functional.normalize(draw(count, 4), dim=1),
        log_s_local=draw(count, 2, s=0.4) - 4,
        op_logit=draw(count),
        sh0=draw(count, 1, 3) + 1.5,
        shN=draw(count, 15, 3, s=0.1),
        jbs_self_logit=torch.tensor(2.2),
        hair_idx=hair,
        hair_neck_w=torch.linspace(0, 1, len(hair)),
        free_idx=hair,
        free_scales=draw(len(hair), 3).exp(),
        max_scale_tbl=field_model.MAX_WORLD_SCALE_MM,
        max_def_scale_tbl=torch.full((13,), 2.0),
    )
    return model


def describe(model, **material):
    splats, carrier = export.from_model(model)
    parts, tissues = ([f"{k} {i}" for i in range(13)] for k in ("part", "tissue"))
    if "corners" in material:
        material["corners"] = carrier["faces"][splats["triangle"]]
    return export.describe(splats | material, carrier, parts=parts, tissues=tissues)


def material(n):
    rng = np.random.default_rng(1)
    channels = {
        k: rng.random((n, w) if w > 1 else n).astype("f")
        for k, w in export.MATERIAL.items()
    }
    bary = rng.dirichlet(np.ones(3), n).astype("f")
    return channels | {"kind": np.arange(n) % 9, "corners": None, "bary": bary}


def test_file_round_trip_keeps_every_channel_and_the_contract(tmp_path):
    model = head()
    out = describe(model, **material(400))
    export.write_glb(tmp_path / "head.glb", *out)
    back = export.read_glb(tmp_path / "head.glb")
    for ours, theirs in zip(out[:2], back[:2]):
        assert list(ours) == list(theirs)
        for name in ours:
            np.testing.assert_array_equal(
                np.asarray(ours[name], theirs[name].dtype), theirs[name]
            )
    np.testing.assert_array_equal(back[2], model.rig.F_np)
    assert export.check(*back) == [] and back[3]["material"]
    data = (tmp_path / "head.glb").read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20 : 20 + size])
    points = document["meshes"][0]["primitives"][0]
    assert points["mode"] == 0 and len(data) % 4 == 0
    assert points["extensions"]["KHR_gaussian_splatting"]["kernel"] == "ellipse"
    for view in document["bufferViews"]:
        assert view["byteOffset"] % 4 == 0 and view.get("byteStride", 4) % 4 == 0


@pytest.mark.parametrize(
    "name,change,reason",
    [
        ("KHR_gaussian_splatting:OPACITY", lambda v: v * 0 + 1.5, "opacity"),
        ("_SPLAT_ID", lambda v: v * 0, "numbers repeat"),
        ("_LOCAL_POSITION", lambda v: v + 0.01, "attachment"),
        ("_TRIANGLE", lambda v: v * 0 + 60000, "carrier mesh"),
        ("NORMAL", lambda v: np.roll(v, 1, 1), "orthogonal"),
        ("_ROUGHNESS", lambda v: v - 2, "_ROUGHNESS"),
        ("_TISSUE", lambda v: v + 99, "unknown tissue"),
        ("_FRAME_WEIGHTS", lambda v: v * 2, "frame weights"),
        ("_FRAME_CORNERS", lambda v: v[:, ::-1], "does not follow"),
        ("_FRAME_CORNERS", lambda v: v * 0 + 60000, "outside the carrier"),
        ("POSITION", lambda v: v * np.nan, "finite"),
    ],
)
def test_check_names_what_is_wrong(name, change, reason):
    table, mesh, faces, contract = describe(head(), **material(400))
    table[name] = change(table[name])
    assert any(reason in line for line in export.check(table, mesh, faces, contract))


def test_frame_of_the_material_follows_the_posed_carrier():
    table, mesh, faces, contract = describe(head(), **material(400))
    assert contract["frame"] == "carrier"
    corners, weights = table["_FRAME_CORNERS"], table["_FRAME_WEIGHTS"]
    turn = Rotation.from_euler("yx", [70, 20], degrees=True).as_matrix()
    posed = mesh["POSITION"] @ turn.T
    normal, tangent = export.mesh_frames(posed, faces, corners, weights)
    np.testing.assert_allclose(normal, table["NORMAL"] @ turn.T, atol=1e-6)
    np.testing.assert_allclose(tangent, table["TANGENT"][:, :3] @ turn.T, atol=1e-6)


def test_material_must_be_complete():
    with pytest.raises(ValueError, match="Incomplete material"):
        describe(head(), albedo=np.zeros((400, 3), "f"))


def test_material_file_must_belong_to_the_head(tmp_path):
    from gaussian_head_actor.volumetric.relight import material as intrinsic
    from gaussian_head_actor.volumetric.relight.light import Studio

    splats, carrier = export.from_model(head())
    kind = torch.arange(400) % 9
    corners = torch.from_numpy(carrier["faces"][splats["triangle"]])
    bary = torch.full((400, 3), 1 / 3)
    m = intrinsic.Material(kind, corners, bary, 90)
    intrinsic.save(tmp_path / "m.npz", m, Studio.even("camera", 2), checkpoint="ours")
    with pytest.raises(ValueError, match="another checkpoint"):
        export.with_material(splats, tmp_path / "m.npz", "theirs")
    lit, tissues = export.with_material(splats, tmp_path / "m.npz", "ours")
    tables = export.describe(lit, carrier, parts=["p"] * 13, tissues=tissues)
    assert export.check(*tables) == [] and tables[3]["tissues"][8] == "cornea"
    opacity = tables[0]["KHR_gaussian_splatting:OPACITY"]
    assert not opacity[kind == 8].any()
    np.testing.assert_array_equal(opacity[kind != 8], splats["opacity"][kind != 8])


def test_reference_pose_matches_the_trainer():
    model = head()
    table, mesh, faces, contract = describe(model)
    rig, rest = model.rig, model.rig.V_rest_np
    # A smile-like bend, a squash and a turn of the whole head.
    turn = Rotation.from_euler("yx", [25, -10], degrees=True).as_matrix()
    bent = rest + 4 * np.sin(rest[:, [1, 2, 0]] / 25) * [1, 0.6, 0.8]
    posed = (bent * [1.05, 0.9, 1] @ turn.T + [3, -5, 8]).astype("f")
    local = lambda m: np.block(
        [[m * FLIP[:, None] * FLIP, np.zeros((3, 1))], [np.zeros(3), 1]]
    )
    neck = local(Rotation.from_euler("y", 10, degrees=True).as_matrix())
    x, axes, s = export.pose(
        table, faces, contract, mesh["POSITION"], posed * FLIP / 1000, local(turn), neck
    )

    b = model.binding
    J, _, T, _ = field_model.SurfHeadAvatar.compute_jbs(model, torch.from_numpy(posed))
    size = rig.k_c[b][:, None]
    offset = torch.einsum("nij,nj->ni", rig.R_c[b], model.mu_local * size)
    R = rig.R_c[b] @ base_rig.quat_to_rotmat(model.q_local)
    uv = torch.minimum(
        model.log_s_local.clamp(-4.5, 2.5).exp() * size,
        model.max_scale_tbl[model.part_id][:, None],
    )
    m, q, s_def, _, _ = field_model.deform_2d_surfels_exact(
        J[b], offset, T[b], R, uv, model.max_def_scale_tbl[model.part_id]
    )
    s_def = thickness(s_def, model.free_idx, model.free_scales)
    skin = np.setdiff1d(np.arange(400), model.hair_idx)
    theirs = export.covariance(np.roll(q.numpy(), -1, 1), s_def.numpy())[skin]
    ours = ((axes * s[:, None]) @ (axes * s[:, None]).transpose(0, 2, 1))[skin] * 1e6
    np.testing.assert_allclose(x[skin] * 1000 * FLIP, m[skin], atol=2e-3)
    np.testing.assert_allclose(
        ours * FLIP[:, None] * FLIP, theirs, atol=3e-3 * theirs.max()
    )
    hair = model.hair_idx.numpy()
    np.testing.assert_allclose(
        x[hair[0]], turn * FLIP[:, None] * FLIP @ table["POSITION"][hair[0]], atol=1e-6
    )
    np.testing.assert_allclose(
        x[hair[-1]], neck[:3, :3] @ table["POSITION"][hair[-1]], atol=1e-6
    )
    np.testing.assert_allclose(s[hair], table["KHR_gaussian_splatting:SCALE"][hair])


def test_reference_pose_keeps_the_neutral_head():
    table, mesh, faces, contract = describe(head())
    rest = mesh["POSITION"]
    x, axes, s = export.pose(table, faces, contract, rest, rest, np.eye(4), np.eye(4))
    np.testing.assert_allclose(x, table["POSITION"], atol=1e-6)
    scale = table["KHR_gaussian_splatting:SCALE"]
    neutral = export.covariance(table["KHR_gaussian_splatting:ROTATION"], scale)
    half = axes * s[:, None]
    np.testing.assert_allclose(
        half @ half.transpose(0, 2, 1), neutral, atol=1e-3 * neutral.max()
    )


def test_harmonics_keep_the_colour_of_every_direction():
    model = head()
    table = describe(model)[0]
    d = np.random.default_rng(3).normal(size=(400, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)

    def colour(sh, d, bias):
        """Formula of KHR_gaussian_splatting, `d` points from the camera to the splat."""
        x, y, z = d.T
        basis = np.stack(
            [
                0 * x + 0.2820947917738781,
                -0.4886025119029199 * y,
                0.4886025119029199 * z,
                -0.4886025119029199 * x,
                1.092548430592079 * x * y,
                -1.092548430592079 * y * z,
                0.31539156525252 * (2 * z * z - x * x - y * y),
                -1.092548430592079 * x * z,
                0.5462742152960395 * (x * x - y * y),
                -0.5900435899266435 * y * (3 * x * x - y * y),
                2.890611442640554 * x * y * z,
                -0.4570457994644657 * y * (4 * z * z - x * x - y * y),
                0.3731763325901154 * z * (2 * z * z - 3 * x * x - 3 * y * y),
                -0.4570457994644657 * x * (4 * z * z - x * x - y * y),
                1.445305721320277 * z * (x * x - y * y),
                -0.5900435899266435 * x * (x * x - 3 * y * y),
            ],
            1,
        )
        return np.einsum("nk,nkc->nc", basis, sh) + bias

    stored = np.stack([v for k, v in table.items() if ":SH_DEGREE_" in k], 1)
    trained = torch.cat((model.sh0, model.shN), 1).numpy()
    np.testing.assert_allclose(
        colour(stored, d * FLIP, 0.5), colour(trained, d, 0), atol=2e-5
    )


def test_ply_holds_the_same_splats(tmp_path):
    table = describe(head())[0]
    export.write_ply(tmp_path / "head.ply", table)
    data = (tmp_path / "head.ply").read_bytes()
    header, body = data.split(b"end_header\n", 1)
    names = [
        line.split()[-1].decode()
        for line in header.splitlines()
        if line.startswith(b"property")
    ]
    rows = dict(zip(names, np.frombuffer(body, "<f4").reshape(400, -1).T))
    assert len(names) == 62
    np.testing.assert_allclose(
        1 / (1 + np.exp(-rows["opacity"])),
        table["KHR_gaussian_splatting:OPACITY"],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.exp(rows["scale_2"]), table["KHR_gaussian_splatting:SCALE"][:, 2], rtol=1e-5
    )
    np.testing.assert_allclose(
        rows["rot_0"], table["KHR_gaussian_splatting:ROTATION"][:, 3]
    )
    # Green, second coefficient beyond degree 0.
    np.testing.assert_allclose(
        rows["f_rest_16"], table["KHR_gaussian_splatting:SH_DEGREE_1_COEF_1"][:, 1]
    )
