"""Write a bound splat head as a standard glTF file that a rasterizer or a ray tracer can drive.

The file is a GLB with the Khronos extension KHR_gaussian_splatting, so any
viewer of that extension shows the neutral head. Attributes with a leading
underscore add what an engine needs to pose and relight it:

`_SPLAT_ID`        two 16-bit halves of a stable number, low half first
`_TRIANGLE`        triangle of the carrier mesh, the second primitive of the file
`_LOCAL_POSITION`  centre in the frame of that triangle, in units of its size
`_LOCAL_ROTATION`  orientation in the same frame, xyzw
`_RIGID`           head and neck weights of a splat that ignores its triangle, else 0, 0
`_PART`            anatomical part, named in the contract
`_ALBEDO`, `_ROUGHNESS`, `_SPECULAR`, `_COAT`, `_COAT_ROUGHNESS`, `_SCATTER`,
`_NORMAL_OFFSET`   material in linear light, present only for a relightable head
`_TISSUE`          kind of tissue, named in the contract, with the material
`_FRAME_CORNERS`, `_FRAME_WEIGHTS`  three carrier vertices and their weights, from
                   which `mesh_frames` takes the frame that `_NORMAL_OFFSET` bends

Units are metres, +Y up, +Z out of the face, +X to the actor's left. `pose` is the
reference for the engine: it moves the splats of a file with a posed carrier mesh
exactly as the trainer does. Left to the engine are what depends on the camera
(refraction and highlight of the cornea), the lids' shade on the eyes and the
expression corrections of the second training stage.
`write_ply` stores the same splats in the plain layout of the first 3DGS paper,
which 3DGRUT and most tools import.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

CONTRACT = "gaussian-head.splats/1"
SPLATS = "KHR_gaussian_splatting"
FLIP = np.array([1.0, -1.0, -1.0], "f")  # capture (+Y down, -Z frontal) to glTF axes
C0 = 0.28209479177387814
# Sign of each real harmonic, degrees 0 to 3, when y and z change sign.
MIRROR = np.array([1, -1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1], "f")
MATERIAL = {
    "albedo": 3,
    "roughness": 1,
    "specular": 1,
    "coat": 1,
    "coat_roughness": 1,
    "scatter": 3,
    "normal": 2,
}
NAMES = {"normal": "_NORMAL_OFFSET"}
TYPES = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}
CODES = {"f4": 5126, "u2": 5123, "u1": 5121}


def triangle_frames(vertices, faces):
    """Centroid, orthonormal axes and size of every triangle, as the trainer defines them."""
    a, b, c = (vertices[faces[:, i]].astype(float) for i in range(3))
    e, f = b - a, c - a
    cross = np.cross(e, f)
    area, edge = (np.linalg.norm(v, axis=1).clip(1e-12) for v in (cross, e))
    x, n = e / edge[:, None], cross / area[:, None]
    axes = np.stack((x, np.cross(n, x), n), -1)
    return (a + b + c) / 3.0, axes, 0.5 * (edge + area / edge)


def mesh_frames(vertices, faces, corners, weights):
    """Normal and tangent of the frame of the material, on a neutral or a posed carrier.

    The normal blends the area weighted normals of three vertices. The tangent
    follows the edge from the first to the second. With the bitangent
    cross(normal, tangent) and (u, v) = `_NORMAL_OFFSET`, a splat is shaded with
    normalize(normal + u * tangent + v * bitangent).
    """
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-12)
    vertices, corners = np.asarray(vertices, float), np.asarray(corners, int)
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    around = np.zeros_like(vertices)
    for i in range(3):
        np.add.at(around, faces[:, i], np.cross(b - a, c - a))
    normal = unit((unit(around)[corners] * weights[..., None]).sum(1))
    edge = vertices[corners[:, 1]] - vertices[corners[:, 0]]
    return normal, unit(edge - normal * (normal * edge).sum(1, keepdims=True))


def covariance(rotation, scale):
    """3x3 covariance from xyzw quaternions and standard deviations."""
    half = Rotation.from_quat(rotation).as_matrix() * scale[:, None]
    return half @ half.transpose(0, 2, 1)


def flip_rotation(wxyz):
    """Rotate capture orientations into glTF axes. Returns xyzw with a positive real part."""
    turn = Rotation.from_matrix(np.diag(FLIP).astype(float))
    q = (turn * Rotation.from_quat(np.roll(wxyz, -1, axis=1))).as_quat()
    return np.where(q[:, 3:] < 0, -q, q)


def from_model(model, degree=3):
    """Neutral splats and carrier mesh of a trained parent, as `describe` takes them."""
    import torch

    from ..raw.volume_parent import thickness
    from .base_rig import PART_CORNEA, PART_EYE_INNER, quat_to_rotmat, rotmat_to_quat

    rig, b, part = model.rig, model.binding, model.part_id
    with torch.no_grad():
        size = rig.k_c[b][:, None]
        x = rig.T_c[b] + torch.einsum("nij,nj->ni", rig.R_c[b], model.mu_local * size)
        q = rotmat_to_quat(rig.R_c[b] @ quat_to_rotmat(model.q_local))
        s = model.log_s_local.clamp(-4.5, 2.5).exp() * size
        s = torch.minimum(s, model.max_scale_tbl[part][:, None])
        s = thickness(s, model.free_idx, model.free_scales)
        sh = torch.cat((model.sh0, model.shN), 1).clone()
        sh[part == PART_EYE_INNER, 4:] = 0  # the renderer shades eyes with degree 1
        # Only the highlight of the cornea is visible, and that belongs to the engine.
        opacity = torch.where(part == PART_CORNEA, 0.015, model.op_logit.sigmoid())
        rigid = torch.zeros(len(b), 2, device=b.device)
        rigid[model.hair_idx] = torch.stack(
            (1 - model.hair_neck_w, model.hair_neck_w), 1
        )
        logit = float(model.jbs_self_logit)
    host = lambda v: v.detach().cpu().numpy()
    splats = {
        "x": host(x),
        "q": host(q),
        "s": host(s),
        "opacity": host(opacity),
        "sh": host(sh[:, : (degree + 1) ** 2]),
        "id": np.arange(len(b)),
        "triangle": host(b),
        "rigid": host(rigid),
        "part": host(part),
    }
    carrier = {
        "vertices": rig.V_rest_np,
        "faces": rig.F_np,
        "weights": rig.W_lbs_np.T,
        "joints": rig.J_rest_np,
        "neighbours": np.where(
            rig.nbr_mask_np < 0.5, np.arange(len(rig.F_np))[:, None], rig.nbr_idx_np
        ),
        "self_logit": logit,
        "largest": host(model.max_def_scale_tbl),
    }
    return splats, carrier


def with_material(splats, path, checkpoint):
    """Splats with the channels of a file of `volumetric.relight`, and the tissue names.

    `checkpoint` is the SHA-256 of the head. The file must be fitted to that head.
    """
    from .relight.material import CORNEA, KINDS, load_channels

    channels, binding, about = load_channels(path)
    if about.get("checkpoint") != checkpoint:
        raise ValueError("This material was fitted to another checkpoint")
    # Trained splats of the outer cornea hold the highlights of the studio. The
    # coat of the eye behind them reflects the lights of the scene instead.
    opacity = np.where(binding["kind"] == CORNEA, 0.0, splats["opacity"])
    return splats | channels | binding | {"opacity": opacity}, KINDS


def export_parent(ctx, field, checkpoint, out, *, degree=3, ply=False, material=None):
    """Write the head of a stage 1 checkpoint and return the checked contract.

    `material` is the file of `volumetric.relight` fitted to the same checkpoint.
    """
    import hashlib
    from dataclasses import replace
    from types import SimpleNamespace

    import torch

    from ..raw.field_model import SurfHeadAvatar
    from ..raw.field_train import FittingRig, load_stage1_into_model
    from . import base_rig

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not saved["volumetric"]:
        raise ValueError("Only volumetric parents have splats with a thickness")
    rig = FittingRig(replace(ctx, rest_mesh=Path(field)), device="cpu")
    with np.load(field) as arrays:
        model = SurfHeadAvatar(rig, arrays, volumetric=True)
    poses = {k: saved[k] for k in ("e_dyn", "g_dyn", "stereo_e", "stereo_g")}
    same = {k: saved[k] for k in ("predicted", "closure_hash")}
    load_stage1_into_model(
        model, SimpleNamespace(dev="cpu", **poses, **same), checkpoint
    )
    splats, carrier = from_model(model, degree)
    names = {
        v: k
        for k, v in vars(base_rig).items()
        if k.startswith("PART_") and isinstance(v, int)
    }
    source = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    parts, tissues = [names[i][5:].lower() for i in range(len(names))], ()
    if material is not None:
        splats, tissues = with_material(splats, material, source)
    tables = describe(splats, carrier, parts=parts, tissues=tissues, source=source)
    wrong = check(*tables)
    if wrong:
        raise ValueError("Refused to write the head: " + "; ".join(wrong))
    write_glb(out, *tables)
    if ply:
        write_ply(Path(out).with_suffix(".ply"), tables[0])
    return {k: v for k, v in tables[3].items() if k != "skinning"}


def pose(attributes, faces, contract, rest, posed, head, neck):
    """Centres, orthonormal axes and standard deviations of the splats on a posed carrier.

    `rest` and `posed` are vertices of the carrier in glTF axes, `head` and `neck`
    4x4 matrices from rest to pose. The affine map of a triangle is split into a
    rotation and a stretch, both averaged over its neighbours of the same part.
    Like the trainer, this takes five Newton steps to the rotation and leaves a
    triangle that collapses or turns over unrotated.
    """
    skin = contract["skinning"]

    def edges(v):
        _, axes, size = triangle_frames(v, faces)
        a, b, c = (v[faces[:, i]].astype(float) for i in range(3))
        return np.stack((b - a, c - a, axes[:, :, 2] * size[:, None]), -1), (
            a + b + c
        ) / 3

    (before, center), (after, moved) = edges(rest), edges(posed)
    jacobian = after @ np.linalg.inv(before)
    jacobian[np.linalg.det(jacobian) <= 1e-4] = np.eye(3)
    turn = jacobian
    for _ in range(5):
        turn = 0.5 * (turn + np.linalg.inv(turn).transpose(0, 2, 1))
    stretch = turn.transpose(0, 2, 1) @ jacobian
    stretch = 0.5 * (stretch + stretch.transpose(0, 2, 1))
    near = np.asarray(skin["neighbours"])
    weight = (near != np.arange(len(faces))[:, None]).astype(float)
    weight[:, 0] = np.exp(skin["self_logit"])
    weight /= weight.sum(1, keepdims=True)
    m = turn.transpose(0, 2, 1)[:, None] @ turn[near]
    # Rotation vectors. Half a turn has no direction and counts as none.
    logs = [m[..., i, j] - m[..., j, i] for i, j in ((2, 1), (0, 2), (1, 0))]
    logs = 0.5 * np.stack(logs, -1)
    sine = np.linalg.norm(logs, axis=-1)
    cosine = (0.5 * (np.trace(m, axis1=2, axis2=3) - 1)).clip(-1, 1)
    small = sine < 3.2e-4
    angle = np.where(small, 1.0, np.arctan2(sine, cosine) / np.where(small, 1, sine))
    logs = ((weight * angle)[..., None] * logs).sum(1)
    turn = turn @ Rotation.from_rotvec(logs).as_matrix()
    jacobian = turn @ (weight[..., None, None] * stretch[near]).sum(1)

    t, x = attributes["_TRIANGLE"], attributes["POSITION"].astype(float)
    axes = Rotation.from_quat(attributes[f"{SPLATS}:ROTATION"]).as_matrix()
    scale = attributes[f"{SPLATS}:SCALE"].astype(float)
    out = moved[t] + np.einsum("nij,nj->ni", jacobian[t], x - center[t])
    a, b = np.moveaxis(jacobian[t] @ axes[:, :, :2] * scale[:, None, :2], 2, 0)
    aa, bb, ab = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1)
    root = np.sqrt((aa - bb) ** 2 + 4 * ab**2)
    size = np.sqrt(np.stack((aa + bb + root, aa + bb - root), 1).clip(0) / 2)
    low, high = scale[:, :2].min(1), scale[:, :2].max(1)
    limit = np.minimum(
        skin["stretch"][1] * high, np.take(skin["largest"], attributes["_PART"])
    )
    size = np.minimum(
        np.maximum(size, skin["stretch"][0] * low[:, None]), limit[:, None]
    )
    angle = np.arctan2(2 * ab, aa - bb)[:, None] / 2
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-30)
    normal, first = unit(np.cross(a, b)), unit(np.cos(angle) * a + np.sin(angle) * b)
    turned = np.stack((first, np.cross(normal, first), normal), -1)
    share, least = skin["thickness"]
    size = np.c_[size, (share * size.min(1)).clip(least)]

    rigid = attributes["_RIGID"].astype(float)
    still = rigid.sum(1) > 0.5
    place = lambda m: x @ m[:3, :3].T + m[:3, 3]
    carried = rigid[:, :1] * place(head) + rigid[:, 1:] * place(neck)
    pick = lambda a, b: np.where(still.reshape(-1, *[1] * (a.ndim - 1)), a, b)
    return pick(carried, out), pick(head[:3, :3] @ axes, turned), pick(scale, size)


def frames(rotation, scale, outward):
    """Normal along the thinnest axis, turned outward, and tangent along the longest."""
    axes = Rotation.from_quat(rotation).as_matrix()
    order = np.argsort(scale, axis=1, kind="stable")
    pick = lambda k: np.take_along_axis(axes, order[:, None, k : k + 1], 2)[..., 0]
    normal, tangent = pick(0), pick(2)
    normal = np.where((normal * outward).sum(1, keepdims=True) < 0, -normal, normal)
    return normal, np.c_[tangent, np.ones(len(tangent))]


def describe(splats, carrier, *, parts, tissues=(), source=None):
    """Attributes of both primitives in glTF axes, from a neutral head in capture space.

    `splats` holds x, s in mm, q as wxyz, opacity, sh (N, 16, 3) without the 0.5
    bias of the 3DGS layout, id, triangle, rigid (N, 2) and part. A relightable head
    adds the channels of `MATERIAL` with the `kind`, `corners` and `bary` they were
    fitted with, and the names in `tissues`. `carrier` holds rest vertices in mm,
    faces, bone weights, joints and the constants of the skinning. `from_model`
    returns both.
    """
    x = splats["x"] * FLIP / 1000.0
    rotation, scale = flip_rotation(splats["q"]), splats["s"] / 1000.0
    vertices = carrier["vertices"] * FLIP / 1000.0
    center, axes, size = triangle_frames(vertices, carrier["faces"])
    t = splats["triangle"]
    local = np.einsum("nji,nj->ni", axes[t], x - center[t]) / size[t, None]
    turn = (
        Rotation.from_matrix(axes[t]).inv() * Rotation.from_quat(rotation)
    ).as_quat()
    lit = [name for name in MATERIAL if name in splats]
    if lit and len(lit) != len(MATERIAL):
        raise ValueError(f"Incomplete material, only {', '.join(lit)}")
    if lit:
        corners, weights = splats["corners"], splats["bary"]
        normal, tangent = mesh_frames(vertices, carrier["faces"], corners, weights)
        tangent = np.c_[tangent, np.ones(len(tangent))]
    else:
        normal, tangent = frames(rotation, scale, axes[t][:, :, 2])
    sh = splats["sh"] * MIRROR[: splats["sh"].shape[1], None]
    sh = np.concatenate((sh[:, :1] - 0.5 / C0, sh[:, 1:]), 1)
    number = splats["id"].astype(np.uint32)
    out = {
        "POSITION": x,
        "NORMAL": normal,
        "TANGENT": tangent,
        f"{SPLATS}:ROTATION": rotation,
        f"{SPLATS}:SCALE": scale,
        f"{SPLATS}:OPACITY": splats["opacity"],
    }
    first = 0
    for degree in range(int(np.sqrt(sh.shape[1]))):
        for k in range(2 * degree + 1):
            out[f"{SPLATS}:SH_DEGREE_{degree}_COEF_{k}"] = sh[:, first + k]
        first += 2 * degree + 1
    out |= {
        "_SPLAT_ID": np.c_[number & 0xFFFF, number >> 16].astype("u2"),
        "_TRIANGLE": t.astype("u2"),
        "_LOCAL_POSITION": local,
        "_LOCAL_ROTATION": np.where(turn[:, 3:] < 0, -turn, turn),
        "_RIGID": splats["rigid"],
        "_PART": splats["part"].astype("u1"),
    }
    for name in lit:
        out[NAMES.get(name, f"_{name.upper()}")] = splats[name]
    if lit:
        out |= {
            "_TISSUE": splats["kind"].astype("u1"),
            "_FRAME_CORNERS": corners.astype("u2"),
            "_FRAME_WEIGHTS": weights,
        }
    mesh = {"POSITION": vertices, "_BONE_WEIGHTS": carrier["weights"]}
    contract = {
        "contract": CONTRACT,
        "units": "metres, +Y up, +Z out of the face, +X to the actor's left",
        "splats": len(x),
        "parts": list(parts),
        "bones": ["neck", "head", "left eye", "right eye"][
            : carrier["weights"].shape[1]
        ],
        "joints": (carrier["joints"] * FLIP / 1000.0).round(7).tolist(),
        "material": bool(lit),
        "tissues": list(tissues),
        "frame": "carrier" if lit else "splat",
        "cutoff_sigma": 3.0,
        "skinning": {
            "neighbours": np.asarray(carrier["neighbours"], "u2"),
            "self_logit": carrier["self_logit"],
            "stretch": [0.45, 2.2],
            "largest": (np.asarray(carrier["largest"], float) / 1000).round(8).tolist(),
            "thickness": [0.36, 1.7e-5],
        },
        "source_sha256": source,
    }
    return out, mesh, carrier["faces"], contract


def write_glb(path, attributes, mesh, faces, contract, *, color="srgb_rec709_display"):
    """One binary glTF with the splats as points and the carrier mesh as triangles."""
    blob, views, accessors = bytearray(), [], []

    def add(value, *, index=False, bounds=False, vertex=True):
        value = np.asarray(value)
        if value.dtype.kind == "f":
            value = value.astype("<f4")
        flat = np.ascontiguousarray(value.reshape(len(value), -1))
        kind = value.dtype.str[1:]
        width = flat.shape[1] * flat.itemsize
        view = {"buffer": 0, "byteOffset": len(blob)}
        if index or vertex:
            view["target"] = 34963 if index else 34962
        if index or not vertex:
            blob.extend(flat.tobytes())
        else:
            # Vertex attributes must start on multiples of four bytes.
            stride = -(-width // 4) * 4
            rows = np.zeros((len(flat), stride), "u1")
            rows[:, :width] = flat.view("u1").reshape(len(flat), width)
            blob.extend(rows.tobytes())
            view["byteStride"] = stride
        view["byteLength"] = len(blob) - view["byteOffset"]
        blob.extend(bytes(-len(blob) % 4))
        views.append(view)
        entry = {
            "bufferView": len(views) - 1,
            "componentType": 5125 if index else CODES[kind],
            "count": len(flat) if vertex and not index else flat.size,
            "type": TYPES[flat.shape[1]] if vertex and not index else "SCALAR",
        }
        if bounds:
            entry |= {"min": flat.min(0).tolist(), "max": flat.max(0).tolist()}
        accessors.append(entry)
        return len(accessors) - 1

    primitives = []
    for table, extra in (
        (
            attributes,
            {
                "mode": 0,
                "extensions": {SPLATS: {"kernel": "ellipse", "colorSpace": color}},
            },
        ),
        (mesh, {"mode": 4}),
    ):
        named = {k: add(v, bounds=k == "POSITION") for k, v in table.items()}
        primitives.append({"attributes": named} | extra)
    primitives[1]["indices"] = add(np.asarray(faces, "<u4").reshape(-1), index=True)
    # One row of triangle numbers per triangle, so it cannot be a vertex attribute.
    skin = contract["skinning"]
    skin = skin | {"neighbours": add(skin["neighbours"], vertex=False)}
    document = {
        "asset": {
            "version": "2.0",
            "generator": "gaussian-head",
            "extras": contract | {"skinning": skin},
        },
        "extensionsUsed": [SPLATS],
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [{"name": "splats", "mesh": 0}, {"name": "carrier", "mesh": 1}],
        "meshes": [{"primitives": [p]} for p in primitives],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    head = json.dumps(document, separators=(",", ":"), allow_nan=False).encode()
    head += b" " * (-len(head) % 4)
    path = Path(path)
    partial = path.with_suffix(".partial")
    with open(partial, "wb") as file:
        file.write(struct.pack("<4sII", b"glTF", 2, 28 + len(head) + len(blob)))
        file.write(struct.pack("<I4s", len(head), b"JSON") + head)
        file.write(struct.pack("<I4s", len(blob), b"BIN\0") + blob)
    partial.replace(path)


def read_glb(path):
    """Read a file of `write_glb` back as (splat attributes, mesh attributes, faces, contract)."""
    data = Path(path).read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data)
    if magic != b"glTF" or version != 2 or length != len(data):
        raise ValueError("Not a complete binary glTF 2.0 file")
    size = struct.unpack_from("<I", data, 12)[0]
    document, blob = json.loads(data[20 : 20 + size]), memoryview(data)[28 + size :]
    kinds = {code: kind for kind, code in CODES.items()} | {5125: "u4"}

    def get(number):
        entry = document["accessors"][number]
        view = document["bufferViews"][entry["bufferView"]]
        kind = np.dtype("<" + kinds[entry["componentType"]])
        width = {v: k for k, v in TYPES.items()}[entry["type"]]
        rows = np.ndarray(
            (entry["count"], width),
            kind,
            blob,
            view["byteOffset"],
            (view.get("byteStride", kind.itemsize * width), kind.itemsize),
        ).copy()
        return rows[:, 0] if width == 1 else rows

    points, mesh = (m["primitives"][0] for m in document["meshes"])
    table = lambda p: {name: get(number) for name, number in p["attributes"].items()}
    faces, contract = get(mesh["indices"]).reshape(-1, 3), document["asset"]["extras"]
    skin = contract["skinning"]
    skin["neighbours"] = get(skin["neighbours"]).reshape(len(faces), -1)
    return table(points), table(mesh), faces, contract


def check(attributes, mesh, faces, contract):
    """Every violation of the contract, so that an engine can refuse a file before using it."""
    wrong = []
    test = lambda good, text: None if bool(np.all(good)) else wrong.append(text)
    n = contract.get("splats")
    test(contract.get("contract") == CONTRACT, "unknown contract")
    test([len(v) == n for v in attributes.values()], "attributes differ in length")
    tables = (*attributes.values(), *mesh.values())
    test([np.isfinite(v).all() for v in tables if v.dtype.kind == "f"], "not finite")
    rotation = attributes[f"{SPLATS}:ROTATION"]
    scale, opacity = attributes[f"{SPLATS}:SCALE"], attributes[f"{SPLATS}:OPACITY"]
    unit = lambda v: np.abs(np.linalg.norm(v, axis=1) - 1.0) < 1e-4
    test(
        unit(rotation) & unit(attributes["_LOCAL_ROTATION"]), "rotation not normalized"
    )
    test(scale > 0, "flat or negative scale")
    test((opacity >= 0) & (opacity <= 1), "opacity outside 0 to 1")
    number = attributes["_SPLAT_ID"].astype(np.uint32) @ np.array([1, 65536], np.uint32)
    test(len(np.unique(number)) == n, "splat numbers repeat")
    normal, tangent = attributes["NORMAL"], attributes["TANGENT"][:, :3]
    test(unit(normal) & unit(tangent), "tangent frame not normalized")
    test(np.abs((normal * tangent).sum(1)) < 1e-4, "tangent frame not orthogonal")
    rigid, triangle = attributes["_RIGID"], attributes["_TRIANGLE"]
    total = rigid.sum(1)
    test((np.abs(total) < 1e-5) | (np.abs(total - 1.0) < 1e-5), "rigid weights")
    test(attributes["_PART"] < len(contract["parts"]), "unknown part")
    if triangle.max() >= len(faces) or faces.max() >= len(mesh["POSITION"]):
        return [*wrong, "triangle outside the carrier mesh"]
    center, axes, size = triangle_frames(mesh["POSITION"], faces)
    offset = attributes["_LOCAL_POSITION"] * size[triangle, None]
    back = center[triangle] + np.einsum("nij,nj->ni", axes[triangle], offset)
    miss = np.linalg.norm(back - attributes["POSITION"], axis=1)
    test(miss < 2e-6, "attachment does not reproduce the neutral position")
    if contract["material"]:
        for name in ("_ALBEDO", "_ROUGHNESS", "_SPECULAR", "_COAT", "_COAT_ROUGHNESS"):
            value = attributes[name]
            test((value >= 0) & (value <= 1), f"{name} outside 0 to 1")
        test(attributes["_SCATTER"] >= 0, "_SCATTER negative")
        test(attributes["_TISSUE"] < len(contract["tissues"]), "unknown tissue")
        corners, weights = attributes["_FRAME_CORNERS"], attributes["_FRAME_WEIGHTS"]
        test(np.abs(weights.sum(1) - 1.0) < 1e-4, "frame weights")
        if corners.max() >= len(mesh["POSITION"]):
            return [*wrong, "frame outside the carrier mesh"]
        there = mesh_frames(mesh["POSITION"], faces, corners, weights)
        near = [(a * b).sum(1) > 0.999 for a, b in zip(there, (normal, tangent))]
        test(near, "tangent frame does not follow from the carrier")
    return wrong


def write_ply(path, attributes):
    """The splats alone in the binary layout of the first 3DGS paper."""
    sh = [v for k, v in attributes.items() if ":SH_DEGREE_" in k]
    rest = np.stack(sh[1:], 2).reshape(len(sh[0]), -1) if len(sh) > 1 else None
    opacity = attributes[f"{SPLATS}:OPACITY"].astype(float).clip(1e-6, 1 - 1e-6)
    columns = {
        ("x", "y", "z"): attributes["POSITION"],
        ("nx", "ny", "nz"): attributes["NORMAL"],
        tuple(f"f_dc_{i}" for i in range(3)): sh[0],
    }
    if rest is not None:
        # All red coefficients come first, then green, then blue.
        columns[tuple(f"f_rest_{i}" for i in range(rest.shape[1]))] = rest
    columns[("opacity",)] = np.log(opacity / (1 - opacity))[:, None]
    columns[tuple(f"scale_{i}" for i in range(3))] = np.log(
        attributes[f"{SPLATS}:SCALE"]
    )
    columns[tuple(f"rot_{i}" for i in range(4))] = np.roll(
        attributes[f"{SPLATS}:ROTATION"], 1, 1
    )
    names = [name for group in columns for name in group]
    lines = ["ply", "format binary_little_endian 1.0", f"element vertex {len(opacity)}"]
    lines += [f"property float {name}" for name in names] + ["end_header", ""]
    table = np.concatenate([np.asarray(v, "<f4") for v in columns.values()], 1)
    Path(path).write_bytes("\n".join(lines).encode() + table.tobytes())
