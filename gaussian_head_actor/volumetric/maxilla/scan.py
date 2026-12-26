# SPDX-License-Identifier: MIT
"""Fit calibrated low-view cameras and a shared expression in the sensor actor gauge."""

from types import SimpleNamespace

import cv2 as cv
import numpy as np
from gaussian_head_actor.raw import sweep_fit as sf
from gaussian_head_actor.raw.precision import check_glr, sensor_sigmas
from gaussian_head_actor.volumetric.context import AssetContext
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .common import array_hash
from .rays import hits, tags_of

T = 240
HOLD = 180


def anatomy(path):
    ctx = AssetContext.from_json(path)
    rest, subject, model = ctx.rest_mesh, ctx.subject, ctx.gnm_model
    with np.load(rest, allow_pickle=False) as z:
        X = z["rest"].astype("f")
    with np.load(subject, allow_pickle=False) as z:
        B = z["basis"].astype("f")
    with np.load(model, allow_pickle=False) as z:
        G = dict(zip(z["vertex_group_names"], z["vertex_groups"] > 0.5))
        F = np.ascontiguousarray(z["triangles"], "i")
    for p in sorted(ctx.vertex_groups_dir.glob("*.npz")):
        with np.load(p, allow_pickle=False) as z:
            if p.stem in z.files:
                G[p.stem] = z[p.stem] > 0.5
    if X.ndim != 2 or X.shape[1] != 3 or B.shape != (383, *X.shape):
        raise ValueError("Bad calibrated rest")
    if F.min() < 0 or F.max() >= len(X) or not np.isfinite(X).all() or not np.isfinite(B).all():
        raise ValueError("Incompatible rear target topology")
    return SimpleNamespace(X=X, B=B, F=F, G=G, mesh=rest, subject=subject, model=model)


def weights(rig, lm):
    if lm.min() < 0 or lm.max() >= len(rig.X):
        raise ValueError("Invalid GNM observation index")
    X = rig.X[lm].astype(float)
    B = rig.B[:, lm].astype(float)
    rigid = 1 / np.sqrt(1 + (np.linalg.norm(B, axis=(0, 2)) / 4) ** 2)
    if rig.G["eyelid_keepabove"][lm].sum() != 76:
        raise ValueError("Expected v4 GLR topology")
    for key in (
        "tongue",
        "upper_teeth_and_gums",
        "lower_teeth_and_gums",
        "eye_interiors",
        "eyelid_keepabove",
        "ears",
        "lower_lip",
        "upper_lip",
    ):
        if key in rig.G:
            rigid[rig.G[key][lm]] = 0
    rigid[X[:, 1] > 130] = 0
    return X, B, rigid


def study(folder):
    with np.load(folder / "glr.npz", allow_pickle=False) as a:
        check_glr(a)
        lm = a["lm"]
        xy = a["xy"].astype(float)
        sigma = a["sigma"].astype(float)
        if not a["ok"].all():
            raise ValueError("Missing GLR rows")
    if lm.dtype.kind not in "iu" or lm.shape != (729,) or xy.shape != (T, 729, 2) or sigma.shape != xy.shape[:2]:
        raise ValueError("GLR shape mismatch")
    if len(np.unique(lm)) != 729 or not np.isfinite(xy).all():
        raise ValueError("GLR invalid")
    with np.load(folder / "tracked.npz", allow_pickle=False) as a:
        face = a["xy"]
        margins = a["margins"]
    if face.shape != (T, 478, 2) or not np.isfinite(face).all() or margins.shape != (T, 4):
        raise ValueError("Invalid native motion observations")
    raw = np.load(folder / "raw.npy", mmap_mode="r", allow_pickle=False)
    if raw.shape != (T, 960, 720, 3) or raw.dtype != np.uint8:
        raise ValueError("Unexpected sensor")
    with np.load(folder / "gmr.npz", allow_pickle=False) as b:
        keys = b["keyframes"]
        prior = b["gmr"]
        K0 = b["K"]
    if (
        keys.ndim != 1
        or keys.dtype.kind not in "iu"
        or keys.min() < 0
        or keys.max() >= T
        or (np.diff(keys) <= 0).any()
        or prior.shape != (len(keys), 383)
    ):
        raise ValueError("Invalid GMR keyframe convention")
    if K0.shape != (3, 3) or np.max(abs(K0[:2, 2] - [360, 480])) > 1.0 or not 650.0 < K0[0, 0] < 20000.0:
        raise ValueError("Camera focal or principal point outside portrait conventions")
    with np.load(folder / "stereo.npz", allow_pickle=False) as s:
        M, K = sf.cameras(s, len(face))
        if not np.allclose(K, K0, atol=0.01):
            raise ValueError("GMR camera disagrees with tracked lens")
    if not np.isfinite(M).all() or not np.isfinite(K).all() or not np.isfinite(margins).all():
        raise ValueError("Invalid scan geometry")
    return SimpleNamespace(
        folder=folder,
        lm=lm,
        xy=xy,
        sd=sensor_sigmas(xy, sigma, size=(720, 960)),
        face=face,
        margins=margins,
        keys=keys,
        prior=prior,
        M=M,
        K=K,
    )


def initial(X, rigid, a):
    w = rigid / np.maximum(1.0, a.sd) ** 1.25 * (a.sd < 8.5)
    return np.stack([sf.oriented(X, q, k, v) for q, k, v in zip(a.xy, a.K, w, strict=True)])


def partition(rawyaw, yaw, train, margins):
    rows = np.arange(len(train))
    if np.any(
        train
        & (
            ~sf.admitted(rawyaw, margins, "laugh")
            | sf.withheld(yaw, 0.2)
            | (rows >= HOLD)
            | (np.abs(yaw) > 55)
        )
    ):
        raise ValueError("Admission violated")
    late = rows >= HOLD
    angle = sf.withheld(yaw) & ~late
    return {"train": train, "angle": angle, "repeat": late, "other": ~(late | angle | train)}


def solve(rig, a):
    X, B, rigid = weights(rig, a.lm)
    W, e, yaw, elev, train, score = sf.solve(
        X, B, rigid, a.M, a.K, a.xy, a.sd, a.margins, a.keys, a.prior, "laugh"
    )
    return W, e, yaw, elev, train, score


def transform(x, pivot, q):
    return pivot + q[:3] + np.exp(q[6]) * (x - pivot) @ Rotation.from_rotvec(q[3:6]).as_matrix().T


def fit_arch(X, pivot, W, K, target, sigma, angle, train, mode):
    ids = np.flatnonzero(train)
    if len(ids) < 12:
        raise ValueError("Need a resolved two-sided arc")
    _, sector, count = np.unique(np.round(angle[ids] / 8.0), return_counts=True, return_inverse=True)
    if len(count) < 3:
        raise ValueError("Insufficient independent positions")
    strength = (sigma[ids] < 8.5) / sigma[ids].clip(1.0)
    weight = np.sqrt(strength / count[sector, None])
    n = {"translation": 3, "rigid": 6, "scale": 7}[mode]
    # Bounds prevent a poorly observed back row from freely rotating about the incisors.
    prior = np.array([2.5, 3.5, 3.5, 0.050, 0.075, 0.060, 0.055])
    bounds = np.array([8.0, 9.0, 11.0, 0.145, 0.155, 0.145, 0.115])
    cam = W[ids]
    lens = K[ids]
    goal = target[ids]

    def error(coeff):
        q = np.pad(coeff, (0, 7 - len(coeff)))
        points = transform(X, pivot, q)
        uv = sf.project(cam, points, lens)
        r = uv - goal
        soft = 1.0 / np.sqrt(0.5 + 0.5 * np.sqrt(1.0 + (r * r).sum(2) / 4.0))
        return np.r_[((soft * weight)[:, :, None] * r).ravel(), 1.9 * q / prior]

    result = least_squares(error, np.zeros(n), bounds=(-bounds[:n], bounds[:n]), x_scale="jac", max_nfev=40)
    return np.pad(result.x, (0, 7 - n))


def witnesses(rig):
    tri = rig.F
    G = rig.G
    center = rig.X[tri].mean(1)
    tag = tags_of(tri, G)
    upper = G["upper_teeth_and_gums"][tri].all(1)
    tooth = G["teeth"][tri].all(1) & upper
    gum = G["gums"][tri].all(1) & upper
    top = G["upper_lip"][tri].all(1)
    lip = top | G["lower_lip"][tri].all(1)
    axis = rig.X[G["upper_lip"]].mean(0)
    near, far = np.percentile(rig.X[G["teeth"] & G["upper_teeth_and_gums"], 2], [2.0, 98.0])
    span = far - near
    px, py, pz = ((center - axis) / span).T
    depth = (center[:, 2] - near) / span
    skin = (tag == 1) & (abs(px) > 0.20) & (abs(px) < 0.56) & (py < 0.15) & (py > -0.44) & (pz < 0.20)
    front = (tooth | gum) & (depth < 0.13)
    keep = skin | front | lip
    face = np.flatnonzero(keep)
    kind = np.where(skin, 1, np.where(tooth, 4, np.where(gum, 5, 6)))[face]
    return {
        "face": face,
        "tag": tag[face],
        "kind": kind,
        "angle": -np.ones(len(face), "f"),
        "b": np.full((len(face), 3), 1 / 3, "f"),
    }


def aperture_geometry(V, rest, G, address):
    upper_g = G["upper_teeth_and_gums"] & G["teeth"]
    lower_g = G["lower_teeth_and_gums"] & G["teeth"]
    near, far = np.percentile(rest[upper_g, 2], [2.0, 98.0])
    span = far - near
    incisor = np.flatnonzero(lower_g & (rest[:, 2] < np.percentile(rest[lower_g, 2], 9)))
    top = V[address["upper"]].mean(0)
    bottom = V[address["lower"]].mean(0)
    opening = float(bottom[1] - top[1])
    descent = float(np.mean(V[incisor, 1] - rest[incisor, 1]))
    high = np.ptp(V[G["upper_lip"], 0])
    low = np.ptp(V[G["lower_lip"], 0])
    width = 0.5 * (high + low)
    vertical = V[upper_g, 1]
    height = float(np.percentile(vertical, 98) - np.percentile(vertical, 2))
    print(
        "registered reference span, gap, descent, outer width, crown height",
        np.round([span, opening, descent, width, height], 2),
    )
    return np.array([opening / span, descent / span, width / span], dtype="f")


def register(rig, a):
    # The raw sweep initializer uses a positive margin test. Admission here is
    # stricter, all four silhouette edges must clear at least four sensor pixels.
    a.margins[a.margins.min(1) < 4] = 0
    if a.lm.dtype.kind not in "iu" or a.lm.min() < 0 or a.lm.max() >= len(rig.X):
        raise ValueError("Out-of-bounds GLR mapping")
    W, e, yaw, elev, train, score = solve(rig, a)
    X, _, rigid = weights(rig, a.lm)
    rawyaw = sf.angles(initial(X, rigid, a))[0]
    split = partition(rawyaw, yaw, train, a.margins)
    if not np.isfinite(e).all() or not np.isfinite(W).all() or np.min(a.margins[train]) < 4:
        raise ValueError("Invalid camera solution")
    raw = rig.X + (e @ rig.B.reshape(383, -1)).reshape(-1, 3)
    bodies = {k: raw.copy() for k in ("rigid", "scale")}
    for arch in ("upper_teeth_and_gums", "lower_teeth_and_gums"):
        part = rig.G[arch]
        mark = part[a.lm]
        if mark.sum() != 11:
            raise ValueError("Unexpected GLR tooth support")
        points = raw[a.lm[mark]]
        pivot = points.mean(0)
        for mode, mesh in bodies.items():
            q = fit_arch(points, pivot, W, a.K, a.xy[:, mark], a.sd[:, mark], yaw, train, mode)
            mesh[part] = transform(raw[part], pivot, q)
    return dict(W=W, K=a.K, yaw=yaw, elev=elev, score=score, rawyaw=rawyaw, **split), bodies


def observe(rig, a, ref, o, meshes):
    if not np.array_equal(rig.F, ref["tri"]):
        raise ValueError("Different surface topology")
    tags = tags_of(rig.F, rig.G)
    if not np.array_equal(tags[ref["face"]], ref["tag"]):
        raise ValueError("Different material topology")
    raw = np.load(a.folder / "raw.npy", mmap_mode="r", allow_pickle=False)
    active = np.flatnonzero(o["train"])
    data = {}
    for name, V in meshes.items():
        X = (V[rig.F[ref["face"]]] * ref["b"][:, :, None]).sum(1)
        support = np.zeros((T, len(X)), bool)
        colors = np.zeros((T, len(X), 3), "u1")
        for i in active:
            p = a.face[i]
            W, K = o["W"][i], o["K"][i]
            unit = np.clip(K[0, 0] / max(1.0, float(W[2, 3]) - 80.0), 1.85, 4.25)
            support[i] = hits(V, rig.F, tags, W, K, (p[13] + p[14]) * 0.5, raw[i], unit, ref)
            uv = sf.project(W[None], X, K[None])[0]
            colors[i] = cv.remap(raw[i], uv.reshape(-1, 1, 2).astype("f") - 0.5, None, cv.INTER_LINEAR)[:, 0]
        data[name] = colors
        data[name + "_clean"] = support
    return dict(
        **data,
        **{k: o[k] for k in ("train", "angle", "repeat", "yaw")},
        opening=aperture_geometry(meshes["scale"], rig.X, rig.G, ref),
        seal=ref["seal"],
        signature=array_hash(o["W"], o["K"], o["train"], meshes["scale"], meshes["rigid"]),
    )
