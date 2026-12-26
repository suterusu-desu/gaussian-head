# SPDX-License-Identifier: MIT
"""Capture the actor's own upper gauge, fixed lip-light pose and donor slots."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .common import array_hash, ids


def load(actor):
    import torch
    from gaussian_head_actor.volumetric import raster
    from gaussian_head_actor.volumetric.stage import VolumetricStage
    from gsplat.cuda._torch_impl import _spherical_harmonics

    torch.set_num_threads(1)
    raster.ensure_gsplat()
    raster._SPHERICAL_HARMONICS = _spherical_harmonics
    stage = VolumetricStage(
        actor, device="cpu", fade=False, base=0, graph=False, reuse=False, accelerate=False, verbose=False,
        isolate_mouth=False,
    )
    stage.net.requires_grad_(False)
    return stage


def skin(stage):
    # Identify the available maxilla before moving any optical support.
    A = stage.A
    oral = stage._fitted_oral[0]
    if oral is None or not hasattr(oral, "profile") or not hasattr(stage.net, "joint_effort"):
        raise ValueError("An oral field with front coverage and joint effort is required")
    r = A.r
    F = np.ascontiguousarray(r.F_np, "i")
    V = r.V_rest_np
    G = r.G
    rigid = ids(oral.index[oral.rigid])
    tag = ids(A.part)
    bound = ids(A.b)
    base = ids(A.x)
    upper = G["upper_teeth_and_gums"][F].all(1)
    available = tag == 9
    available[rigid] = False
    available[ids(stage.net.joint_effort.oral)] = False
    index = np.flatnonzero(available & upper[bound])
    targets = V[G["upper_teeth_and_gums"] & G["teeth"]]
    near, far = np.percentile(targets[:, 2], [2.0, 98.0])
    span = far - near
    if not 24.0 < span < 74.0:
        raise ValueError("Unexpected physical units")
    origin = ids(oral.origin)
    seal = array_hash(V, F, index, base[index], bound[index], origin, rigid)
    tri = V[F[bound[index]]].astype(float)
    edges = tri[:, 1:] - tri[:, :1]
    p = base[index].astype(float)
    st = np.linalg.pinv(edges.transpose(0, 2, 1)) @ (p - tri[:, 0])[:, :, None]
    b = np.c_[1.0 - st[:, :, 0].sum(1), st[:, :, 0]].clip(0.0, 1.0)
    b /= b.sum(1)[:, None]
    center = (tri * b[:, :, None]).sum(1)
    depth = (center[:, 2] - near) / span
    ok = (np.linalg.norm(p - center, axis=1) < 1.7) & (depth > 0.18) & (depth < 1.15)
    core = index[ok]
    out = {
        "rigid": rigid,
        "seal": seal,
        "certificate": array_hash(core, bound[core], base[core], seal),
        "origin": origin,
        "near": np.float32(near),
        "span": np.float32(span),
        "tri": F,
        "upper": ids(stage.net.enamel_finish.contact.upper_rim),
        "lower": ids(stage.net.enamel_finish.contact.lower_rim),
    }
    d = {"tag": tag, "bind": bound, "F": F, "V": V, "x0": base}
    d.update(
        {
            k: G[k]
            for k in (
                "upper_teeth_and_gums",
                "lower_teeth_and_gums",
                "upper_lip",
                "lower_lip",
                "teeth",
                "gums",
                "mouth_sock",
                "tongue",
            )
        }
    )
    return d, out


def actor(path):
    import torch
    from gaussian_head_actor.volumetric.joint_effort import peak

    torch.set_num_threads(1)
    if torch.cuda.is_available():
        raise ValueError("Run the CPU fit with CUDA_VISIBLE_DEVICES=-1")
    with torch.no_grad():
        stage = load(Path(path))
        if not hasattr(stage, "_fitted_oral"):
            raise ValueError("Actor has no fitted oral field")
        d, s = skin(stage)

        def read(finish, args, state):
            d["A"] = ids(args[1]).copy()

        handle = stage.net.enamel_finish.register_forward_hook(read)
        e, g, W, _ = stage.prepare(dict(peak(), joy=1.0))
        stage.field(e, g, W)
        handle.remove()
        if "A" not in d or not np.isfinite(d["A"]).all():
            raise ValueError("Missing active anatomy")
        with np.load(stage.ctx.resolve_calibration("oral_field"), allow_pickle=False) as z:
            profile = z["profile"]
            if profile.shape[1:] != (129, 4) or not np.isfinite(profile).all():
                raise ValueError("Invalid active oral profile")
        rest_path = stage.ctx.rest_field
        del stage
    rest = torch.load(rest_path, map_location="cpu", weights_only=True, mmap=True)
    if not np.array_equal(ids(rest["x"]), d["x0"]):
        raise ValueError("Mismatched carrier rest")
    keep = np.flatnonzero(d["tag"] == 9)
    q = ids(rest["q"])[keep]
    R = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    radius = ids(rest["s"])[keep]
    cov = (R * radius[:, None, :]) @ (R * radius[:, None, :]).transpose(0, 2, 1)
    d.update(subset=keep, cov0=cov.astype("f"), alpha0=ids(rest["o"]).copy())
    return d, s, {"profile": profile}
