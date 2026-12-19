"""Calibrate sparse, material-bound facial and cervical response on training views."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..volumetric.context import file_sha256
from ..volumetric.material import Footprint
from ..volumetric.raster import ensure_gsplat, project
from ..volumetric.skin_neck import Cast, Recovery, bind_body, install_auricle
from . import likeness_cast, likeness_fit
from .likeness_hair import hair
from .likeness_transport import Transport


def support(x, part):
    from torch import maximum as peak

    def ramp(t):
        v = t.clamp(0.0, 1.0)
        return v.square() * (3.0 - 2.0 * v)

    u, y, z = x.unbind(-1)
    d = (u - 5.0).abs()
    anterior = ramp((z + 65.0) / 24.0) * ramp((29.0 - z) / 23.0) * ramp((66.0 - d) / 16.0)
    cervical = anterior * ramp((y - 68.0) / 24.0) * ramp((171.0 - y) / 23.0)
    cheek = (
        ramp((y - 13.0) / 11.0)
        * ramp((76.0 - y) / 16.0)
        * ramp((-z - 41.0) / 17.0)
        * ramp((d - 15.0) / 11.0)
        * ramp((61.0 - d) / 14.0)
    )
    jaw = (
        ramp((y - 43.0) / 14.0)
        * ramp((109.0 - y) / 12.0)
        * ramp((d - 30.0) / 15.0)
        * ramp((66.0 - d) / 16.0)
        * ramp((-z - 28.0) / 14.0)
    )
    mask = part == 0
    return torch.stack([cervical, peak(cheek, jaw)], 1) * mask[:, None]


def selection(i, weights, mask, neutral):
    # Sensor-adjacent pairs preserve phase. Sample uniformly among visible
    # tissue, not by error. Stratify the moving neck separately from cheeks.
    rng = np.random.default_rng(729570 + int(i))
    rows = []
    tags = []
    for j, total in enumerate((3096, 2240) if neutral else (1392, 720)):
        m = mask & (weights[:, :, j] > 0.35)
        good = np.argwhere(m[:-2, :-2])
        if not len(good):
            continue
        q = good[rng.choice(len(good), min(len(good), total), replace=False)]
        offsets = np.array([[0, 1], [1, 0], [1, 1], [0, 2], [2, 0]], "i")
        pair = q + offsets[rng.choice(len(offsets), len(q), p=[0.30, 0.30, 0.10, 0.15, 0.15])]
        use = m[tuple(pair.T)]
        if not use.any():
            continue
        rows.append(np.stack([q[use], pair[use]], axis=1).reshape(-1, 2))
        tags.extend([j] * int(use.sum()))
    if not rows:
        return None
    return np.ascontiguousarray(np.vstack(rows)[:, ::-1], dtype="i4"), np.asarray(tags, dtype="u1")


def schedule(seq):
    """Use training views only. De-duplicate the stationary opening and omit the gaze hold."""
    near = seq.split.neutral_train()
    neutral = [seq.size + int(i) for i in near if i == near[0] or i >= 27]
    dynamic = [
        int(i)
        for j in range(1, min(8, len(seq.ranges)) + 1)
        for i in seq.training(j)[:: (4 if j in (1, 2, 5) else 2)]
    ]
    if not neutral or not dynamic or seq.check[dynamic].any():
        raise ValueError("Need separate static and moving training observations")
    return neutral + dynamic


@contextmanager
def _capture(net, cap):
    """Bind the same footprint and torso transform used in the live actor, temporarily."""
    if cap.torso is None:
        raise ValueError("Skin calibration requires measured torso tracks")
    A = net.A
    seq = cap.sequence
    w0, k0 = seq.scene["W"], seq.scene["K"]
    token = object()
    saved = [
        (obj, key, getattr(obj, key, token))
        for obj, key in (
            (net, "torso"),
            (net, "collar"),
            (A, "footprint"),
            (A, "presentation"),
            (net.tissue, "effort"),
        )
    ]

    def observation(i):
        if i >= seq.size:
            j = i - seq.size
            e, g = A.e0, A.eye0
            w, k = A.x.new_tensor(w0[j]), A.x.new_tensor(k0[j] if k0.ndim == 3 else k0)
            pose = A.x.new_zeros(6)
        else:
            if seq.check[i]:
                raise ValueError("Regression frame in skin calibration")
            e, g, w, k, pose = [A.x.new_tensor(table[i]) for table in (cap.e, cap.g, cap.W, cap.K, cap.torso)]
        net.torso = pose
        net.tissue.effort = e[383:583] if len(e) >= 583 else e[:200]
        state, _, _, V, _ = net.field(e[:383], g, w, fade=False, final_skin=False)
        return state, V, w, k, pose, seq.image(i)

    try:
        net.collar = bind_body(A, "unified")
        A.presentation = 3
        if not hasattr(A, "footprint"):
            A.footprint = Footprint(A, leverage=True)
        yield observation
    finally:
        for obj, key, prev in saved:
            if prev is not token:
                setattr(obj, key, prev)
            elif hasattr(obj, key):
                delattr(obj, key)


def _trace(A, record, ids, u, origin, field, w, k, source, i, neutral, path):
    x, cov, o, c = field
    dist = (x[ids] - origin).norm(dim=1)
    if neutral and float(dist.max()) > 0.005:
        raise ValueError(f"View-dependent placement of resting skin at frame {i}")
    aux = x.new_zeros((len(x), 6))
    aux[ids] = torch.cat([u[ids], c[ids], x.new_ones((len(ids), 1))], 1)
    image, al, parts, info = project(x, None, None, o, c, w, k, A.bg, 720, A.eps, aux, cov=cov)
    red = source[:, :, 0].astype("i2")
    warm = (red > 59) & (red - source[:, :, 2] > 16)
    mask = (al[:, :, 0] > 0.995) & (parts[:, :, 5] > 0.59)
    hit = selection(i, parts[:, :, :2].cpu().numpy(), warm & mask.cpu().numpy(), neutral)
    if hit is None:
        return False
    xy, region = hit
    px = torch.from_numpy(xy).to(device=x.device)
    row, idx, alpha, count = record(info, px)
    col, line = px.T.long()
    active = parts[line, col]
    check = active.new_zeros(active.shape).index_add_(0, row, aux[ids[idx]] * alpha[:, None])
    gap = float((check - active).abs().max())
    if not np.isfinite(gap) or gap > 0.0008:
        raise ValueError(f"Skin optical reconstruction mismatch {gap:g} at frame {i}")
    raw = image[line, col].cpu().numpy()
    desired = source[xy[:, 1], xy[:, 0]].astype("f") / 255.0
    data = likeness_fit.pack(
        idx.int().cpu().numpy(),
        alpha.cpu().numpy(),
        None if neutral else dist[idx].half().cpu().numpy(),
        count.cpu().numpy(),
        region,
    )
    np.savez(path, signal=raw, truth=desired, **data)
    return True


def _collect(net, seq, observation, folder):
    A = net.A
    indices = schedule(seq)
    u = support(A.x, A.part)
    ids = torch.where(u.amax(1) > 0.005)[0]
    record = Transport(A, ids)
    keys = likeness_cast.points(net)
    neutral = []
    moving = []
    jaw = []
    torso = []
    for j, i in enumerate(indices):
        field, V, w, k, pose, source = observation(i)
        if j == 0:
            origin = field[0][ids]
            rest = V[keys]
        path = folder / f"{i:06d}.npz"
        if _trace(A, record, ids, u, origin, field, w, k, source, i, i >= seq.size, path):
            if i >= seq.size:
                neutral.append(path)
            else:
                moving.append(path)
                jaw.append((V[keys] - rest).cpu().numpy())
                torso.append(pose.cpu().numpy())
        if j % 50 == 0:
            print(f"Skin optical samples {j + 1}/{len(indices)}", flush=True)
    if not moving or not neutral:
        raise ValueError("Missing visible training skin observations")
    ref = {
        "ids": ids.cpu().numpy(),
        "x": origin.cpu().numpy(),
        "support": u[ids].cpu().numpy(),
        "opacity": A.o[ids].cpu().numpy(),
    }
    return ref, neutral, moving, keys.cpu().numpy(), rest.cpu().numpy(), np.stack(jaw), np.stack(torso)


@torch.inference_mode(False)
@torch.no_grad()
def calibrate(net, cap, out):
    """Fit the live actor from photographs. Export only sparse coefficients and their basis."""
    if any(hasattr(net, name) for name in ("recovery", "cast", "loose_lock")) or getattr(
        net, "pinna_bound", False
    ):
        raise ValueError("Install skin response once, before binding the cranial motion controls")
    A = net.A
    ensure_gsplat(A.ctx.gsplat_cuda_dir)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rec = out / "material.npz"
    neck = out / "cast.npz"
    if rec.exists() or neck.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(prefix="rays-", dir=out) as folder:
        with _capture(net, cap) as observe:
            flags = hair(net, cap, observe)
            ref, neutral, moving, *pose = _collect(net, cap.sequence, observe, Path(folder))
        print("Fitting skin recovery", len(neutral), "neutral", len(moving), "moving", flush=True)
        material = likeness_fit.fit(ref, neutral, moving)
        print("Fitting moving cast for", len(material["ids"]), "skin Gaussians", flush=True)
        cast = likeness_cast.fit(ref, material, moving, *pose)
        np.savez(rec, **material)
        np.savez(neck, **cast)
    net.recovery = Recovery(A, rec)
    net.cast = Cast(A, neck)
    install_auricle(net)
    spec = {"recovery": file_sha256(rec), "cast": {"cast.npz": file_sha256(neck)}, "auricle": True}
    net.fmt.setdefault("extensions", {}).update(spec)
    return spec, {"skin_recovery": rec, "neck_cast": neck}, flags
