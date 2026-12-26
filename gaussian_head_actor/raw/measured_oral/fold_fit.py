# SPDX-License-Identifier: MIT
"""Find a subject's upper fold mode from corrected moving contact measurements.

Only the change to the old registration objective is relevant. Subtract its
first variation at the existing solution so unrelated tracking drift cannot
become part of the fitted mode. Cameras and all held rows remain fixed.
"""

import numpy as np
import torch
import torch.nn.functional as F

from gaussian_head_actor.volumetric.train.register import _rho, _sample_flow


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cpu")


def interpolate(xy, target):
    dx = xy[..., 0, None].detach() - target[:, None, :, 0]
    step = (target[:, -1, 0] - target[:, 0, 0]).abs() / (target.shape[1] - 1)
    sigma = 0.78 * step.clamp_min(1.7)
    w = F.softmax(-0.5 * (dx / sigma[:, None, None]).square(), dim=-1)
    return (w * target[:, None, :, 1]).sum(2), dx.abs().amin(-1) < 2 * step[:, None]


def neighbors(seq, selected):
    n = seq.dyn_size
    if (
        selected.ndim != 1
        or len(selected) < 6
        or selected.dtype.kind not in "iu"
        or np.any(selected[1:] <= selected[:-1])
        or selected[0] < 0
        or selected[-1] >= n
        or np.any(seq.check[selected])
    ):
        raise ValueError("Expected ordered moving training observations")
    take = seq.meas[0]["take"]
    frame = seq.meas[0]["frame"]
    candidates = np.clip(selected.astype(int)[:, None] + np.arange(-2, 3), 0, n - 1)
    sub = np.unique(candidates[take[candidates] == take[selected, None]])
    sub = sub[~seq.check[sub] & seq.glr["dyn_ok"][sub].astype(bool)]
    if not np.isin(selected, sub).all():
        raise ValueError("Upper fold observations require valid GNM detections")
    linked = (np.diff(sub) == 1) & (np.diff(take[sub]) == 0) & (np.diff(frame[sub]) == 1)
    spans = np.flatnonzero(linked[1:] & linked[:-1])
    if not len(spans):
        raise ValueError("Insufficient continuous motion for the upper fold")
    return sub, np.searchsorted(sub, selected), np.flatnonzero(linked), spans


def protection(groups, basis):
    gram = torch.zeros((150, 150), device="cpu")
    for part, value in (
        ("lower_teeth_and_gums", 2.0),
        ("upper_teeth_and_gums", 1.0),
        ("tongue", 0.2),
        ("lower_lip", 0.15),
        ("chin_region", 0.25),
        ("nose_region", 0.12),
        ("left_orbital_region", 1.0),
        ("right_orbital_region", 1.0),
        ("forehead_region", 2.0),
    ):
        m = basis[200:350, groups[part]].flatten(1)
        if not m.shape[1]:
            raise ValueError("Missing GNM protection region " + part)
        gram += value * (m @ m.T) / (m.shape[1] / 3)
    return gram


def direction(delta):
    if delta.ndim != 2 or delta.shape[1] != 150 or not np.isfinite(delta).all():
        raise ValueError("Invalid upper fold residuals")
    _, singular, directions = np.linalg.svd(delta, full_matrices=False)
    if not len(singular) or singular[0] < 0.1:
        raise ValueError("No resolved upper fold response")
    share = float(singular[0] ** 2 / (singular @ singular))
    if share < 0.75:
        raise ValueError("Upper fold measurements disagree on the motion direction")
    mode = directions[0].astype("f")
    if mode[np.abs(mode).argmax()] < 0:
        mode *= -1.0
    return mode, share


def solve(rig, basis, cap, audit):
    seq = cap.sequence
    rows = audit["rows"]
    sub, active, pair, triples = neighbors(seq, rows)
    fixed = ~np.isin(sub, rows)
    root = seq.paths.motion_dir
    groups = rig.G
    lm = seq.pts.astype(int)
    count = len(lm)
    upper = rig.sticky_up.numpy().reshape(5, 19)[2, 1:-1]
    lower = rig.sticky_lo.numpy().reshape(5, 19)[2, ::-1][1:-1]
    idx = np.r_[lm, upper, lower]
    rest = rig.V_rest[idx]
    B = basis[:, idx].flatten(1)
    e, W, K = map(tensor, (cap.e[sub], cap.W[sub], cap.K[sub]))
    base = rest + (e @ B).reshape(len(e), -1, 3)

    def project(vertices, camera):
        local = vertices @ camera[:, :3, :3].transpose(1, 2) + camera[:, None, :3, 3]
        p = local @ K.transpose(1, 2)
        return p[:, :, :2] / p[:, :, 2:]

    # Use the physical scale at the measured mouth for pixel-space residuals.
    lip = base[:, count:].mean(1)
    depth = (lip * W[:, 2, :3]).sum(1) + W[:, 2, 3]
    scale = K[:, 0, 0] / depth
    if not torch.isfinite(scale).all() or scale.min() <= 0:
        raise ValueError("Invalid camera for the upper lip")
    q, sigma = tensor(seq.xy[sub]), tensor(seq.sigma[sub])
    weights = np.full(count, 0.5, "f")
    for key, value in (
        ("eyelid_keepabove", 1.45),
        ("upper_lip", 2.0),
        ("lower_lip", 2.0),
        ("left_brow_region", 1.35),
        ("right_brow_region", 1.35),
        ("middle_brow_region", 1.35),
        ("eyes", 0.0),
        ("ears", 0.14),
        ("teeth", 0.24),
        ("tongue", 0.17),
    ):
        if key in groups:
            weights[groups[key][lm]] = value
    support = tensor(weights) * (2.8 / sigma.clamp(1.4, 14.0)).clamp(0.15, 2.0)
    support *= ((q > 0) & (q < 720)).all(-1)
    outside = tensor((groups["skin_exterior"] | groups["ears"])[lm])[None]
    # Only sample flow when both source and destination belong to training.
    with np.load(root / "parent.npz", allow_pickle=False) as parent:
        start = rest + (tensor(parent["e"][sub]) @ B).reshape(base.shape)
        initial = project(start, tensor(parent["W"][sub]))[:, :count]
    frm = np.load(root / "start.npy", mmap_mode="r", allow_pickle=False)
    timing = np.load(root / "timing.npy", mmap_mode="r", allow_pickle=False)
    warp = _sample_flow(tensor(frm[sub, :, :, :3]), initial)
    ref = initial + warp[:, :, :2]
    reliable = outside * warp[:, :, 2].square() * ((initial > 10) & (initial < 710)).all(-1)
    reliable /= 1.0 + (warp[:, :, :2].norm(dim=2) / 18.0).square()
    flow = _sample_flow(tensor(timing[sub[pair], :, :, :3]), q[pair])
    motion = outside * flow[:, :, 2].square()
    if any(not torch.isfinite(a).all() or a.sum() <= 0 for a in (motion, reliable, support)):
        raise ValueError("Insufficient lip landmarks or temporal motion support")
    target = tensor(seq.observed["lip_xy"][sub])
    revised = target[:, 0].clone()
    revised[active, :, 1] = tensor(audit["upper"])
    confidence = tensor(seq.observed["lip_conf"][sub]) * (1.0 - W[:, 0, 2].abs() ** 1.7).clamp_min(0.2)
    gram = protection(groups, basis)

    def energy(delta, replace=False):
        p = project(base + (delta @ B[200:350]).reshape(base.shape), W)
        keypoints = p[:, :count]
        size = scale[:, None, None]
        anchors = (_rho((keypoints - q) / size, 0.6) * support[..., None]).sum() / support.sum()
        photo = (_rho((keypoints - ref) / size, 0.6) * reliable[..., None]).sum() / reliable.sum()
        shift = keypoints[pair + 1] - keypoints[pair] - flow[:, :, :2]
        temporal = (_rho(shift / size[pair], 0.35) * motion[..., None]).sum() / motion.sum()
        accel = delta[triples + 2] - 2.0 * delta[triples + 1] + delta[triples]
        prior = (0.58 * delta.square().mean() + 0.37 * _rho(accel, 0.09).mean()) * (150.0 / 383.0)
        prior += ((delta @ gram) * delta).sum(1).mean()
        top, bottom = p[:, count:].reshape(len(e), 2, 17, 2).unbind(1)
        y, up = interpolate(top, revised if replace else target[:, 0])
        b, low = interpolate(bottom, target[:, 1])
        dy = (top[:, :, 1] - y) / scale[:, None] + 0.55
        db = (bottom[:, :, 1] - b) / scale[:, None] - 0.55
        lips = ((_rho(dy, 0.65) * up + _rho(db, 0.65) * low) * confidence[:, None]).mean()
        return anchors + 1.25 * photo + 0.66 * temporal + prior + 0.255 * lips

    z = torch.zeros(len(sub), 150, requires_grad=True, device="cpu")
    tangent = torch.autograd.grad(energy(z), z)[0]
    optimizer = torch.optim.Adam([z], lr=0.105)
    for i in range(180):
        optimizer.param_groups[0]["lr"] = 0.105 * (0.025 + 0.975 * 0.5 * (1 + np.cos(np.pi * i / 180)))
        optimizer.zero_grad()
        loss = energy(z, True) - (tangent * z).sum()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            z[:] = (e[:, 200:350] + z).clamp(-3.5, 3.5) - e[:, 200:350]
            z[fixed] = 0.0
    return direction(z.detach().numpy()[active])
