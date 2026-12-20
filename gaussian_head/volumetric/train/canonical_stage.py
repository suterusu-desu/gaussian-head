"""Stage 3-4: Canonical volumetric rest field, adjoint subdivision, mobile recombination, and motion-aware growth.

Neutral and dynamic rest-field fitting:
- Seeds volumetric rest field from surface-bound avatar while restoring full free-space volumetric hair anisotropy.
- Computes exact transmittance-weighted color-compositing adjoints to allocate subdivision capacity strictly where
  measured photometric and high-frequency error lands (neutral and dynamic motion-aware passes).
- Preserves first and second spatial moments and log-domain integrated optical depth during 1-axis & 2-axis splitting.
- Transfers learned regional expression parameters seamlessly across densified child splats.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

from ..base_rig import quat_to_rotmat, rotmat_to_quat
from ..raster import C0, T, project, read_rest, save_torch, shade
from .backing import PhotographicBacking
from .data import SplitSpec, TrainingSamples
from .losses import at_rate, band, make_optimizer, percept, radius_loss


@torch.no_grad()
def seed_canonical(base_avatar, orig_field_npz: Path | None = None, restore_hair: bool = True):
    """Extract canonical volumetric Gaussian cloud from BaseAvatarState, preserving full hair anisotropy."""
    r, b = base_avatar.rig, base_avatar.binding
    R, k = r.R_c[b], r.k_c[b, None]
    x = r.T_c[b] + (R @ (base_avatar.mu_local * k).unsqueeze(-1)).squeeze(-1)
    q = rotmat_to_quat(R @ quat_to_rotmat(base_avatar.q_local))
    uv = torch.minimum(base_avatar.log_s_local.clamp(-4.5, 2.5).exp() * k, base_avatar.max_scale_tbl[base_avatar.part_id, None])
    s = torch.cat((uv, (0.36 * uv.amin(1, keepdim=True)).clamp_min(0.017)), 1)
    o = base_avatar.op_logit.sigmoid()
    c = base_avatar.sh0[:, 0] * C0
    H = base_avatar.shN.detach().clone()
    if restore_hair:
        if orig_field_npz is None:
            raise ValueError("Hair restoration requires the attached free-space field archive")
        with np.load(orig_field_npz, allow_pickle=False) as orig:
            h = base_avatar.part_id == 1
            n = int(orig["count"])
            count = int(h.sum())
            if n < 0 or count == 0 or count != len(orig["x"]) - n:
                raise ValueError("Inconsistent free-space hair population")
            old = T(orig["x"][n:], device=x.device)
            if not (x[h] - old).norm(dim=1).median() < 1.0:
                raise ValueError("Free-space hair does not match the registered actor")
            for arr, key in zip([x, q, s, o, c, H], "xqsocH"):
                source = T(orig[key][n:], device=x.device)
                if source.shape != (count, *arr.shape[1:]) or not source.isfinite().all():
                    raise ValueError(f"Invalid free-space hair values for {key}")
                arr[h] = source
    return x, q, s, o, c, H


def _apply_rest_optics(base_avatar, x, o, c, H, V, W):
    pos = -(W[:3, :3].T @ W[:3, 3])
    for side, (name, idx) in enumerate((("right", base_avatar.eye_right_idx), ("left", base_avatar.eye_left_idx))):
        xi = x[idx]
        xi = xi + base_avatar._corneal_refraction_shift(xi, V, pos, name)
        x = x.index_copy(0, idx, xi)
        ao = base_avatar._lid_ao_side(xi, V, side)
        c = c.index_copy(0, idx, c[idx] * ao)
        H = H.index_copy(0, idx, F.pad(H[idx, :3] * ao[:, None], (0, 0, 0, 12)))
    o = o.index_fill(0, base_avatar.cornea_idx, 0.0)
    return x, o, c, H


def _draw_rest(base_avatar, V, X, W, K, bg, eps: float, extra=None):
    x, q, s, o, c, H = X
    x, o, c, H = _apply_rest_optics(base_avatar, x, o, c, H, V, W)
    pos = -(W[:3, :3].T @ W[:3, 3])
    rgb = shade(c, H, F.normalize(x - pos, dim=-1))
    return project(x, q, s, o, rgb, W, K, bg, eps=eps, extra=extra)


def train_canonical_rest(
    base_avatar,
    W_np: np.ndarray,
    K_np: np.ndarray,
    neutral_u8: np.ndarray,
    out_dir: str | Path,
    *,
    orig_field_npz: Path | None = None,
    original_u8: np.ndarray | None = None,
    split: SplitSpec | None = None,
    epochs: int = 8,
    eps: float = 0.09,
    seed: int = 23536,
) -> Path:
    """Fit canonical rest volumetric Gaussians on calibrated neutral views while pinning hidden oral interiors."""
    split = split or SplitSpec(neutral_count=len(W_np))
    torch.manual_seed(seed)
    rng = np.random.default_rng(42)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    dev = base_avatar.binding.device

    V = base_avatar.rig.V_rest
    W, K = T(W_np, device=dev), T(K_np, device=dev)
    ims = torch.as_tensor(neutral_u8, dtype=torch.uint8, device=dev)
    bg = base_avatar.bg

    x0, q0, s0, o0, c0, h0 = seed_canonical(base_avatar, orig_field_npz, restore_hair=(orig_field_npz is not None))
    x, q, ls, op, c, H = [a.clone() for a in (x0, q0, s0.log(), torch.logit(o0.clamp(1e-5, 1.0 - 1e-5)), c0, h0)]

    valid = (base_avatar.part_id <= 5) | (base_avatar.part_id == 6)
    pinned = (~valid).nonzero().flatten()
    immobile = (base_avatar.part_id != 1) & (base_avatar.part_id != 0)
    trust = torch.where(immobile, 0.28, torch.where(base_avatar.part_id == 1, 1.25, 0.47))[:, None]
    limit = s0.clamp_min(0.048) * 1.65

    def field():
        return x, F.normalize(q, dim=-1), torch.minimum(limit, ls.exp()).clamp_min(0.012), op.sigmoid(), c, H

    rates = [(x, 0.012), (q, 0.0020), (ls, 0.007), (op, 0.026), (c, 0.0067), (H, 0.00125)]
    adam = make_optimizer(rates)
    train_ids = split.neutral_train()
    pair = PhotographicBacking(original_u8, neutral_u8.shape, train_ids, dev) if original_u8 is not None else None

    for ep in range(1, epochs + 1):
        at_rate(adam, max(0.05, 0.5 + 0.5 * np.cos(np.pi * (ep - 1) / epochs)))
        for i in rng.permutation(train_ids):
            adam.zero_grad(set_to_none=True)
            y, alpha, _, _ = _draw_rest(base_avatar, V, field(), W[i], K[i], bg, eps)
            target = ims[i].float() / 255.0
            loss = percept(y, target)
            if pair is not None:
                loss = loss + pair.loss(i, y, alpha, target, bg)
            reg = 0.002 * ((x - x0) / trust).square().mean() + 0.00022 * (ls - s0.log()).square().mean()
            (loss + reg).backward()
            for a, _ in rates:
                if a.grad is not None:
                    a.grad.index_fill_(0, pinned, 0.0)
            adam.step()
            with torch.no_grad():
                x.clamp_(x0 - trust, x0 + trust)
                q.copy_(F.normalize(q, dim=-1))
        print("canonical", ep, len(train_ids), "frames", flush=True)
        save_torch(
            dest / "rest.pt",
            **dict(zip("xqsocH", [t.detach() for t in field()])),
            eps=eps,
            epoch=ep,
            binding=base_avatar.binding,
            part=base_avatar.part_id,
        )
    return dest / "rest.pt"


def contribution_map(base_avatar, V, X, W, K, ims, bg, ids, eps: float):
    """Adjoint color-compositing visibility, photometric error, and signed/unsigned HF residual per splat."""
    dev = X[0].device
    total = torch.zeros(len(X[0]), 4, device=dev)
    peak = total[:, 0].clone()
    for j in ids:
        v = torch.zeros(len(X[0]), 4, device=dev, requires_grad=True)
        y, _, feat, _ = _draw_rest(base_avatar, V, X, W[j], K[j], bg, eps, v)
        y = y.detach()
        z = ims[j].float() / 255.0
        b = band(y) - band(z)
        e = (y - z).abs().mean(-1)
        w = torch.stack([torch.ones_like(e), e, b, b.abs()], dim=-1)
        s = torch.autograd.grad(feat, v, w)[0]
        total += s
        peak = torch.maximum(peak, s[:, 1])
    n = total[:, 0].clamp_min(1e-6)
    err = total[:, 1] / n
    fluct = (total[:, 3] - total[:, 2].abs()).clamp_min(0.0) / n
    merit = (err + 0.025 * peak.sqrt() + fluct * 1.7) * (n / (n + 4.0)) ** 0.38
    return merit, total, peak


def subdivide_neutral(X, parents, part_id, merit, total, ratio: float = 1.0, allow_eye: bool = False):
    """Moment- and optical-depth-matched neutral volumetric subdivision by adjoint error merit."""
    x, q, s, o, c, H = X
    p = part_id[parents]
    longest, axis = s.max(dim=-1)
    good = (total[:, 0] > 0.65) & (longest > 0.128) & (longest < 3.3) & (o > 0.075)
    regions = [
        ((p == 0) & (x[:, 2] < -30) & (x[:, 1] < 76), 55000),
        (p == 1, 51000),
        ((p == 0) & ((x[:, 2] >= -30) | (x[:, 1] >= 76)), 8000),
        ((p >= 2) & (p <= 5), 4800),
    ]
    if allow_eye:
        regions.append((p == 6, 2300))
    ids = []
    for mask, num in regions:
        idx = (good & mask).nonzero().flatten()
        if not len(idx):
            continue
        rank = merit[idx] * (longest[idx].clamp(0.2, 1.3) ** 0.2)
        ids.append(idx[rank.topk(min(int(num * ratio), len(rank))).indices])
    if not ids:
        return X, parents
    k = torch.cat(ids)
    axis3 = F.one_hot(axis[k], 3).float()
    off = (quat_to_rotmat(q[k]) @ (s[k] * axis3).unsqueeze(2)).squeeze(2)
    shrink = 0.77
    offset = (1.0 - shrink * shrink) ** 0.5
    half = s[k] * (1.0 - (1.0 - shrink) * axis3)
    child_o = 1.0 - (1.0 - o[k]).clamp_min(1e-5) ** (0.5 / shrink)
    new = [torch.cat([a, a[k]]) for a in X]
    new[0][k] = x[k] - off * offset
    new[0][len(x) :] = x[k] + off * offset
    for ind, val in [(2, half), (3, child_o)]:
        new[ind][k] = val
        new[ind][len(x) :] = val
    return tuple(new), torch.cat([parents, parents[k]])


def train_detail_rest(
    base_avatar,
    source_rest_pt: str | Path,
    W_np: np.ndarray,
    K_np: np.ndarray,
    neutral_u8: np.ndarray,
    out_dir: str | Path,
    *,
    split: SplitSpec | None = None,
    ratio: float = 1.0,
    eps: float = 0.08,
    epochs: int = 9,
    focus: int = 2,
    seed: int = 217,
    original_u8: np.ndarray | None = None,
) -> Path:
    """Adjoint-guided neutral volumetric subdivision and microtexture refinement."""
    split = split or SplitSpec(neutral_count=len(W_np))
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = base_avatar.binding.device

    V = base_avatar.rig.V_rest
    W, K = T(W_np, device=dev), T(K_np, device=dev)
    ims = torch.as_tensor(neutral_u8, dtype=torch.uint8, device=dev)
    bg = base_avatar.bg
    ids = split.neutral_train()
    pair = PhotographicBacking(original_u8, neutral_u8.shape, ids, dev) if original_u8 is not None else None

    X, parents, src_eps = read_rest(source_rest_pt, device=dev)
    if ratio > 0:
        score, mass, peak = contribution_map(base_avatar, V, X, W, K, ims, bg, ids, src_eps)
        save_torch(out / "visible.pt", score=score, mass=mass, peak=peak)
        X, parents = subdivide_neutral(X, parents, base_avatar.part_id, score, mass, ratio)

    x0, q0, s0, o0, c0, h0 = X
    x, q, ls, op, c, H = [a.clone() for a in (x0, q0, s0.log(), torch.logit(o0.clamp(1e-5, 1.0 - 1e-5)), c0, h0)]
    part = base_avatar.part_id[parents]
    pinned = (part > 6).nonzero().flatten()
    trust = torch.where(part == 1, 0.6, torch.where(part == 0, 0.23, 0.12))[:, None]
    limit = s0.clamp_min(0.05) * 1.7
    ref_s = s0.log()

    def field():
        return x, F.normalize(q, dim=1), ls.exp().clamp_min(0.012).minimum(limit), op.sigmoid(), c, H

    rates = [(x, 0.0055), (q, 0.0012), (ls, 0.006), (op, 0.024), (c, 0.0058), (H, 0.00058)]
    adam = make_optimizer(rates)
    priority = [*range(26), 0, 0, 1, 1, 2, 3, 4, 5, 10, 14, 20]
    sharp = np.array([i for i in priority if i in ids], dtype=int)

    for ep in range(1, epochs + 1):
        at_rate(adam, max(0.055, 0.5 + 0.5 * np.cos(np.pi * (ep - 1) / epochs)))
        schedule = np.r_[ids, np.tile(sharp, focus)] if len(sharp) else ids
        for i in rng.permutation(schedule):
            adam.zero_grad(set_to_none=True)
            pred, alpha, _, _ = _draw_rest(base_avatar, V, field(), W[i], K[i], bg, eps)
            tar = ims[i].float() / 255.0
            gain = 1.35 if i < 30 else (0.88 if i < 240 else 0.52)
            loss = percept(pred, tar) + gain * radius_loss(pred, tar)
            if pair is not None:
                loss = loss + pair.loss(i, pred, alpha, tar, bg)
            reg = 0.001 * ((x - x0) / trust).square().mean() + 0.00015 * (ls - ref_s).square().mean()
            (loss + reg).backward()
            for a, _ in rates:
                if a.grad is not None:
                    a.grad.index_fill_(0, pinned, 0.0)
            adam.step()
            with torch.no_grad():
                x.clamp_(x0 - trust, x0 + trust)
                q.copy_(F.normalize(q, dim=-1))
        print("detail", ep, len(schedule), "frames", len(x), "splats", flush=True)
        save_torch(
            out / "rest.pt",
            **dict(zip("xqsocH", [t.detach() for t in field()])),
            eps=eps,
            parents=parents,
            part=part,
            binding=base_avatar.binding[parents],
            epoch=ep,
        )
    return out / "rest.pt"


@torch.no_grad()
def recombine_mobile_rest(base_avatar, detail_rest_pt: str | Path, out_dir: str | Path) -> Path:
    """Recombine refined static hair/skin with uncorrupted rigged ocular/oral mobile sources."""
    r = base_avatar.rig
    z = seed_canonical(base_avatar, orig_field_npz=None, restore_hair=False)
    n = len(base_avatar.binding)
    array, p, eps = read_rest(detail_rest_pt, device=base_avatar.binding.device)
    if not torch.equal(p[:n], torch.arange(n, device=p.device)):
        raise ValueError("The detailed field must retain the ordered stage-two parent prefix")
    ids = base_avatar.part_id.cpu().numpy()
    edge = np.concatenate([np.concatenate(u) for u in r.eye_rims])
    epoints = r.V_rest_np[edge]
    lipface = r.G["upper_lip"] | r.G["lower_lip"]
    lp = r.V_rest_np[lipface]
    X = z[0].cpu().numpy()
    de = cKDTree(epoints).query(X, workers=4)[0]
    dl = cKDTree(lp).query(X, workers=4)[0]
    movable = torch.as_tensor((ids >= 2) | ((ids == 0) & ((de < 7.8) | (dl < 4.5))), device=p.device)
    sel = torch.ones_like(p, dtype=torch.bool)
    sel[n:] = ~movable[p[n:]]
    mp = movable[p[sel]]
    values = []
    for q, q0 in zip(array, z):
        merged = q[sel].clone()
        merged[mp] = q0[p[sel][mp]]
        values.append(merged)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    save_torch(
        dest / "rest.pt",
        **dict(zip("xqsocH", values)),
        eps=eps,
        parents=p[sel],
        part=base_avatar.part_id[p[sel]],
        binding=base_avatar.binding[p[sel]],
        mobile=mp,
    )
    return dest / "rest.pt"


def scan_motion_coverage(net, samples: TrainingSamples, out_dir: str | Path, skip: int = 1, *,
                         directional: bool = False) -> Path:
    """Accumulate per-Gaussian transmittance-weighted error across training poses and occlusion."""
    S = samples.S
    A = net.A
    if skip < 1:
        raise ValueError("skip must be positive")
    stats = torch.zeros(len(S.ranges) + 1, len(A.x), 8, device=A.x.device)
    extra = {}
    if directional:
        from .directional import axis_energy, edge_tensor

        extra["directions"] = stats.new_zeros(*stats.shape[:2], 3)
    for k in range(len(stats)):
        frames = S.split.neutral_train()[:: 2 * skip] + S.size if k == 0 else S.training(k)[::skip]
        print("scan", k, len(frames), "registered frames", flush=True)
        for i in frames:
            samples.verify(i)
            e, g, W, K = samples.args(i)
            with torch.no_grad():
                record = getattr(A, "record_surface", False)
                try:
                    if directional:
                        A.record_surface = True
                    (x, cov, o, c), _, _, _, _ = net.field(e, g, W)
                finally:
                    if directional:
                        A.record_surface = record
            u = torch.zeros(len(x), 9 if directional else 6, device=x.device, requires_grad=True)
            y, _, feat, _ = project(x, None, None, o, c, W, K, A.bg, 720, A.eps, u, cov)
            y = y.detach()
            z = samples.target(i)
            target_b = band(z)
            pred_b = band(y)
            b = pred_b - target_b
            err = (y - z).abs().mean(-1)
            h = torch.stack([torch.ones_like(err), err, b, b.abs(), target_b.abs(), pred_b.abs()], -1)
            if directional:
                h = torch.cat([h, edge_tensor(z, y)], dim=-1)
            adj = torch.autograd.grad(feat, u, h)[0]
            if directional:
                extra["directions"][k, A.face] += axis_energy(
                    x[A.face], A.deformed_support, W, K, adj[A.face, 6:])
            stats[k, :, :6] += adj[:, :6]
            stats[k, :, 6] = torch.maximum(stats[k, :, 6], adj[:, 0])
            stats[k, :, 7] = torch.maximum(stats[k, :, 7], adj[:, 3])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_torch(out / "visibility.pt", mass=stats, **extra)
    return out / "visibility.pt"


@torch.no_grad()
def grow_motion_aware_density(net, visibility_pt: str | Path, dest_dir: str | Path, ratio: float = 1.0) -> torch.Tensor:
    """Motion-aware 1-axis & 2-axis moment-matched Gaussian subdivision into the dense canonical field."""
    A = net.A
    scan = torch.load(visibility_pt, map_location=A.x.device, weights_only=True)
    evidence = scan["mass"]
    per = evidence[:, :, :6]
    exposure = per[:, :, 0]
    b = per[:, :, 3] - per[:, :, 2].abs()
    hf = per[:, :, 4]
    lack = (hf - per[:, :, 5]).clamp_min(0.0)
    merit = (b * 1.75 + hf * 0.78 + lack * 1.1 + 0.10 * per[:, :, 1]) / (exposure + 4.0)
    repeat = (exposure > 0.8).sum(0)
    strength = merit.amax(0) * 0.64 + merit.mean(0) * 0.36
    axes = A.s.argsort(dim=1, descending=True)
    size = A.s.gather(1, axes)
    strength *= size[:, 0].clamp(0.16, 1.0) ** 0.56

    p = A.part
    x, y, z = A.x.unbind(1)
    f = (p == 0) & (z < -34) & ((x - 4).abs() < 64) & (y < 120) & (y > -39)
    eye = f & (y < 19) & (y > -22)
    mid = f & ~eye & (y < 85)
    jaw = f & (y >= 85)
    regions = [
        (eye, 21800, 4300), (mid, 32300, 4100), (jaw, 7200, 1400),
        (p == 6, 6100, 1800), ((p >= 2) & (p <= 5), 11400, 2200),
        (p == 8, 1950, 250), (p == 9, 5250, 3400), (p == 10, 4600, 2350), (p == 11, 2000, 1400),
    ]
    children, cross = [], []
    for area, count_n, both_n in regions:
        ok = area & (size[:, 0] > 0.15) & (A.o > 0.025) & (exposure.sum(0) > 3.0) & ((repeat >= 2) | (exposure.amax(0) > 21.0))
        ids = ok.nonzero().flatten()
        ids = ids[strength[ids].argsort(descending=True)[: int(count_n * ratio)]]
        children.append(ids)
        large = (size[ids, 1] > 0.17) & (size[ids, 1] > 0.34 * size[ids, 0])
        cross.append(ids[large][: int(both_n * ratio)])

    k = torch.cat(children)
    four = torch.cat(cross)
    if "directions" in scan:
        from .directional import choose_axes

        directed = choose_axes(axes, size, scan["directions"])
        # Four-way splits already sample both directions.
        directed[four] = axes[four]
        print("Edge-directed splits", int((directed[k, 0] != axes[k, 0]).sum()), "/", len(k), flush=True)
        axes = directed
    if len(k.unique()) != len(k):
        raise ValueError("Overlapping growth regions would subdivide a parent twice")
    parent = torch.cat((torch.arange(len(p), device=p.device), k, four, four))

    sigma = 0.742

    def offset(sel, ax):
        dirs = F.one_hot(axes[sel, ax], 3).float()
        delta = (A.R[sel] @ (A.s[sel] * dirs)[:, :, None]).squeeze(-1)
        return delta * (1.0 - sigma * sigma) ** 0.5

    x2 = A.x[parent].clone()
    count = torch.zeros(len(p), device=p.device, dtype=torch.long)
    count[k] = 1
    count[four] = 2
    slots = torch.zeros(len(p), device=p.device, dtype=torch.long)
    slots[k] = len(p) + torch.arange(len(k), device=p.device)
    x2[k] -= offset(k, 0)
    x2[slots[k]] += offset(k, 0)
    shift = offset(four, 1)
    x2[four] -= shift
    x2[slots[four]] -= shift
    start = len(p) + len(k)
    x2[start : start + len(four)] = x2[four] + 2 * shift
    x2[start + len(four) :] = x2[slots[four]] + 2 * shift
    scale = A.s.clone()
    scale[k, axes[k, 0]] *= sigma
    scale[four, axes[four, 1]] *= sigma
    op = A.o.clone()
    op[k] = -torch.expm1(torch.log1p(-A.o[k].clamp_max(0.9999999)) * (0.5 / sigma) ** count[k])

    dest = Path(dest_dir)
    dest.mkdir(exist_ok=True, parents=True)
    save_torch(
        dest / "rest.pt",
        x=x2, q=A.q[parent], s=scale[parent], o=op[parent],
        c=A.c[parent], H=A.H[parent], parents=A.parent[parent], eps=0.065,
    )
    save_torch(dest / "origin.pt", src=parent)
    return parent


@torch.no_grad()
def transfer_response_weights(parent: torch.Tensor, src, dest):
    """Transfer regional Response parameters from a base topology to a densified child topology."""
    a, b = src.A, dest.A
    if (parent.shape != b.parent.shape or parent.dtype != torch.long or (parent < 0).any()
            or (parent >= len(a.parent)).any() or not torch.equal(a.parent[parent], b.parent)):
        raise ValueError("The dense origin map does not match the source and destination rest fields")

    def corr(old, new):
        loc = torch.full((len(a.x),), -1, device=a.x.device, dtype=torch.long)
        loc[old] = torch.arange(len(old), device=loc.device)
        return loc[parent[new]]

    for x_part, y_part in zip(src.parts, dest.parts, strict=True):
        y_part.mapper.load_state_dict(x_part.mapper.state_dict())
        rows = torch.full((len(a.r.V_rest),), -1, device=a.x.device, dtype=torch.long)
        rows[x_part.vertices] = torch.arange(len(x_part.vertices), device=a.x.device)
        vi = rows[y_part.vertices]
        val = x_part.offset.reshape(x_part.offset.shape[0], -1, 3)[:, vi]
        val[:, vi < 0] = 0.0
        y_part.offset.copy_(val.flatten(1))
        rel = corr(a.face[x_part.index], b.face[y_part.index])
        val = x_part.detail.reshape(x_part.detail.shape[0], -1, 11)[:, rel]
        val[:, rel < 0] = 0.0
        y_part.detail.copy_(val.flatten(1))
    dest.appearance.load_state_dict(src.appearance.state_dict())
    eye = corr(a.globe, b.globe)
    if (eye < 0).any():
        raise ValueError("Missing globe ancestor in the source field")
    dest.eyeshine.copy_(src.eyeshine[:, eye])
    ids = corr(src.iw, dest.iw)
    if (ids < 0).any():
        raise ValueError("Missing oral or ocular ancestor in the source field")
    dest.inner.copy_(src.inner[ids])
    return dest
