"""Stage 1-2: Free-space multiview 3DGS reconstruction, SH3 upgrade, surface attachment, and hair/ear separation.

Retains the complete pre-attachment workflow:
1. Free-space 3DGS reconstruction from calibrated multiview orbit cameras (preserving full hair volume, curls, wisps, and ears).
2. Degree-3 spherical harmonic (SH3) view-dependent appearance upgrade.
3. Exact closest-simplex attachment onto the GNM head mesh (interior + all 3 edges, eye/lip cross-seam isolation).
4. Volumetric hair/ear preservation separated cleanly from resampled facial/cervical skin surfels.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F

from ..raster import C0, T, ensure_gsplat
from .backing import PhotographicBacking
from .data import DEFAULT_NEUTRAL_CHECK
from .error_volume import ErrorGuide, ErrorVolume, relocate_splats, subject_mask
from .losses import (
    FeatureLoss,
    PLAIN,
    Refinement,
    ViewGate,
    at_rate,
    freespace_crit,
    hold_views,
    make_optimizer,
    matte_loss,
    over_backdrop,
    random_backdrop,
)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(1e-8, np.linalg.norm(v, axis=-1, keepdims=True))


def _mesh_frames(tri: np.ndarray) -> np.ndarray:
    e1 = _unit(tri[:, 1] - tri[:, 0])
    n = _unit(np.cross(e1, tri[:, 2] - tri[:, 0]))
    e2 = np.cross(n, e1)
    return np.stack([e1, e2, n], axis=-1).astype(np.float32)


def usable_points(points_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spacing of the points, and which of them are neither loose nor far from the head."""
    spacing = cKDTree(points_mm).query(points_mm, 4)[0][:, 1:].mean(1)
    return spacing, (spacing < 9.0) & (np.linalg.norm(points_mm, axis=1) < 225.0)


def _draw_freespace(
    data: list[torch.Tensor],
    W: torch.Tensor,
    K: torch.Tensor,
    bg: torch.Tensor,
    res: int = 720,
    eps: float = 0.15,
    *,
    with_alpha: bool = False,
    absgrad: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    rasterization, _ = ensure_gsplat()
    x, q, s, o, c = data[:5]
    degree = None
    if len(data) > 5:
        degree = 3
        c = torch.cat([((c - 0.5) / C0)[:, None], data[5]], 1)
    rgb, a, info = rasterization(
        x, q, s, o, c, W[None], K[None], res, res,
        packed=False, eps2d=eps, near_plane=1.0, far_plane=5000.0, sh_degree=degree, absgrad=absgrad,
    )
    image = rgb[0] + (1.0 - a[0]) * bg
    if absgrad:
        return image, info["means2d"]
    return (image, a[0]) if with_alpha else image


def train_freespace_3dgs(
    W_np: np.ndarray,
    K_np: np.ndarray,
    images_u8: np.ndarray,
    points_mm: np.ndarray,
    colors_u8: np.ndarray,
    *,
    init_cloud: dict[str, np.ndarray] | None = None,
    holdout: tuple[int, ...] = DEFAULT_NEUTRAL_CHECK[:6],
    epochs: int = 10,
    bg_value: float = 0.8,
    device: str = "cuda",
    seed: int = 57,
    error_budget: int = 40_000,
    refine: tuple[int, int, int] = (300, 1800, 400),
    room: int | None = None,
    outside: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, np.ndarray]:
    """Optimize a free-space multiview 3DGS field directly in capture-space millimeters.

    With a nonzero `error_budget`, splats too faint to change any pixel move to
    where a tomographic error volume finds the remaining error, over the
    `refine` range of iterations. The number of splats stays fixed.
    Splats that `outside` marks move as well. At most `room` points are added,
    those farthest from their neighbors first.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 36)
    dev = torch.device(device)

    W = T(W_np, device=dev)
    K = T(K_np, device=dev)
    src = torch.as_tensor(images_u8, dtype=torch.uint8, device=dev)
    bg = torch.full((3,), bg_value, dtype=torch.float32, device=dev)

    rad, keep = usable_points(points_mm)
    if room is not None and keep.sum() > room:
        keep[np.argsort(np.where(keep, -rad, np.inf), kind="stable")[room:]] = False

    if init_cloud is not None:
        x = T(np.vstack((init_cloud["x"], points_mm[keep])), device=dev)
        q = F.normalize(torch.cat((T(init_cloud["q"], device=dev), torch.randn(int(keep.sum()), 4, device=dev)), dim=0), dim=1)
        s = T(np.vstack((init_cloud["s"], rad[keep, None].clip(0.48, 3.2) * [0.92, 0.92, 0.6])), device=dev).log()
        o = torch.logit(T(np.r_[init_cloud["o"], np.full(int(keep.sum()), 0.23)], device=dev).clamp(0.006, 0.994))
        c = torch.logit(T(np.vstack((init_cloud["c"], colors_u8[keep] / 255.0)), device=dev).clamp(0.006, 0.994))
    else:
        x = T(points_mm[keep], device=dev)
        q = F.normalize(torch.randn(int(keep.sum()), 4, device=dev), dim=1)
        s = T(rad[keep, None].clip(0.48, 3.2) * [0.92, 0.92, 0.6], device=dev).log()
        o = torch.logit(torch.full((int(keep.sum()),), 0.23, device=dev))
        c = torch.logit(T(colors_u8[keep] / 255.0, device=dev).clamp(0.006, 0.994))

    opt = make_optimizer([(x, 0.065), (q, 0.002), (s, 0.009), (o, 0.025), (c, 0.028)])

    def field():
        return [x, F.normalize(q, dim=1), s.exp().clamp(0.017, 12.0), o.sigmoid(), c.sigmoid()]

    train_ids = [i for i in range(len(W)) if i not in holdout]
    res = int(images_u8.shape[1])
    guide, step = None, 0
    if error_budget:
        distance = float(W[:, 2, 3].median())
        volume = ErrorVolume(x.detach().cpu().numpy(), error_budget, pixel=3.0 * distance / float(K[:, 0, 0].median()),
                             distance=distance, steps=refine[1], seed=seed, device=dev)
        guide = ErrorGuide(volume, len(x), warmup=refine[0], seed=seed)
        pull = x.new_zeros((len(x), 2))
    for ep in range(epochs):
        if ep in (5, 8):
            for g in opt.param_groups:
                g["lr"] *= 0.52
        for j in rng.permutation(train_ids):
            step += 1
            opt.zero_grad(set_to_none=True)
            a = field()
            watch = guide is not None and step <= refine[1]
            pred = _draw_freespace(a, W[j], K[j], bg, res=res, absgrad=watch)
            if watch:
                pred, means = pred
            target = src[j].float() / 255.0
            loss = freespace_crit(pred, target) + 0.0015 * torch.relu(a[2].amax(1) - 4.0).mean()
            loss.backward()
            opt.step()
            if watch:
                grad = means.absgrad[0].norm(dim=-1)
                pull += torch.stack((grad, (grad > 0).float()), 1)
                guide.observe(*a[:4], W[j], K[j], pred, target, weight=subject_mask(target, bg_value))
                if step >= refine[0] and step % refine[2] == 0:
                    everything = torch.ones(len(x), dtype=torch.bool, device=dev)
                    idle = guide.redundant(everything)
                    if outside is not None:
                        idle |= outside(x)
                    sources = guide.sources(pull[:, 0] / pull[:, 1].clamp_min(1.0), int(idle.sum()), ~idle)
                    relocate_splats([x, q, s, o, c], opt, sources, torch.where(idle)[0][:len(sources)])
                    guide.volume.relocate()
                    if step < refine[0] + refine[2] or step + refine[2] > refine[1]:
                        print("Relocated", len(sources), "of", len(x), "splats at", step, flush=True)
                    guide.reset(len(x))
                    pull.zero_()

    with torch.no_grad():
        a = field()
        return {k: t.detach().cpu().numpy() for k, t in zip(("x", "q", "s", "o", "c"), a)}


def upgrade_freespace_sh3(
    cloud: dict[str, np.ndarray],
    W_np: np.ndarray,
    K_np: np.ndarray,
    rgba_u8: np.ndarray,
    bg_rgb: tuple[float, float, float] = (0.16, 0.17, 0.19),
    *,
    holdout: tuple[int, ...] = DEFAULT_NEUTRAL_CHECK,
    epochs: int = 8,
    sh_degree: int = 3,
    original_u8: np.ndarray | None = None,
    device: str = "cuda",
    seed: int = 57,
    refinement: Refinement = PLAIN,
) -> dict[str, np.ndarray]:
    """Refine a free-space 3DGS field with degree-3 spherical harmonics against matted multiview photos.

    A view ratio below one spends the first epoch finding the splats that need
    harmonics. Random backdrops need the original photographs beside the mattes.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 36)
    dev = torch.device(device)

    W = T(W_np, device=dev)
    K = T(K_np, device=dev)
    src = torch.as_tensor(rgba_u8, dtype=torch.uint8, device=dev)
    bg = T(bg_rgb, device=dev)

    x = T(cloud["x"], device=dev)
    q = T(cloud["q"], device=dev)
    S = T(cloud["s"], device=dev).log()
    O = torch.logit(T(cloud["o"], device=dev).clamp(1e-6, 1.0 - 1e-6))
    C = torch.logit(T(cloud["c"], device=dev).clamp(1e-6, 1.0 - 1e-6))
    rates = [(x, 0.023), (q, 0.0016), (S, 0.0065), (O, 0.042), (C, 0.023)]
    H = None
    if sh_degree > 0:
        H = torch.zeros((len(x), 15, 3), device=dev)
        rates.append((H, 0.00135))
    opt = make_optimizer(rates)

    def current_cloud():
        base = [x, F.normalize(q, dim=1), S.exp().clamp(0.017, 12.0), O.sigmoid(), C.sigmoid()]
        return base + ([H] if H is not None else [])

    def goal(j: int) -> torch.Tensor:
        im = src[j].float() / 255.0
        if im.shape[-1] == 4:
            return im[:, :, :3] * im[:, :, 3:] + bg * (1.0 - im[:, :, 3:])
        return im

    schedule = [1.0, 0.93, 0.80, 0.63, 0.50, 0.34, 0.22, 0.13, 0.085, 0.05]
    train_ids = [i for i in range(len(W)) if i not in holdout]
    res = int(rgba_u8.shape[1])
    pair = PhotographicBacking(original_u8, rgba_u8.shape, train_ids, dev) if original_u8 is not None else None
    if refinement.backdrop and pair is None:
        raise ValueError("Random backdrops need the original photographs beside the mattes")
    features = FeatureLoss.load(dev) if refinement.perceptual else None
    gate = ViewGate(H, refinement.view_ratio) if H is not None and refinement.view_ratio < 1.0 else None
    glossy, late, step = None, 0.75 * epochs * len(train_ids), 0

    for ep in range(epochs):
        at_rate(opt, schedule[min(ep, len(schedule) - 1)])
        if gate is not None and ep == 1:
            glossy = gate.close(H)
        for j in rng.permutation(train_ids):
            step += 1
            opt.zero_grad(set_to_none=True)
            pred, alpha = _draw_freespace(current_cloud(), W[j], K[j], bg, res=res, with_alpha=True)
            target = goal(j)
            loss = pair.loss(j, pred, alpha, target, bg) if pair is not None else 0.0
            if refinement.backdrop:
                coverage, trust = pair.matte(j, target, bg)
                loss = loss + refinement.backdrop * matte_loss(alpha, coverage, trust)
                # Keep the known backdrop where the photographs disagree about coverage.
                new = random_backdrop(bg, trust)
                pred, target = over_backdrop(pred, alpha, bg, new), over_backdrop(target, coverage, bg, new)
            loss = loss + freespace_crit(pred, target)
            if features is not None and step > late:
                loss = loss + refinement.perceptual * features(pred, target)
            loss.backward()
            if gate is not None and ep == 0:
                gate.observe(H)
            if glossy is not None:
                hold_views(H, glossy)
            opt.step()

    with torch.no_grad():
        keys = ("x", "q", "s", "o", "c", "H") if H is not None else ("x", "q", "s", "o", "c")
        return {k: t.detach().cpu().numpy() for k, t in zip(keys, current_cloud())}


def snap_to_triangles(p: np.ndarray, V: np.ndarray, F_idx: np.ndarray, faces: np.ndarray):
    """Exact closest points in each candidate triangle simplex including all three edges."""
    x, y, z = V[F_idx[faces]].transpose(2, 0, 1, 3)
    b = y - x
    c = z - x
    h = p[:, None] - x
    dp = lambda q, r: (q * r).sum(-1)
    a, d, e = dp(b, b), dp(b, c), dp(c, c)
    u, v = dp(b, h), dp(c, h)
    denom = np.maximum(1e-10, a * e - d * d)
    j = (u * e - v * d) / denom
    k = (v * a - u * d) / denom
    best = np.where((j >= 0) & (k >= 0) & (j + k <= 1), np.linalg.norm(h - b * j[..., None] - c * k[..., None], axis=-1), np.inf)
    w = np.stack([1 - j - k, j, k], -1)
    for q, r, l, m in [(x, y, 0, 1), (x, z, 0, 2), (y, z, 1, 2)]:
        t = (dp(p[:, None] - q, r - q) / np.maximum(dp(r - q, r - q), 1e-9)).clip(0, 1)
        length = np.linalg.norm(p[:, None] - q - t[..., None] * (r - q), axis=-1)
        test = length < best
        w[test] = 0
        w[:, :, l][test] = 1 - t[test]
        w[:, :, m][test] = t[test]
        best = np.minimum(best, length)
    return best, w


def attach_to_gnm_mesh(
    x: np.ndarray,
    V: np.ndarray,
    F_idx: np.ndarray,
    vertex_groups: dict[str, np.ndarray],
    workers: int = 5,
) -> dict[str, np.ndarray]:
    """Attach free-space 3D Gaussians one-to-one to the GNM mesh with eye/lip cross-seam isolation."""
    N = len(x)
    surf = (
        vertex_groups["skin_exterior"][F_idx].all(1)
        | vertex_groups["eye_sockets"][F_idx].all(1)
        | vertex_groups["eye_exteriors"][F_idx].all(1)
    )
    tri = V[F_idx]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=-1)
    valid = np.flatnonzero(surf & (area > 0.001))
    tree = cKDTree(tri[valid].mean(1))

    def closest(pts: np.ndarray):
        candidates = valid[tree.query(pts, 24)[1]]
        distances, bary = snap_to_triangles(pts, V, F_idx, candidates)
        j = np.argsort(distances, axis=1)[:, :4]
        n = np.arange(len(pts))[:, None]
        return candidates[n, j], bary[n, j], distances[n, j]

    with ThreadPoolExecutor(workers) as pool:
        sets = list(pool.map(closest, np.array_split(x, min(120, max(1, N)))))
    face, bary, d = [np.concatenate(k) for k in zip(*sets)]
    f = F_idx[face]
    base = (V[f] * bary[:, :, :, None]).sum(2)
    R = _mesh_frames(tri)
    offset = x[:, None] - base
    local = np.einsum("nkji,nkj->nki", R[face], offset)
    error = np.linalg.norm((base + np.einsum("nkij,nkj->nki", R[face], local)) - x[:, None], axis=-1)
    eye = vertex_groups["eye_exteriors"][f].all(2)
    upper = vertex_groups["upper_lip"][f].any(2)
    lower = vertex_groups["lower_lip"][f].any(2)
    same = (eye == eye[:, :1]) & ~(upper & lower[:, :1]) & ~(lower & upper[:, :1])
    same[:, 0] = True
    weight = same * np.exp(-0.5 * (d**2 - d[:, :1] ** 2) / 3.6**2)
    weight = (weight / weight.sum(1, keepdims=True)).astype(np.float32)
    assert np.isfinite(local).all() and error.max() < 0.001 and (bary > -0.0001).all()
    return dict(
        ids=np.arange(N, dtype=np.int32),
        face=face,
        bary=bary.astype(np.float32),
        local=local.astype(np.float32),
        weight=weight,
        distance=d[:, 0].astype(np.float32),
        eye=eye[:, 0],
    )


def skin_volume_mask(x: np.ndarray) -> np.ndarray:
    """Anatomical skin interior mask excluding posterior hair mass and ears."""
    a, y, z = x.T
    h = np.abs(a - 4.0)
    return (
        ((z < -32) & (y > -53) & (h < 71))
        | ((y > 32) & (z < -15) & (h < 73))
        | ((y > 59) & (z < 22) & (h < 71))
        | ((y > 95) & (z < 40) & (h < 90))
    )


def _cervical_share(weights, triangles, face, bary):
    """Share of optical depth represented by the photographed neck volume.

    The lower rim of the GNM template can extend well beyond the captured
    bust. Skinning weight follows this subject's jaw and lateral neck. Use
    the same continuous coordinate on the chart and the projected free field.
    """
    w = (weights[triangles[face]] * bary).sum(axis=1)
    t = ((w - 0.42) / 0.28).clip(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _share_opacity(opacity, share):
    """Factor transmittance so overlapping copies do not double extinction."""
    t = -np.expm1(share * np.log1p(-np.minimum(opacity, 1.0 - 1.e-7)))
    return np.where(share >= 1.0, opacity, t).astype(opacity.dtype)


def separate_hair_ears_and_resample_skin(
    static_cloud: dict[str, np.ndarray],
    F_idx: np.ndarray,
    vertex_groups: dict[str, np.ndarray],
    eye_rim_verts: np.ndarray,
    lip_rim_verts: np.ndarray,
    neutral_W: np.ndarray,
    neutral_K: np.ndarray,
    neutral_images: np.ndarray,
    seed: int = 1001,
    *,
    neck_weights: np.ndarray | None = None,
    skin_observations: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Preserve free volumetric hair wisps and ears while fitting & resampling smooth skin surfels."""
    rng = np.random.default_rng(seed)
    fp = lambda arr: np.asarray(arr, dtype=np.float32)

    def smooth(v: np.ndarray) -> np.ndarray:
        t = v.clip(0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    x, q, s, o, c, H, kd, f, w, v = [
        static_cloud[i].copy() for i in ("x", "q", "s", "o", "c", "H", "kind", "face", "bary", "rest")
    ]
    n_v = len(v)
    i_idx, j_idx = F_idx.flatten(), F_idx[:, [1, 2, 0]].flatten()
    A_sp = coo_matrix((np.ones(len(i_idx)), (i_idx, j_idx)), shape=(n_v, n_v)).tocsr()
    A_sp = (A_sp + A_sp.T).sign()
    A_sp = diags(1.0 / np.maximum(1.0, A_sp.sum(1).A1)) @ A_sp

    def normals(verts: np.ndarray):
        a, b, cv = verts[F_idx].transpose(1, 0, 2)
        cr = np.cross(b - a, cv - a)
        norm = np.linalg.norm(cr, axis=1)
        acc = np.zeros_like(verts)
        for col in F_idx.T:
            np.add.at(acc, col, cr)
        return _unit(acc), norm / 2.0

    def blend(verts: np.ndarray, fi: np.ndarray, bw: np.ndarray) -> np.ndarray:
        return (verts[F_idx[fi]] * bw[:, :, None]).sum(1)

    def quat_from_norm(norm: np.ndarray) -> np.ndarray:
        ax = _unit(np.cross([0.0, 1.0, 0.001], norm))
        ay = np.cross(norm, ax)
        return Rotation.from_matrix(np.stack([ax, ay, norm], -1)).as_quat()[:, [3, 0, 1, 2]].astype(np.float32)

    ext = vertex_groups["skin_exterior"]
    de = cKDTree(v[eye_rim_verts]).query(v)[0]
    dl = cKDTree(v[lip_rim_verts]).query(v)[0]
    n, _ = normals(v)
    h = np.abs(x[:, 0] - 4.0)
    z = x[:, 2]
    y = x[:, 1]
    ear = vertex_groups["ears"][F_idx[f]].any(1)

    root = blend(v, f, w)
    normal = _unit(blend(n, f, w))
    signed = ((x - root) * normal).sum(1)
    hair = ((y < -19) | ((h > 51) & (y < 50)) | ((h > 53) & (z > -16)) | (z > 2)) & (
        ((signed > 5.5) & (c[:, 0] < 0.44)) | ((c[:, 0] < 0.125) & (signed > 1.8))
    )
    keep = (kd == 0) & (~skin_volume_mask(x) | hair | ear)

    reliable = (kd == 0) & (~keep) & (np.abs(signed) < 7.0) & (c[:, 0] > 0.235) & (c[:, 0] > c[:, 2] + 0.02)

    def accumulate(arr: np.ndarray) -> np.ndarray:
        return np.bincount(F_idx[f[reliable]].ravel(), (arr[reliable, None] * w[reliable]).ravel(), minlength=n_v)

    disp = np.zeros(n_v)
    for _ in range(4):
        residual = signed - (disp[F_idx[f]] * w).sum(1)
        weight = (0.1 + o) ** 0.7 / (1.0 + (residual / 2.0) ** 2)
        num, den = accumulate(signed * weight), accumulate(weight)
        for _ in range(4):
            num, den = A_sp @ num, A_sp @ den
        disp = num / (den + 0.052)
    disp = disp.clip(-3.6, 4.0) * smooth((de - 2.0) / 7.0) * smooth((dl - 2.0) / 7.0) * ext
    if skin_observations is not None:
        from ...raw.surface_transfer import supported_displacement

        shift = supported_displacement(v, F_idx, vertex_groups, n, disp, skin_observations)
    else:
        shift = n * disp[:, None]
    v = fp(v + shift)

    n, area = normals(v)
    center = v[F_idx].mean(1)
    eye_d = de[F_idx].mean(1)
    lip_d = dl[F_idx].mean(1)
    active = ext[F_idx].all(1) & (~vertex_groups["ears"][F_idx].any(1)) & skin_volume_mask(center)
    density = np.where((center[:, 2] < -50) & (center[:, 1] > -32), 4.8, 1.58)
    density *= np.where((eye_d < 4.8) | (lip_d < 5.7), 0.24, 1.0)
    counts = (area * density * active + rng.random(len(F_idx))).astype(int)
    ids = np.repeat(np.arange(len(F_idx)), counts)
    off = np.arange(len(ids)) - np.repeat(counts.cumsum() - counts, counts)
    u = np.sqrt((off + 0.5) / counts[ids])
    vv = (off * 0.61803398875 + rng.random(len(counts))[ids]) % 1.0
    bary = fp(np.stack([1.0 - u, u * (1.0 - vv), u * vv], 1))

    p = blend(v, ids, bary)
    N_n = _unit(blend(n, ids, bary))
    radii = 0.94 / np.sqrt(density[ids])
    radii = np.where((eye_d[ids] < 5.7) | (lip_d[ids] < 6.7), 0.30, radii)
    size = np.stack([radii, radii, np.full_like(radii, 0.078)], 1).astype(np.float32)

    col = np.zeros_like(p)
    sumw = np.zeros((len(p), 1))
    res = neutral_images.shape[1]
    view_ids = [j for j in (0, 41, 53, 66, 77, 91, 177, 192, 204, 216, 227, 350) if j < len(neutral_W)]
    for j in view_ids:
        Wj, Kj = neutral_W[j], neutral_K[j]
        pc = p @ Wj[:3, :3].T + Wj[:3, 3]
        uv = (pc @ Kj.T)[:, :2] / np.maximum(pc[:, 2:3], 1.0)
        a_im = neutral_images[j][uv[:, 1].round().astype(int).clip(0, res - 1), uv[:, 0].round().astype(int).clip(0, res - 1)] / 255.0
        facing = (N_n @ (-Wj[2, :3])).clip(0.0, 1.0)
        wt = (facing**6 + 0.002) * np.where((a_im[:, 0] - a_im[:, 2] > 0.044) & (a_im[:, 0] > 0.26), 1.0, 0.03)
        wt *= np.where((j == 0) & (np.abs(p[:, 0] - 4.0) < 46.0), 3.0, 1.0)
        col += a_im * wt[:, None]
        sumw += wt[:, None]
    col = (col / np.maximum(sumw, 1e-8)).astype(np.float32)
    bad = (col[:, 0] < 0.235) & (p[:, 1] > 36) & (p[:, 2] > -70)
    col[bad] = [0.56, 0.36, 0.29]
    op = np.where((eye_d[ids] < 5.2) | (lip_d[ids] < 6.2), 0.098, 0.81).astype(np.float32)

    a_idx = np.where(np.isin(kd, [1, 2]))[0]
    if len(a_idx):
        anchor = blend(v, f[a_idx], w[a_idx])
        m_n = _unit(blend(n, f[a_idx], w[a_idx]))
        diff = x[a_idx] - anchor
        depth = (diff * m_n).sum(1, keepdims=True)
        shift = diff - depth * m_n
        shift *= np.minimum(1.0, 0.38 / np.maximum(1e-5, np.linalg.norm(shift, axis=1, keepdims=True)))
        x[a_idx] = anchor + shift + m_n * np.clip(depth, -0.18, 0.18)
        q[a_idx] = quat_from_norm(m_n)
        s[a_idx, :2] = s[a_idx, :2].clip(0.14, 0.56)
        s[a_idx, 2] = 0.065

    for material in (1, 2, 5, 6, 7, 8):
        ii = np.flatnonzero(kd == material)
        if not len(ii):
            continue
        k_nn = min(24, len(ii))
        dist, near = cKDTree(x[ii]).query(x[ii], k_nn)
        if k_nn == 1:
            dist, near = dist[:, None], near[:, None]
        ww = np.exp(-0.5 * (dist / np.maximum(0.25, dist[:, -1:] * 0.57)) ** 2)
        ww /= ww.sum(1, keepdims=True)
        base = (c[ii[near]] * ww[:, :, None]).sum(1)
        if material in (1, 2):
            reference = col[cKDTree(p).query(x[ii])[1]]
            base = base * 0.68 + 0.32 * reference
            if material == 1:
                base = 0.62 * base + 0.38 * np.array([0.665, 0.452, 0.376])
                o[ii] = np.clip(0.4 * o[ii] + 0.415, 0.3, 0.80)
            else:
                o[ii] = np.clip(0.68 * o[ii] + 0.22, 0.2, 0.72)
            s[ii, :2] = s[ii, :2].clip(0.214, 0.50)
        c[ii] = (0.09 * c[ii] + 0.91 * base).clip(0.005, 0.965)
        H[ii] *= 0.15 if material in (1, 2, 5) else 0.37

    if neck_weights is not None:
        weights = np.asarray(neck_weights, dtype=np.float32)
        if (weights.shape != (n_v,) or not np.isfinite(weights).all() or
                weights.min() < -1.e-4 or weights.max() > 1.0001):
            raise ValueError("Expected one finite neck weight per GNM vertex")
        # Keep the original anisotropic Gaussians with their measured SH,
        # including the underside. Never grow opaque template skin below it.
        free = _cervical_share(weights, F_idx, f, w)
        extra = (kd == 0) & ~keep & (free > 0)
        o[extra] = _share_opacity(o[extra], free[extra])
        keep |= extra & (o > 1.e-4)
        chart = 1.0 - _cervical_share(weights, F_idx, ids, bary)
        op = _share_opacity(op, chart)
        live = op > 1.e-4
        p, N_n, size, op, col, ids, bary = (v[live] for v in (p, N_n, size, op, col, ids, bary))

    src = np.r_[a_idx, np.flatnonzero((kd >= 3) & (kd <= 8)), np.flatnonzero(keep)]
    tag = np.r_[np.zeros(len(p), "i4"), kd[src]]
    arrays = {"x": x, "q": q, "s": s, "o": o, "c": c, "H": H, "bary": w}
    output = {
        k: fp(np.concatenate([value, arrays[k][src]]))
        for k, value in zip(
            ("x", "q", "s", "o", "c", "H", "bary"),
            (p, quat_from_norm(N_n), size, op, col, np.zeros((len(p), 15, 3), "f4"), bary),
        )
    }
    output.update(
        face=np.r_[ids, f[src]].astype("i4"),
        kind=tag,
        rest=v,
        count=np.int64(len(p) + len(src) - int(keep.sum())),
        skin=np.int64(len(p) + len(a_idx)),
    )
    if "pca" in static_cloud:
        output["pca"] = static_cloud["pca"]
    return output
