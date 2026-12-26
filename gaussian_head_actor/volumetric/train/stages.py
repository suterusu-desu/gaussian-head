"""Stage 6-9: Volumetric Response, Refined, Articulate, Dental, Ocular, Surface, Strain, Jowl, and Cervical trainers.

Each experimental stage consumes a calibrated parent. These individual objectives are
distinct from continuing to train an already deployed, fully assembled model.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

from ..context import AssetContext
from ..eyelids import mount_palpebral
from ..loader import restore_volumetric_model
from ..material import Footprint, Material
from ..optics import (
    attach_lens,
    mount_incident,
    mount_pigment,
    Sclera,
    mount_pupil_light,
    mount_scatter,
    mount_window,
    upgrade_ocular,
)
from ..raster import T, project, save_torch
from ..response import Articulate, Dental, Refined, Response
from ..skin_neck import (
    Cervical,
    Jowl,
    Limit,
    Mentalis,
    Strain,
    Surface,
    bind_body,
    cervical_region,
    jowl_region,
    load_torso_angles,
    jowl_active,
)
from .canonical_stage import transfer_response_weights
from .data import CaptureSequence, FineTrainingSamples, TrainingSamples
from .losses import at_rate, bbox, nn_clip, percept, radius_loss, robust
from .portrait import Portraits
from .supplemental import AdditionalViews


def train_response(
    ctx: AssetContext,
    seq: CaptureSequence,
    driver: str | Path,
    out_dir: str | Path,
    *,
    source_tag: str = "mobile",
    init_ckpt: str | Path | None = None,
    compact: bool = False,
    steps: int = 3600,
    rate: float = 1.0,
    temporal: float = 0.36,
    seed: int = 2607,
    device: str = "cuda",
    supplement_root: str | Path | None = None,
) -> Path:
    """Stage 6A: Base 4-part volumetric Response training with temporal flow and projected contact loss."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    if init_ckpt is not None:
        net = restore_volumetric_model(ctx, init_ckpt, device=dev)
    else:
        A = Material(ctx, source=source_tag, device=dev)
        net = Response(A, compact=compact)

    D = TrainingSamples(seq, driver, dev=dev)
    additional = AdditionalViews(supplement_root, seq, ctx, seed)
    groups = [dict(params=params, lr=lr, start=lr) for params, lr in net.groups()]
    adam = torch.optim.Adam(groups, eps=1.0e-9, fused=(dev.type == "cuda"))

    n = 0
    start = time.perf_counter()
    fitted = []
    print("response", len(net.A.x), "gaussians", steps, "steps", flush=True)
    while n < steps:
        prior = None
        for i in D.sample(rng):
            D.verify(i)
            alpha = 0.10 + 0.90 * (0.5 + 0.5 * np.cos(np.pi * n / steps))
            at_rate(adam, alpha * rate * min(1.0, 0.30 + n / 180.0))
            adam.zero_grad(set_to_none=True)
            y, _, p, reg, _, _, _ = net(*D.args(i), tags=True)
            loss = D.objective(i, y, p)
            mismatch = y - D.target(i)
            if prior is not None:
                loss = loss + temporal * D.timing(i, prior, mismatch)
            prior = mismatch.detach()
            (loss + reg).backward()
            additional.accumulate(net, n + 1)
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.28, foreach=True, error_if_nonfinite=True)
            adam.step()
            n += 1
            fitted.append(i)
            if n in (1, steps) or n % 100 == 0:
                print(f"{n}/{steps} frame {i} photo {loss.item():.7f} reg {reg.item():.7f}"
                      f" grad {norm.item():.6f} elapsed {time.perf_counter() - start:.1f}s", flush=True)
            if n >= steps:
                break
    net.write(out / "response.pt", n)
    report = dict(source=net.A.source, gaussians=len(net.A.x), init=init_ckpt is not None, rate=rate,
                  steps=n, seed=seed, temporal=temporal, compact=compact, unique_indices=len(set(fitted)),
                  fitted_indices=fitted)
    additional.report(report)
    (out / "fit.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return out / "response.pt"


def train_refined(
    ctx: AssetContext,
    seq: CaptureSequence,
    driver: str | Path,
    init_ckpt: str | Path,
    out_dir: str | Path,
    *,
    dense_origin_pt: str | Path | None = None,
    dense_context: AssetContext | None = None,
    dense_source_tag: str = "dense1",
    shared_skin: bool = False,
    steps: int = 7200,
    rate: float = 1.0,
    seed: int = 4912,
    device: str = "cuda",
    supplement_root: str | Path | None = None,
) -> Path:
    """Stage 6B: Densified Refined training with rigid dental arches, rim-gap, and velocity continuity."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    with torch.no_grad():
        src = restore_volumetric_model(ctx, init_ckpt, device=dev)
        if isinstance(src, Articulate) or (dense_origin_pt is not None and isinstance(src, Refined)):
            raise ValueError("Use a base response for density transfer or an intermediate Refined model to resume")
        if dense_origin_pt is not None:
            A = Material(dense_context or ctx, source=dense_source_tag, device=dev)
            parent = torch.load(dense_origin_pt, map_location=dev, weights_only=True)["src"]
            net = transfer_response_weights(parent, src, Refined(A, compact=src.compact))
        elif isinstance(src, Refined):
            net = src
        else:
            # A cold response trained on the dense rest needs the same transfer
            # as a densified parent, with an identity correspondence map.
            net = transfer_response_weights(
                torch.arange(len(src.A.x), device=dev), src, Refined(src.A, compact=src.compact)
            )

    D = FineTrainingSamples(seq, driver, dev=dev)
    portraits = Portraits(seq, dev)
    additional = AdditionalViews(supplement_root, seq, ctx, seed)
    groups = [dict(params=params, lr=lr, start=lr) for params, lr in net.groups()]
    shared_skin = shared_skin or hasattr(net, "skin_map")
    novel_steps = 0
    if shared_skin:
        from ..shared_skin import attach
        from .shared_skin import pose_bank, unpaired_loss

        bank = pose_bank(D, additional)
        if not hasattr(net, "skin_map"):
            attach(net, poses=bank)
        novel_rng = np.random.default_rng(seed + 1)
        groups.append(dict(params=net.skin_map.parameters(), lr=.014, start=.014))
        print("shared skin", net.fmt["shared_skin"], "observations", len(bank) - 1, flush=True)
    opt = torch.optim.Adam(groups, eps=1.0e-9, fused=(dev.type == "cuda"))

    n = 0
    start = time.perf_counter()
    fitted = []
    print("refine", len(net.A.x), "gaussians", steps, "steps", flush=True)
    while n < steps:
        prev = None
        for i in D.sample(rng):
            D.verify(i)
            n += 1
            alpha = 0.11 + 0.89 * (0.5 + 0.5 * np.cos(np.pi * n / steps))
            at_rate(opt, alpha * rate * min(1.0, 0.25 + n / 200.0))
            opt.zero_grad(set_to_none=True)

            A = net.A
            e, g, W, K = D.args(i)
            (x, cov, o, c), reg, _, V, _ = net.field(e, g, W)
            xy = (x @ W[:3, :3].T + W[:3, 3]) @ K.T
            uv = xy[:, :2] / xy[:, 2:].clamp_min(1.0)
            tag = A.tags if prev is None else torch.cat((A.tags, prev[1] - uv), 1)
            y, alpha_im, p, _ = project(x, None, None, o, c, W, K, A.bg, 720, A.eps, tag, cov)
            loss = D.objective(i, y, p)
            if i in portraits:
                # Keep the proxy's localized seal constraints and supplement
                # the whole-frame term with the original, finer observation.
                loss = loss + 0.35 * portraits.detail(i, net, (x, cov, o, c), W, K)
            mismatch = y - D.target(i)
            if i < D.S.size:
                gap = net.rim_gap(V)
                vertical = gap[:, :, 1]
                squeeze = F.smooth_l1_loss(vertical, torch.full_like(vertical, 0.44), reduction="none", beta=0.5)
                reg = reg + 0.0019 * (squeeze.mean(1) * D.seal[i]).sum() + 0.0018 * F.relu(-0.075 - vertical).square().mean()
            if prev is not None:
                velocity = torch.cat((p[:, :, -2:] / alpha_im.detach().clamp_min(0.25), alpha_im), 2)
                loss = loss + D.continuity(i, prev[0], mismatch, velocity)
            prev = (mismatch.detach(), uv.detach())

            (loss + reg).backward()
            additional.accumulate(net, n)
            if shared_skin and n % 6 == 0:
                (4. * unpaired_loss(net, bank, novel_rng)).backward()
                novel_steps += 1
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.28, foreach=True, error_if_nonfinite=True)
            opt.step()
            fitted.append(i)
            if n in (1, steps) or n % 100 == 0:
                print(f"{n}/{steps} frame {i} photo {loss.item():.7f} reg {reg.item():.7f}"
                      f" grad {norm.item():.6f} elapsed {time.perf_counter() - start:.1f}s", flush=True)
            if n >= steps:
                break
    net.write(out / "response.pt", n)
    report = dict(source=net.A.source, gaussians=len(net.A.x), rate=rate, steps=n, seed=seed,
                  unique_indices=len(set(fitted)), fitted_indices=fitted)
    additional.report(report)
    if shared_skin:
        report["shared_skin"] = dict(net.fmt["shared_skin"], unpaired_steps=novel_steps, observations=len(bank) - 1)
    (out / "fit.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return out / "response.pt"


def train_articulate(
    ctx: AssetContext,
    seq: CaptureSequence,
    driver: str | Path,
    init_ckpt: str | Path,
    forehead_npz: str | Path,
    out_dir: str | Path,
    *,
    steps: int = 2900,
    rate: float = 1.0,
    seed: int = 4924,
    device: str = "cuda",
) -> Path:
    """Stage 7A: Articulate (Frontalis forehead tissue + corneal Reflection) training."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    with torch.no_grad():
        src = restore_volumetric_model(ctx, init_ckpt, device=dev)
        net = Articulate(src.A, src.compact)
        missing, unexpected = net.load_state_dict(src.state_dict(), strict=False)
        assert not unexpected and all(p.startswith(("reflection.", "tissue.")) for p in missing)

    D = TrainingSamples(seq, driver, dev=dev)
    lens_data = np.load(forehead_npz)
    visible = lens_data["valid"]
    above = []
    for points in seq.hints:
        width = np.linalg.norm(points[33] - points[263])
        center = 0.5 * (points[105] + points[334])
        pt = center + [0.0, -0.28 * width]
        minxy = np.clip(pt - [0.42 * width, 0.19 * width], 0.0, 670.0)
        maxxy = np.clip(pt + [0.42 * width, 0.24 * width], 45.0, 720.0)
        above.append(bbox(np.stack([minxy, maxxy]), 4.0, 4.0))

    xy_glint = T(np.nan_to_num(seq.observed["glint_xy"]), device=dev)
    qual = T(seq.observed["glint_conf"], device=dev)
    aid = T(seq.observed["eye_conf"], device=dev)
    active = (lens_data["gain"][:, 1] > 0.0) & visible & (~seq.check)
    fold = np.flatnonzero(active & (lens_data["gain"][:, 1] > 6.5))
    subtle = np.flatnonzero(active & (lens_data["gain"][:, 1] > 2.0) & (lens_data["gain"][:, 1] <= 6.5))
    z_idx = np.arange(seq.size)
    valid = np.flatnonzero(~seq.check)
    gaze_hi = np.flatnonzero(
        (~seq.check) & ((z_idx >= seq.ranges[-1][0]) | ((z_idx < seq.dyn_size) & (np.linalg.norm(D.g[: seq.size].cpu().numpy(), axis=1) > 18.0)))
    )
    pools = [fold, subtle, gaze_hi, seq.training(5), valid, D.neutral]

    net.requires_grad_(False)
    heads = net.extra_groups()
    for ps, _ in heads:
        for p in ps:
            p.requires_grad_(True)
    opt = torch.optim.Adam([dict(params=ps, start=lr, lr=lr) for ps, lr in heads], eps=1.0e-9, fused=(dev.type == "cuda"))

    for n in range(1, steps + 1):
        pool = pools[int(rng.choice(len(pools), p=[0.20, 0.12, 0.22, 0.19, 0.23, 0.04]))]
        i = int(rng.choice(pool)) if len(pool) else int(rng.choice(valid))
        D.verify(i)
        at_rate(opt, rate * (0.18 + 0.82 * (0.5 + 0.5 * np.cos(np.pi * n / steps))))
        opt.zero_grad(set_to_none=True)
        y, _, _, reg, _, _, _ = net(*D.args(i))
        z = D.target(i)
        if i >= seq.size:
            loss = percept(y, z)
        else:
            b = D.box[i][0]
            vi, zi = y[b], z[b]
            g_pt = xy_glint[i]
            scale = (D.eye[i, :, 0, -1, 0] - D.eye[i, :, 0, 0, 0]).abs().clamp_min(23.0)
            d = (D.yx[b][:, :, None, :] - g_pt[None, None, :, :]) / scale[None, None, :, None]
            trust = (qual[i] * aid[i])[None, None]
            focus = (torch.exp(-0.5 * d.square().sum(-1) / 0.117**2) * trust).sum(2)
            motion = ((vi - zi).abs().mean(2) * focus).sum() / focus.sum().clamp_min(13.0)
            loss = percept(vi, zi) + 2.0 * radius_loss(vi, zi) + 0.21 * motion
            if visible[i]:
                area = above[i]
                loss = loss + 0.94 * percept(y[area], z[area]) + 2.45 * radius_loss(y[area], z[area])
        (loss + reg).backward()
        nn_clip(net)
        opt.step()

    net.write(out / "response.pt", steps)
    return out / "response.pt"


def train_dental(
    ctx: AssetContext,
    seq: CaptureSequence,
    driver: str | Path,
    init_ckpt: str | Path,
    out_dir: str | Path,
    *,
    with_aperture: bool = True,
    steps: int = 5600,
    rate: float = 1.0,
    seed: int = 4918,
    device: str = "cuda",
    appearance_views=None,
) -> Path:
    """Stage 7B: Dental & oral interior (+ optional Aperture) photometric/contact refinement."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    with torch.no_grad():
        src = restore_volumetric_model(ctx, init_ckpt, device=dev)
        net = src if isinstance(src, Dental) else Dental(src.A, src.compact)
        if not isinstance(src, Dental):
            net.load_state_dict(src.state_dict(), strict=False)
        if with_aperture and not hasattr(net, "aperture"):
            net.edge_control()

    D = TrainingSamples(seq, driver, dev=dev)
    net.requires_grad_(False)
    groups = net.dental_groups()
    if hasattr(net, "aperture"):
        rates = [0.43, 0.61, 0.8, 0.8, 0.92, 0.54, 0.75, 0.71, 0.84, 0.86]
        groups = [(params, lr * coef) for (params, lr), coef in zip(groups, rates)]
        groups.append((list(net.aperture.parameters()), 0.013))
    for ps, _ in groups:
        for q in ps:
            q.requires_grad_(True)
    opt = torch.optim.Adam([dict(params=ps, start=lr, lr=lr) for ps, lr in groups], eps=1.0e-9, fused=(dev.type == "cuda"))

    valid = np.flatnonzero(~seq.check)
    for n in range(1, steps + 1):
        i = int(rng.choice(D.neutral)) if rng.random() < 0.06 else int(rng.choice(valid))
        D.verify(i)
        alpha = 0.5 + 0.5 * np.cos(np.pi * n / steps)
        at_rate(opt, rate * (0.14 + 0.86 * alpha) * min(1.0, 0.4 + n / 155.0))
        opt.zero_grad(set_to_none=True)
        y, alpha_im, p, reg, _, _, _ = net(*D.args(i), tags=True)
        goal = D.target(i)
        if i >= seq.size:
            loss = 0.75 * percept(y, goal)
        else:
            b = D.box[i][1]
            loss = (
                percept(y[b], goal[b])
                + 2.82 * radius_loss(y[b], goal[b])
                + 0.075 * percept(y[D.box[i][2]], goal[D.box[i][2]])
                + 0.055 * (1.0 - alpha_im[b]).mean()
                + D.contact(i, p)
            )
        (loss + reg).backward()
        if appearance_views is not None:
            appearance_views.accumulate(net, n)
        nn_clip(net)
        opt.step()

    if appearance_views is not None:
        appearance_views.report(out)
    net.write(out / "response.pt", steps)
    return out / "response.pt"


@torch.no_grad()
def _frozen_parent(ctx, checkpoint, dev):
    """Retain an eager optical path without injecting later live controller hooks."""
    net = restore_volumetric_model(ctx, checkpoint, device=dev).eval()
    if not isinstance(net, Dental) or net.fmt.get("cervical") or net.fmt.get("extensions"):
        raise ValueError("Use an intermediate dental parent. Complete actors use fit_surface.")
    net.requires_grad_(False)
    net.A.footprint = Footprint(net.A)
    return net


def _mount_training_pigment(net):
    """Attach measured iris and sclera evidence instead of an untrained placeholder."""
    ctx = net.A.ctx
    source = ctx.resolve_calibration("ocular_pigment")
    beam = ctx.resolve_calibration("ocular_beam", "diopter/illumination/beam.npz")
    trust = ctx.resolve_calibration("ocular_beam_trust", "ocular/dense/beam_trust.npz")
    mount_pigment(net)
    r = net.reflection
    r.scleral = Sclera(net.A, net.lens, prepare=False, learnable=True)
    with np.load(source, allow_pickle=False) as data, np.load(beam, allow_pickle=False) as b, np.load(
        trust, allow_pickle=False
    ) as reliability, torch.no_grad():
        if not np.array_equal(data["ids"], net.A.globe.cpu().numpy()):
            raise ValueError("Optical witness order differs from the active field")
        for param, value in [(r.pigment.measured, data["measured"]), (r.beam.correction, b["coeff"]),
                             (r.beam.factor, reliability["factor"])]:
            if param.shape != value.shape or not np.isfinite(value).all():
                raise ValueError("Optical calibration shape or values are invalid")
            param.copy_(torch.as_tensor(value))
        r.light.zero_()
        r.angular[-1].weight.mul_(0.32)
        r.angular[-1].bias.mul_(0.32)


def train_ocular_cornea(
    ctx: AssetContext,
    seq: CaptureSequence,
    driver: str | Path,
    init_ckpt: str | Path,
    out_dir: str | Path,
    *,
    mount_full_optics: bool = True,
    steps: int = 5100,
    rate: float = 1.0,
    seed: int = 23381,
    device: str = "cuda",
) -> Path:
    """Stage 8A: Corneal refraction (Lens/Oculus/Window/LidField/Pigment/Incident/Scatter/PupilLight) training."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    net = _frozen_parent(ctx, init_ckpt, dev)
    net.A.physical_eye = True
    net.raw_eye = True
    if not hasattr(net, "lens"):
        attach_lens(net)
    if mount_full_optics:
        if not net.fmt.get("ocular_photometry"):
            upgrade_ocular(net)
        if not net.fmt.get("window"):
            mount_window(net)
        if not net.fmt.get("palpebral"):
            mount_palpebral(net)
        if not net.fmt.get("pigment"):
            _mount_training_pigment(net)
        if not net.fmt.get("angular_integral"):
            mount_incident(net)
        if not net.fmt.get("scatter"):
            mount_scatter(net)
        if not net.fmt.get("pupil_light"):
            mount_pupil_light(net)

    D = TrainingSamples(seq, driver, dev=dev)
    net.requires_grad_(False)
    groups = net.lens.groups() + [(ps, 0.56 * lr) for ps, lr in net.reflection.groups()]
    if hasattr(net.lens, "calibrate"):
        groups += net.lens.calibrate.groups()
    if mount_full_optics:
        r = net.reflection
        groups = [(params, lr) for params, lr in groups if params[0] is not r.light]
        groups += [
            ([r.pigment.adjust], 0.017), (list(r.pigment.light.parameters()), 0.0037),
            ([r.pigment.spectrum], 0.013), ([r.scleral.logit], 0.0051),
            ([r.beam.correction], 0.00031), ([r.incident.param], 0.003),
            (list(r.scatter.parameters()), 0.001),
        ]
    if hasattr(net, "lid_field"):
        lid = net.lid_field
        groups += [([lid.common], 0.014), ([lid.response], 0.007), (list(lid.mapper.parameters()), 0.0024)]
    for ps, _ in groups:
        for p in ps:
            p.requires_grad_(True)
    opt = torch.optim.Adam([dict(params=ps, lr=lr, start=lr) for ps, lr in groups], eps=1.0e-9, fused=(dev.type == "cuda"))

    valid = np.flatnonzero(~seq.check)
    for n in range(1, steps + 1):
        i = int(rng.choice(D.neutral)) if rng.random() < 0.25 else int(rng.choice(valid))
        D.verify(i)
        at_rate(opt, rate * min(0.42 + n / 150.0, 1.0) * (0.15 + 0.85 * (0.5 + 0.5 * np.cos(np.pi * n / steps))))
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            (x, cov, o, c), _, _, V, _ = net.field(D.e[i], D.g[i], D.W[i])
        W, K = D.W[i], D.K[i]
        (x, cov, o, c), reg = net.lens(x, cov, o, c, V, W)
        if hasattr(net, "lid_field"):
            (x, cov, o, c), lreg = net.lid_field(x, cov, o, c, V)
            reg = reg + lreg
        c, rreg = net.reflection(x, V, W, c)
        reg = reg + rreg
        y = net.raster((x, cov, o, c), W, K, 720)[0]
        z = D.target(i)
        b = D.box[i][0] if i < seq.size else (slice(0, 720), slice(0, 720))
        loss = percept(y[b], z[b]) + 2.7 * radius_loss(y[b], z[b])
        (loss + reg).backward()
        nn_clip(net)
        opt.step()

    net.write(out / "response.pt", steps)
    return out / "response.pt"


def train_surface_skin(
    ctx: AssetContext,
    seq: CaptureSequence,
    driver: str | Path,
    init_ckpt: str | Path,
    out_dir: str | Path,
    *,
    variant: str = "skin",
    steps: int = 7200,
    rate: float = 1.0,
    seed: int = 4727,
    device: str = "cuda",
) -> Path:
    """Stage 8B: Expression-dependent Surface skin detail & directional sheen training."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    net = _frozen_parent(ctx, init_ckpt, dev)
    if hasattr(net, "finish"):
        raise ValueError("Surface creation expects a parent without a finish")
    net.A.record_surface = True
    net.defer_aperture = True
    net.finish = Surface(net.A, variant)
    net.fmt["finish"] = variant
    D = TrainingSamples(seq, driver, dev=dev)
    skin = net.finish
    portraits = Portraits(seq, dev)
    groups = [(skin.shading, 0.018), (skin.adjust, 0.011), (skin.lobes, 0.008), (skin.state, 0.008)]
    opt = torch.optim.Adam([dict(params=[p], lr=r, start=r) for p, r in groups],
                           eps=1.0e-9, fused=(dev.type == "cuda"))
    valid = np.flatnonzero(~seq.check)

    for n in range(1, steps + 1):
        at_rate(opt, rate * min(1.0, 0.56 + n / 180.0) * (0.16 + 0.84 * (0.5 + 0.5 * np.cos(n * np.pi / steps))))
        i = int(rng.choice(D.neutral)) if rng.random() < 0.30 else int(rng.choice(valid))
        D.verify(i)
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            (x, S_cov, o, c), _, _, V, _ = net.field(D.e[i], D.g[i], D.W[i])
            L, Q = net.A.deformed_support, net.A.tangent_frame
        W, K = D.W[i], D.K[i]
        x, S_cov, o, c, reg = net.finish(x, S_cov, o, c, W, L, Q)
        if hasattr(net, "aperture"):
            x, S_cov, _ = net.aperture(V, x, S_cov)
        if i in portraits:
            y, z = portraits.draw(i, net, (x, S_cov, o, c), W, K)
        else:
            y = net.raster((x, S_cov, o, c), W, K, 720)[0]
            z = D.target(i)
        loss = percept(y, z) + 2.5 * radius_loss(y, z) + reg
        loss.backward()
        nn_clip(net.finish)
        opt.step()

    net.write(out / "response.pt", steps)
    return out / "response.pt"


def train_strain(
    ctx: AssetContext,
    seq: CaptureSequence,
    driver: str | Path,
    init_ckpt: str | Path,
    out_dir: str | Path,
    *,
    rank: int = 10,
    steps: int = 5600,
    rate: float = 1.0,
    seed: int = 67344,
    device: str = "cuda",
) -> Path:
    """Stage 8C: Forehead Strain 3D relief training."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    parent = _frozen_parent(ctx, init_ckpt, dev)
    strain = Strain(parent.A, parent.tissue, rank)
    pts = parent.A.x[strain.ids].cpu().numpy()
    _, nn = cKDTree(pts).query(pts, k=7)
    strain.neighbors = T(nn[:, 1:], device=dev).long()

    D = TrainingSamples(seq, driver, dev=dev)
    portraits = Portraits(seq, dev)
    groups = [([strain.spline], 0.0082), ([strain.texture], 0.016), (list(strain.mapper.parameters()), 0.0011)]
    opt = torch.optim.Adam([dict(params=p, lr=r, start=r) for p, r in groups],
                           eps=1.0e-9, fused=(dev.type == "cuda"))
    valid = np.flatnonzero(~seq.check)

    for n in range(1, steps + 1):
        phase = 0.5 + 0.5 * np.cos(np.pi * n / steps)
        at_rate(opt, rate * (0.16 + 0.84 * phase) * min(1.0, 0.35 + n / 172.0))
        i = int(rng.choice(valid))
        D.verify(i)
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            frozen = parent.field(D.e[i], D.g[i], D.W[i])[0]
        (x, C, o, c), reg, _ = strain(*frozen, D.e[i, :200])
        if i in portraits:
            y, z = portraits.draw(i, parent, (x, C, o, c), D.W[i], D.K[i])
        else:
            y = parent.raster((x, C, o, c), D.W[i], D.K[i], 720)[0]
            z = D.target(i)
        loss = percept(y, z) + 3.25 * radius_loss(y, z) + reg
        loss.backward()
        nn_clip(strain)
        opt.step()

    weights = dict(parent.state_dict())
    weights.update({"strain." + k: v for k, v in strain.state_dict().items()})
    save_torch(out / "response.pt", model=dict(parent.fmt, strain=rank), weights=weights, step=steps)
    return out / "response.pt"


def train_jowl(
    ctx: AssetContext,
    seq: CaptureSequence,
    driver: str | Path,
    init_ckpt: str | Path,
    out_dir: str | Path,
    *,
    rank: int = 12,
    steps: int = 5700,
    rate: float = 1.0,
    seed: int = 987278,
    device: str = "cuda",
    appearance_views=None,
) -> Path:
    """Stage 9A: Lower jaw / chin continuum (Jowl + Limit) training."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    parent = _frozen_parent(ctx, init_ckpt, dev)
    A = parent.A
    mentalis = ctx.resolve_calibration("mentalis_surface", "audit/silhouette/surface.npz", required=False)
    if mentalis is not None:
        parent.mentalis = Mentalis(A, mentalis)
    bound = Limit(A)
    net = Jowl(A, rank)
    zone = jowl_region(A.x)[:, None] * (A.part == 0)[:, None]

    D = TrainingSamples(seq, driver, dev=dev)
    groups = [([net.kernel], 0.013), ([net.local], 0.009), (list(net.map.parameters()), 0.0012)]
    opt = torch.optim.Adam([dict(params=p, lr=r, start=r) for p, r in groups], eps=1.0e-8, fused=(dev.type == "cuda"))
    valid = np.flatnonzero(~seq.check)

    for step in range(1, steps + 1):
        sc = 0.16 + 0.84 * (0.5 + 0.5 * np.cos(np.pi * step / steps))
        at_rate(opt, rate * sc * min(1.0, 0.38 + step / 235.0))
        i = int(rng.choice(valid))
        D.verify(i)
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            (x, C, o, c), _, _, V, _ = parent.field(D.e[i], D.g[i], D.W[i])
            gate = jowl_active(D.e[i])
            x, C = bound(V, x, C, gate=gate)
        field, reg, _ = net(V, x, C, o, c, regularize=True, gate=gate)
        x, C, o, c = field
        y, _, h, _ = parent.raster(field, D.W[i], D.K[i], 720, zone)
        z = D.target(i)
        err = y - z
        m = (h.detach() * 1.38).clamp(0.0, 1.0)
        skin = ((z[:, :, 0] - z[:, :, 2] - 0.028) / 0.087).clamp(0.0, 1.0)
        m = m * (0.10 + 0.90 * skin[:, :, None])
        weight = m.sum().clamp_min(150.0)
        rgb = (m * robust(err, 0.015166)).sum() / (weight * 3.0)
        (1.21 * rgb + reg).backward()
        if appearance_views is not None:
            appearance_views.accumulate(parent, step, net, bound)
        nn_clip(net)
        opt.step()

    if appearance_views is not None:
        appearance_views.report(out)
    weights = dict(parent.state_dict())
    weights.update({"jowl." + k: v for k, v in net.state_dict().items()})
    fmt = dict(parent.fmt, jaw_material=dict(limit=True, mental=hasattr(parent, "mentalis"),
                                             rank=net.rank, anchor=True))
    save_torch(out / "response.pt", model=fmt, weights=weights, step=steps)
    return out / "response.pt"


def train_cervical(
    ctx: AssetContext,
    seq: CaptureSequence,
    driver: str | Path,
    init_ckpt: str | Path,
    out_dir: str | Path,
    *,
    track: str = "unified",
    torso: np.ndarray | None = None,
    rank: int = 16,
    steps: int = 8450,
    rate: float = 1.0,
    seed: int = 781257,
    device: str = "cuda",
) -> Path:
    """Stage 9B: Cervical & submental continuum training in full-transmittance inferior window."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    parent = _frozen_parent(ctx, init_ckpt, dev)
    collar = bind_body(parent.A, track)
    M = Cervical(parent.A, rank=rank)
    pose_np = torso if torso is not None else load_torso_angles(ctx, track, n=seq.size)
    if pose_np.shape != (seq.size, 6) or not np.isfinite(pose_np).all():
        raise ValueError("Expected finite six-channel torso controls for each dynamic and held view")
    P_gpu = T(pose_np, device=dev)

    D = TrainingSamples(seq, driver, dev=dev)
    K_inf = D.K[: seq.size].clone()
    K_inf[:, 1, 2] -= 336.0
    x_rest = parent.A.x
    zone = (cervical_region(x_rest) * (parent.A.part == 0).float())[:, None]
    zone = zone * (1.0 - 0.72 * ((x_rest[:, 1:2] - 148.0) / 24.0).clamp(0.0, 1.0))

    groups = [([M.kernel], 0.011), ([M.fine], 0.007), ([M.color], 0.008), (list(M.mapper.parameters()), 0.0011)]
    opt = torch.optim.Adam([dict(params=p, lr=lr, start=lr) for p, lr in groups], fused=(dev.type == "cuda"), eps=1.0e-8)
    valid = np.flatnonzero(~seq.check)

    for step in range(1, steps + 1):
        sc = (0.12 + 0.88 * (0.5 + 0.5 * np.cos(np.pi * step / steps))) * min(1.0, 0.32 + step / 365.0)
        at_rate(opt, sc * rate)
        i = int(rng.choice(valid))
        D.verify(i)
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            frozen, _, _, V, _ = parent.field(D.e[i], D.g[i], D.W[i])
        (x, C, o, c), reg, _ = M(V, D.e[i], P_gpu[i], *frozen, regularize=True)
        x, C = collar(x, C, P_gpu[i])
        y, alpha_im, z_mass, _ = parent.raster((x, C, o, c), D.W[i], K_inf[i], (720, 384), zone)
        ref = D.target(i)[336:, :]
        mass = z_mass.detach().clamp(0.0, 1.0)
        a_sk = ((ref[:, :, 0:1] - ref[:, :, 2:3] - 0.023) / 0.075).clamp(0.0, 1.0)
        skin = ((ref[:, :, 0:1] - 0.128) / 0.19).clamp(0.0, 1.0) * a_sk
        m = (mass * (0.015 + 0.985 * skin) * alpha_im.detach()).detach()
        diff = y - ref
        total = 3.0 * m.sum().clamp_min(176.0)
        photo = (m * robust(diff)).sum() / total
        (photo + reg).backward()
        nn_clip(M)
        opt.step()

    weights = dict(parent.state_dict())
    weights.update({"cervical." + k: v for k, v in M.state_dict().items()})
    save_torch(out / "response.pt", model=dict(parent.fmt, cervical=dict(rank=M.rank)), weights=weights, step=steps)
    return out / "response.pt"
