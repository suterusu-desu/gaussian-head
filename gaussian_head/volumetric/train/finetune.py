"""Capture-driven refinement on a complete production field, including ocular transport."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..context import AssetContext, file_sha256
from ..raster import T, save_torch
from ..stage import VolumetricStage
from .capture import RegisteredCapture, training_windows
from .data import read_motion
from .losses import at_rate, percept, radius_loss


def _flow_loss(error, previous, flow, grid):
    # Sensor velocities live on every fourth pixel starting at (2, 2).
    # Compare residuals at corresponding material points, never composite input images.
    uv = (grid + flow[..., :2]) * 2.0 / 719.0 - 1.0
    warped = F.grid_sample(error.permute(2, 0, 1)[None], uv[None], align_corners=True)
    diff = warped[0].permute(1, 2, 0) - previous[2::4, 2::4]
    return (flow[..., 2] * (diff.square() + 1e-5).sqrt().mean(-1)).mean()


def _write_candidate(source: Path, dest: Path, updates: dict[str, torch.Tensor], steps: int) -> None:
    # A mounted Stage also has live hooks and runtime-only buffers. Keep the original
    # model descriptor and checkpoint keys verbatim, changing only fitted tensors.
    payload = torch.load(source, weights_only=True, map_location="cpu")
    for name, value in updates.items():
        orig = payload["weights"][name]
        new = value.detach().cpu()
        if new.shape != orig.shape or new.dtype != orig.dtype or not torch.isfinite(new).all():
            raise ValueError(f"Bad update for {name}")
        payload["weights"][name] = new
    payload["step"] = int(payload.get("step", 0)) + steps
    save_torch(dest, **payload)


def fit_surface(
    ctx: AssetContext,
    capture: RegisteredCapture,
    out: str | Path,
    *,
    steps: int | None = None,
    rate: float = 1.0,
    seed: int = 2607,
) -> Path:
    """Refine diffuse and view-dependent skin on a frozen rig with native 720px RGB and flow."""
    seq = capture.sequence
    summary = capture.summary()
    if steps is None:
        steps = summary["fit_frames"]
    if steps < 1 or not np.isfinite(rate) or rate <= 0 or not summary["fit_frames"]:
        raise ValueError("Expected positive steps, learning rate and training set")
    if ctx.checkpoint is None or not ctx.checkpoint.is_file():
        raise ValueError("A complete volumetric checkpoint is required for surface refinement")
    directory = Path(out)
    dest = directory / "response.pt"
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Choose a new or empty output directory: {directory}")
    directory.mkdir(exist_ok=True, parents=True)

    motion = read_motion(seq.paths.motion_dir / "timing.npy", seq.dyn_size)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        # Use the same drive, collar, camera, glare and optical integration as
        # matched playback. Eager operations retain derivatives for fitting.
        st = VolumetricStage(ctx, graph=False, accelerate=False, reuse=False,
                             torso="unified", fade=False, integrate=True, base=0)
    net = st.net
    net.requires_grad_(False)
    if not hasattr(net, "finish") or not st.directional:
        raise ValueError("Expected a deployed model with a surface finish and angular eye light")
    if capture.torso is None and hasattr(net, "cervical"):
        raise ValueError("The active cervical model requires tracked torso controls")
    # Avoid touching the geometry, opacity or ordering of any primitives.
    updates = {"finish.shading": net.finish.shading, "finish.lobes": net.finish.lobes}
    prior = {name: param.detach().clone() for name, param in updates.items()}
    groups = [dict(params=[p.requires_grad_()], lr=lr, start=lr)
              for p, lr in zip(updates.values(), (0.003, 0.0014), strict=True)]
    opt = torch.optim.Adam(groups, fused=True, eps=1e-9)

    axis = torch.arange(2, 720, 4, device=st.device, dtype=torch.float32)
    grid = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1)
    orbit_W, orbit_K = seq.scene["W"], seq.scene["K"]
    zero = np.zeros(383, "f"), np.zeros(2, "f")
    valid = np.concatenate([~seq.check, np.isin(np.arange(seq.split.neutral_count), seq.split.neutral_train())])
    seen = []
    n_pairs = 0
    start = time.perf_counter()
    print("full field", len(st.A.x), "skin", len(net.finish.shading), "steps", steps, flush=True)
    while len(seen) < steps:
        for window in training_windows(seq, rng):
            previous = None
            for i in window:
                if not valid[i]:
                    raise ValueError(f"Attempted to train on regression observation {i}")
                if i < seq.size:
                    torso = capture.torso[i] if capture.torso is not None else None
                    st.load(capture.e[i], capture.g[i], capture.W[i], torso)
                    K = capture.K[i]
                else:
                    j = i - seq.size
                    st.load(*zero, orbit_W[j])
                    K = orbit_K[j]
                opt.zero_grad(set_to_none=True)
                progress = len(seen) / steps
                at_rate(opt, rate * (0.20 + 0.80 * np.cos(progress * np.pi / 2.0) ** 2))
                field = net.field(st.e, st.g, st.W, fade=False)[0]
                y = net.raster(field, st.W, T(K, device=st.device), 720)[0]
                target = T(np.array(seq.image(i)), device=st.device) / 255.0
                error = y - target
                loss = percept(y, target) + 3.2 * radius_loss(y, target)
                if previous is not None:
                    flow = T(np.array(motion[i - 1, ..., :3]), device=st.device)
                    loss = loss + 0.30 * _flow_loss(error, previous, flow, grid)
                    n_pairs += 1
                previous = error.detach()
                loss = loss + 0.004 * sum((param - prior[name]).square().mean()
                                          for name, param in updates.items())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(updates.values()), 0.28, error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    for name, param in updates.items():
                        param.copy_(prior[name] + (param - prior[name]).clamp(-0.15, 0.15))
                seen.append(i)
                if len(seen) in (1, steps) or len(seen) % 100 == 0:
                    print(f"{len(seen)}/{steps} frame {i} loss {loss.item():.7f} "
                          f"elapsed {time.perf_counter()-start:.1f}s", flush=True)
                if len(seen) == steps:
                    break
            if len(seen) == steps:
                break

    delta = {name: float((param.detach() - prior[name]).abs().max()) for name, param in updates.items()}
    if not all(np.isfinite(v) for v in delta.values()) or max(delta.values()) == 0:
        raise RuntimeError("No finite update reached the fitted surface")
    _write_candidate(ctx.checkpoint, dest, updates, steps)
    report = dict(capture=summary, seed=seed, steps=steps, rate=rate, gaussians=len(st.A.x),
                  source_sha256=file_sha256(ctx.checkpoint), candidate_sha256=file_sha256(dest),
                  fitted_indices=seen, unique_indices=len(set(seen)), temporal_pairs=n_pairs,
                  max_parameter_change=delta)
    (directory / "fit.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return dest
