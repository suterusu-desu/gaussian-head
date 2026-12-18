"""Stage-by-stage executable parity and unmasked anatomical blink audit utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .raster import T
from .scores import alma, cases, play, rotate, sustained

PARITY_KEYS = (
    "x",
    "cov",
    "opacity",
    "color",
    "lighting",
    "spectrum",
    "rho",
    "float_mae",
    "float_max",
    "u8_mae",
    "u8_max",
    "pixels_gt1",
    "pixels_gt5",
)


def parity_trajectory(dense: int = 24) -> list[tuple[str, dict[str, Any]]]:
    """Build standard parity sample set across all cases and motion trajectories."""
    samples: list[tuple[str, dict[str, Any]]] = []
    for theta in (0, -30, 30):
        for name, v in cases().items():
            samples.append((f"{name}{theta:+}", dict(v, yaw=theta)))
    for score_fn in (play, rotate, sustained, alma):
        q = score_fn().seq
        for i in np.unique(np.linspace(0, len(q) - 1, dense).astype(int)):
            samples.append((f"{score_fn.__name__}_{i:04d}", q[i]))
    return samples


@torch.no_grad()
def compare_stage_frame(
    ref_stage,
    cand_stage,
    e: np.ndarray,
    g: np.ndarray,
    W: np.ndarray,
    K: np.ndarray,
    size: int = 720,
    torso: np.ndarray | None = None,
) -> tuple[dict[str, float], np.ndarray]:
    """Compare Gaussian fields, directional reflection packets, and rendered pixels."""
    ref_field = ref_stage.field(e, g, W, torso)
    ref_im = ref_stage.raster(ref_field, ref_stage.W, T(K, device=ref_stage.W.device), size)[0]
    ref_pack = (*ref_field, *(ref_stage.packet or ()))

    cand_field = cand_stage.field(e, g, W, torso)
    cand_im = cand_stage.raster(cand_field, cand_stage.W, T(K, device=cand_stage.W.device), size)[0]
    cand_pack = (*cand_field, *(cand_stage.packet or ()))

    if len(ref_pack) != len(cand_pack):
        raise ValueError(f"Packet length mismatch: ref={len(ref_pack)} vs cand={len(cand_pack)}")

    a1, b1 = [torch.clamp(t * 255.0, 0.0, 255.0).round() for t in (ref_im, cand_im)]
    z = (a1 - b1).abs()
    diffs = [(x - y).abs().amax() for x, y in zip(ref_pack, cand_pack)]
    while len(diffs) < 7:
        diffs.append(ref_im.new_zeros(()))
    stats = torch.stack(
        [
            *diffs[:7],
            255.0 * (ref_im - cand_im).abs().mean(),
            255.0 * (ref_im - cand_im).abs().amax(),
            z.mean(),
            z.max(),
            (z.amax(-1) > 1.0).float().sum(),
            (z.amax(-1) > 5.0).float().sum(),
        ]
    ).cpu().numpy()
    if not np.isfinite(stats).all():
        raise RuntimeError("Non-finite parity metric encountered")
    row = dict(zip(PARITY_KEYS, map(float, stats)))
    triptych = torch.cat([a1, b1, (z * 16.0).clamp(0.0, 255.0)], dim=1).to(torch.uint8).cpu().numpy()
    return row, triptych


def check_parity_thresholds(peak: dict[str, float]) -> None:
    """Assert exact volumetric inference parity tolerances."""
    ok = (
        peak["x"] < 2e-4
        and peak["cov"] < 1.5e-3
        and peak["color"] < 3e-4
        and peak["opacity"] < 2e-4
        and peak["u8_mae"] < 5e-4
        and peak["pixels_gt5"] <= 2.0
    )
    if not ok:
        raise AssertionError(f"Volumetric parity check failed: {peak}")


@torch.no_grad()
def unmasked_band_displacement_audit(
    stage,
    base_controls: dict[str, float],
    sweep_key: str,
    levels: np.ndarray,
    y_min: float = -61.0,
    y_max: float = -36.0,
    yaws: tuple[float, ...] = (0.0, -30.0, 30.0),
    res: int = 800,
    zoom: float = 0.94,
) -> dict[str, Any]:
    """Measure unmasked displacement across EVERY visible Gaussian in an anatomical y-band.

    Uses the union of rest and posed nonzero-transmittance Gaussians across ALL part IDs
    (no part mask exclusion) and explicitly reports total and hair Gaussian inventory so
    zero displacement can never be satisfied by missing hair geometry.
    """
    A = stage.A
    total_splats = int(len(A.x))
    part_ids = A.part.detach().cpu().numpy()
    unique_parts, counts = np.unique(part_ids, return_counts=True)
    part_inventory = {int(k): int(v) for k, v in zip(unique_parts, counts)}

    max_mm = 0.0
    max_px = 0.0
    min_visible_in_band = total_splats
    per_yaw: dict[str, Any] = {}

    for yaw in yaws:
        q0 = dict(base_controls, yaw=float(yaw), zoom=float(zoom))
        e0, g0, W0, K0 = stage.prepare(q0, n=res)
        x0, cov0, o0, c0 = stage.field(e0, g0, W0)
        x0_c = x0.clone()
        dev = stage.W.device
        _, _, _, info0 = stage.raster((x0_c, cov0, o0, c0), stage.W, T(K0, device=dev), res)
        rad0 = info0["radii"].squeeze(0)
        vis0 = (rad0.amax(-1) > 0) if rad0.ndim == 2 else (rad0 > 0)
        vis0 = vis0 & (o0 > 1e-4)

        yaw_mm = 0.0
        yaw_px = 0.0
        yaw_vis = total_splats
        f_px = float(K0[0, 0])
        W_t = stage.W.clone()

        for lv in levels:
            ql = dict(q0)
            ql[sweep_key] = float(lv)
            el, gl, Wl, Kl = stage.prepare(ql, n=res)
            xl, covl, ol, cl = stage.field(el, gl, Wl)
            _, _, _, infol = stage.raster((xl, covl, ol, cl), stage.W, T(Kl, device=dev), res)
            radl = infol["radii"].squeeze(0)
            visl = (radl.amax(-1) > 0) if radl.ndim == 2 else (radl > 0)
            visl = visl & (ol > 1e-4)

            in_band = (x0_c[:, 1] >= y_min) & (x0_c[:, 1] <= y_max)
            active = in_band & (vis0 | visl)
            count = int(active.sum().item())
            yaw_vis = min(yaw_vis, count)
            if count > 0:
                dx = (xl[active] - x0_c[active]).norm(dim=1)
                mm = float(dx.max().item())
                # Approximate 2D projected displacement using camera-space depth
                Xc0 = (x0_c[active] @ W_t[:3, :3].T) + W_t[:3, 3]
                Xcl = (xl[active] @ W_t[:3, :3].T) + W_t[:3, 3]
                uv0 = f_px * Xc0[:, :2] / Xc0[:, 2:3].clamp_min(1.0)
                uvl = f_px * Xcl[:, :2] / Xcl[:, 2:3].clamp_min(1.0)
                px = float((uvl - uv0).norm(dim=1).max().item())
                yaw_mm = max(yaw_mm, mm)
                yaw_px = max(yaw_px, px)

        min_visible_in_band = min(min_visible_in_band, yaw_vis)
        max_mm = max(max_mm, yaw_mm)
        max_px = max(max_px, yaw_px)
        per_yaw[f"{yaw:+.0f}"] = {
            "max_mm": yaw_mm,
            "max_px": yaw_px,
            "min_visible_band_splats": yaw_vis,
        }

    return {
        "total_gaussians": total_splats,
        "part_inventory": part_inventory,
        "band_y_mm": [y_min, y_max],
        "min_visible_band_splats": min_visible_in_band,
        "max_mm": max_mm,
        "max_px": max_px,
        "per_yaw": per_yaw,
    }
