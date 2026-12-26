"""Stage-by-stage executable parity and unmasked anatomical blink audit utilities."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .raster import T, save_png, u8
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


FrameCallback = Callable[[str, float, float, np.ndarray, np.ndarray], None]

# Pad the old 800px/0.94 camera without reducing the projected pixel scale.
AUDIT_RESOLUTION = 1152
AUDIT_ZOOM = 800 * 0.94 / AUDIT_RESOLUTION
HEIGHTS = {
    "crown": (-np.inf, -61.0),
    "forehead": (-36.0, -14.0),
    "eye_line": (-14.0, 21.0),
    "cheek": (21.0, 48.0),
    "mouth": (48.0, 89.0),
    "jaw": (89.0, 121.0),
    "neck": (121.0, np.inf),
}


def _observe(stage, q, res, camera=None, *, measure=True):
    e, g, w, k = stage.prepare(q, n=res)
    if getattr(stage, "sagittal_slot", None) is not None:
        # prepare separates the GNM packet from the explicit millimetre drive.
        x, cov, opacity, color = stage.field(e, g, w, sagittal=stage.net.sagittal.controls(q))
    else:
        x, cov, opacity, color = stage.field(e, g, w)
    W = stage.W
    K = T(k, device=W.device)
    if camera is not None and (not torch.equal(W, camera[0]) or not torch.equal(K, camera[1])):
        raise ValueError("Camera changed during fixed-view audit")

    # d(sum red)/d(red_i) is the integrated front-to-back alpha contribution
    # of splat i. A projected radius alone also includes fully occluded points.
    visibility = None
    with torch.set_grad_enabled(measure):
        c = color.detach().requires_grad_(measure)
        image, alpha = stage.raster((x, cov, opacity, c), W, K, res)[:2]
        if measure:
            visibility = torch.autograd.grad(image[..., 0].sum(), c)[0][:, 0].detach()
            if not torch.isfinite(visibility).all():
                raise ValueError("Non-finite compositing weights")
    if not torch.isfinite(image).all() or not torch.isfinite(x).all():
        raise ValueError("Non-finite render or position")
    if alpha is None or alpha.numel() != res * res or not torch.isfinite(alpha).all():
        raise ValueError("Expected a finite full-frame alpha channel")
    a = alpha.detach().reshape(res, res)
    edge = torch.stack([a[:4].max(), a[-4:].max(), a[:, :4].max(), a[:, -4:].max()])
    return x, visibility, u8(image), (W, K), float(edge.max())


def _project(x, W, K):
    uvz = (x @ W[:3, :3].T + W[:3, 3]) @ K.T
    return uvz[:, :2] / uvz[:, 2:]


def _band_row(rest, posed, camera, y_min, y_max):
    x0, v0 = rest
    x, v = posed
    before = (x0[:, 1] >= y_min) & (x0[:, 1] <= y_max)
    after = (x[:, 1] >= y_min) & (x[:, 1] <= y_max)
    active = (before | after) & ((v0 > 0) | (v > 0))
    mm = (x[active] - x0[active]).norm(dim=1)
    px = (_project(x[active], *camera) - _project(x0[active], *camera)).norm(dim=1)
    if not torch.isfinite(px).all():
        raise ValueError("Invalid projection in visible band")
    return {
        "visible": len(mm),
        "entered": int((active & ~before).sum()),
        "max_mm": float(mm.max()) if len(mm) else 0.0,
        "max_px": float(px.max()) if len(px) else 0.0,
        "moved_over_0_1mm": int((mm > 0.1).sum()),
    }


def _diff6(a, b):
    return (6 * np.abs(a.astype(np.int16) - b)).clip(0, 255).astype(np.uint8)


def _write_panel(directory, key, images):
    from PIL import Image, ImageDraw

    a, b, c = images
    n = a.shape[0]
    bar = 36
    panel = Image.new("RGB", (3 * n, 2 * (n + bar)), (21, 24, 30))
    draw = ImageDraw.Draw(panel)
    pairs = ((a, b), (a, c), (b, c))
    for i, name in enumerate(("Rest", "Half", "Peak")):
        save_png(directory / f"{key}_{i * 10:02d}.png", images[i])
        draw.text((i * n + 10, 10), f"{name}   /   {key}", fill="white")
        panel.paste(Image.fromarray(images[i]), (i * n, bar))
        label = ("Half vs rest", "Peak vs rest", "Peak vs half")[i]
        draw.text((i * n + 10, n + bar + 10), f"{label}   /   6x", fill="white")
        panel.paste(Image.fromarray(_diff6(*pairs[i])), (i * n, n + 2 * bar))
    panel.save(directory / f"{key}.png")


@torch.no_grad()
def unmasked_band_displacement_audit(
    stage,
    base_controls: dict[str, float],
    sweep_key: str,
    levels: np.ndarray,
    y_min: float = -61.0,
    y_max: float = -36.0,
    yaws: tuple[float, ...] = (0.0, -30.0, 30.0),
    res: int = AUDIT_RESOLUTION,
    zoom: float = AUDIT_ZOOM,
    *,
    name: str | None = None,
    out: Path | None = None,
    on_frame: FrameCallback | None = None,
) -> dict[str, Any]:
    """Measure displacement for splats in the anatomical band at either endpoint.

    Both membership and visibility include the reference and posed state. No
    part labels are used for selection. The inventory is diagnostic only.
    Standard 21-step input supports optional panels and a 60 Hz motion callback.
    """
    levels = np.asarray(levels, dtype=float)
    if levels.ndim != 1 or not len(levels) or not len(yaws) or not np.isfinite(levels).all():
        raise ValueError("Expected finite levels and at least one fixed view")
    if not np.isfinite([y_min, y_max, *yaws, zoom]).all() or y_min >= y_max or zoom <= 0:
        raise ValueError("Invalid band or camera")
    if out is not None or on_frame is not None:
        if levels.shape != (21,) or not np.allclose(levels, np.linspace(0, 1, 21)):
            raise ValueError("Panels and motion require the 21-level sweep")
    if out is not None:
        out.mkdir(exist_ok=True, parents=True)
    total_splats = int(len(stage.A.x))
    part_ids = stage.A.part.detach().cpu().numpy()
    unique_parts, counts = np.unique(part_ids, return_counts=True)
    part_inventory = {int(k): int(v) for k, v in zip(unique_parts, counts)}
    per_yaw = {}
    name = name or sweep_key
    if out is not None and not name.replace("_", "").isalnum():
        raise ValueError("Invalid panel name")
    for yaw in yaws:
        q0 = dict(base_controls, yaw=float(yaw), zoom=float(zoom))
        x0, v0, first, camera, boundary = _observe(stage, q0, res)
        edge_max = boundary
        # Graph replay writes through the same storage for every pose.
        rest = x0.clone(), v0.clone()
        camera = tuple(t.clone() for t in camera)
        samples = []
        images = []
        for i, level in enumerate(levels):
            q = dict(q0, **{sweep_key: float(level)})
            if q == q0 or (sweep_key not in q0 and level == 0):
                x, v = rest
                rgb = first
            else:
                x, v, rgb, _, boundary = _observe(stage, q, res, camera)
            edge_max = max(edge_max, boundary)
            bands = {key: _band_row(rest, (x, v), camera, lo, hi) for key, (lo, hi) in HEIGHTS.items()}
            samples.append(dict(level=float(level), bands=bands, edge_alpha=boundary,
                                **_band_row(rest, (x, v), camera, y_min, y_max)))
            if i in (0, 10, 20):
                images.append(rgb)
            if on_frame is not None:
                on_frame(name, yaw, float(level), rgb, _diff6(first, rgb))

        if on_frame is not None:
            # Repeat the full render for the hold, return and release to reveal
            # stale cached poses and non-reversible transitions.
            for level in [1.0] * 8 + [i / 20 for i in reversed(range(20))] + [0.0] * 7:
                q = dict(q0, **{sweep_key: level})
                _, _, rgb, _, boundary = _observe(stage, q, res, camera, measure=False)
                edge_max = max(edge_max, boundary)
                on_frame(name, yaw, level, rgb, _diff6(first, rgb))
            if not np.array_equal(first, rgb):
                raise RuntimeError("Rest render changed on release")

        label = f"{yaw:+.0f}"
        if out is not None:
            _write_panel(out, f"{name}_{label}", images)
        per_yaw[label] = {
            "edge_alpha": edge_max,
            "crown_max_px": max(row["bands"]["crown"]["max_px"] for row in samples),
            "max_mm": max(row["max_mm"] for row in samples),
            "max_px": max(row["max_px"] for row in samples),
            "min_visible_band_splats": min(row["visible"] for row in samples),
            "levels": samples,
        }

    return {
        "total_gaussians": total_splats,
        "part_inventory": part_inventory,
        "band_y_mm": [y_min, y_max],
        "edge_alpha": max(row["edge_alpha"] for row in per_yaw.values()),
        "crown_max_px": max(row["crown_max_px"] for row in per_yaw.values()),
        "min_visible_band_splats": min(row["min_visible_band_splats"] for row in per_yaw.values()),
        "max_mm": max(row["max_mm"] for row in per_yaw.values()),
        "max_px": max(row["max_px"] for row in per_yaw.values()),
        "per_yaw": per_yaw,
    }


def fixed_blink_audit(
    stage,
    out: str | Path | None = None,
    *,
    res: int = AUDIT_RESOLUTION,
    zoom: float = AUDIT_ZOOM,
    on_frame: FrameCallback | None = None,
) -> dict[str, Any]:
    """Run 21 levels per view and save full-frame rest/half/peak + 6x differences.

    The callback receives (name, yaw, level, rgb, difference_6x) for 56 frames
    per view per sweep. Require less than 0.01 pixel of incidental hairline
    motion in every blink, including a preloaded brow and upward gaze. Check the
    panels for whole-head coverage, lid closure and appearance changes.
    """
    directory = Path(out) if out is not None else None
    sweeps = [
        ("pure_blink", "Blink", {}, "blink", 0.010),
        ("raised_brow_blink", "LiftClose", {"brow": 1.0, "wide": 0.91}, "blink", 0.015),
        ("upward_gaze_blink", "HighBlink", {"gaze_y": -23.0}, "blink", 0.010),
        ("brow_lift_positive_control", "Brow", {}, "brow", None),
    ]
    report: dict[str, Any] = {"passed": True, "resolution": res, "zoom": zoom}
    for key, name, controls, channel, limit in sweeps:
        sweep = unmasked_band_displacement_audit(
            stage, controls, channel, np.arange(21) / 20, res=res, zoom=zoom,
            name=name, out=directory, on_frame=on_frame,
        )
        report[key] = sweep
        if sweep["min_visible_band_splats"] < 1000 or sweep["edge_alpha"] >= 0.5 / 255.0:
            report["passed"] = False
        if limit is None:
            if sweep["max_mm"] < 0.50:
                report["passed"] = False
        elif sweep["max_mm"] > limit or max(sweep["max_px"], sweep["crown_max_px"]) >= 0.01:
            report["passed"] = False
    if directory is not None:
        (directory / "volumetric_verify.json").write_text(
            json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
    return report
