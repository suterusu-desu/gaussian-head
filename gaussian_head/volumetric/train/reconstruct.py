"""Recover the dense rest field from attached geometry and registered cameras."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from ..base_rig import load_base_state
from ..context import AssetContext, file_sha256
from ..loader import restore_volumetric_model
from ..raster import ensure_gsplat
from .canonical_stage import (
    grow_motion_aware_density, recombine_mobile_rest, scan_motion_coverage,
    train_canonical_rest, train_detail_rest,
)
from .capture import RegisteredCapture
from .data import TrainingSamples
from .stages import train_refined


def _empty(path):
    out = Path(path)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose a new or empty output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    return out


def fit_rest(ctx: AssetContext, cap: RegisteredCapture, out: str | Path, *,
             epochs: int = 9, detail_epochs: int = 9, angular_epochs: int = 0) -> Path:
    """Reconstruct canonical and mobile fields, keeping photographed hair anisotropy."""
    if min(epochs, detail_epochs) < 1:
        raise ValueError("Both neutral passes need at least one epoch")
    if angular_epochs < 0:
        raise ValueError("Expected a nonnegative angular epoch count")
    if ctx.rest_mesh is None or not ctx.rest_mesh.is_file():
        raise ValueError("Set rest_mesh to the registered free-space field with the ordered hair tail")
    root = _empty(out)
    ensure_gsplat(ctx.gsplat_cuda_dir)
    with torch.no_grad():
        _, avatar, _, _ = load_base_state(ctx, training=True)
    seq = cap.sequence
    imgs = np.array(seq.source[seq.dyn_size:])
    views = (seq.scene["W"], seq.scene["K"], imgs)
    original = np.load(cap.original_neutral, mmap_mode="r") if cap.original_neutral is not None else None
    rest = train_canonical_rest(avatar, *views, root / "canonical",
                                orig_field_npz=ctx.rest_mesh, split=seq.split, epochs=epochs, original_u8=original)
    detail = train_detail_rest(avatar, rest, *views, root / "detail",
                               split=seq.split, epochs=detail_epochs, original_u8=original)
    initial = recombine_mobile_rest(avatar, detail, root / ("assembled" if angular_epochs else "mobile"))
    mobile = initial
    if angular_epochs:
        from .angular import fit_angles

        del imgs, views, avatar
        mobile = fit_angles(ctx, seq, initial, root / "mobile" / "rest.pt", angular_epochs)
    report = dict(epochs=epochs, detail_epochs=detail_epochs, angular_epochs=angular_epochs,
                  assembled_sha256=file_sha256(initial), hair_source_sha256=file_sha256(ctx.rest_mesh),
                  parent_sha256=file_sha256(ctx.resolve_stage2()), mobile_sha256=file_sha256(mobile),
                  paired_backing=original is not None,
                  orbit_train=seq.split.neutral_train().tolist(), orbit_check=list(seq.split.neutral_check))
    (root / "fit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return mobile


def grow_dense(ctx: AssetContext, cap: RegisteredCapture, parent: str | Path, out: str | Path,
               *, skip: int = 1) -> Path:
    """Measure coverage of the fitted parent on valid observations and split its actual support."""
    root = _empty(out)
    with torch.no_grad():
        net = restore_volumetric_model(ctx, parent)
    if net.fmt.get("refined"):
        raise ValueError("The coverage scan must start from a base response")
    samples = TrainingSamples(cap.sequence, cap.driver)
    directional = (cap.sequence.paths.training_frames.parent / "full_head.json").is_file()
    visibility = scan_motion_coverage(net, samples, root, skip=skip, directional=directional)
    mapping = grow_motion_aware_density(net, visibility, root)
    dest = root / "rest.pt"
    report = dict(skip=skip, directional=directional, parent_sha256=file_sha256(parent),
                  input_rest_sha256=file_sha256(net.A.rest_path), dense_sha256=file_sha256(dest),
                  origin_sha256=file_sha256(root / "origin.pt"), gaussians=len(mapping))
    (root / "fit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return dest


def refine_dense(ctx: AssetContext, cap: RegisteredCapture, parent: str | Path, out: str | Path,
                 *, dense_dir: str | Path | None = None, steps: int = 7200, shared_skin: bool = False,
                 seed: int = 4912, rate: float = 1.0, supplement_root: str | Path | None = None) -> Path:
    """Load the source checkpoint against its own rest field, then transfer to a distinct dense field."""
    output = _empty(out)
    origin = None
    dense_ctx = None
    if dense_dir is not None:
        folder = Path(dense_dir).resolve()
        origin = folder / "origin.pt"
        dense_ctx = replace(ctx, rest_field=folder / "rest.pt")
        manifest = folder / "fit.json"
        record = json.loads(manifest.read_text(encoding="utf-8"))
        for key, path in [("parent", parent), ("dense", dense_ctx.rest_field), ("origin", origin),
                          ("input_rest", ctx.resolve_rest_field("mobile"))]:
            if record[key + "_sha256"] != file_sha256(path):
                raise ValueError(f"Density transfer source mismatch: {key}")
    return train_refined(ctx, cap.sequence, cap.driver, parent, output,
                         dense_origin_pt=origin, dense_context=dense_ctx, steps=steps, seed=seed, rate=rate, shared_skin=shared_skin,
                         supplement_root=supplement_root)
