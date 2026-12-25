"""Consume and emit `gaussian-capture` splat-bundle directories from `gaussian-head`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from gaussian_capture import (
    BUNDLE_SCHEMA,
    SplatBundle,
    is_bundle,
    read_bundle,
    validate_bundle,
    write_bundle,
)


def load_capture_bundle(path: str | Path) -> SplatBundle:
    """Load and validate a `gaussian-capture` splat-bundle for head fitting or volumetric training."""
    return read_bundle(path)


def export_capture_bundle(
    out_dir: str | Path,
    *,
    W: np.ndarray,
    K: np.ndarray,
    resolution: tuple[int, int],
    cloud: dict[str, np.ndarray],
    points_mm: np.ndarray | None = None,
    colors_u8: np.ndarray | None = None,
    splits: dict[str, list[int]] | None = None,
    metadata: dict[str, Any] | None = None,
    export_ply: bool = True,
) -> Path:
    """Write a free-space capture cloud and cameras as a standard `splat-bundle`."""
    return write_bundle(
        out_dir,
        W=W,
        K=K,
        resolution=resolution,
        splats=cloud,
        points_mm=points_mm,
        colors_u8=colors_u8,
        splits=splits,
        metadata=metadata,
        export_ply=export_ply,
    )


__all__ = [
    "BUNDLE_SCHEMA",
    "SplatBundle",
    "export_capture_bundle",
    "is_bundle",
    "load_capture_bundle",
    "validate_bundle",
]
