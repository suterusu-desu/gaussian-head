"""Export a calibrated `gaussian-capture.bundle/1` handoff directory from a `gaussian-head` run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from gaussian_capture import make_splits, validate_bundle, write_bundle

from .volumetric.train.data import DEFAULT_NEUTRAL_CHECK

_CLOUD_CANDIDATES = (
    Path("field/cloud.npz"),
    Path("field/fused.npz"),
    Path("field/grown.npz"),
)
_REQUIRED_CLOUD_KEYS = ("x", "q", "s", "o", "c")


def _resolve_cloud(run_dir: Path, cloud: str | Path | None) -> Path:
    if cloud is not None:
        p = Path(cloud)
        if not p.is_file():
            raise FileNotFoundError(p)
        return p
    for rel in _CLOUD_CANDIDATES:
        cand = run_dir / rel
        if cand.is_file():
            return cand
    checked = ", ".join(str(run_dir / rel) for rel in _CLOUD_CANDIDATES)
    raise FileNotFoundError(f"No free-space cloud found in {run_dir} (checked {checked})")


def export_splat_bundle(
    run_dir: str | Path,
    out_dir: str | Path,
    *,
    scene: str | Path | None = None,
    cloud: str | Path | None = None,
    neutral: str | Path | None = None,
    resolution: tuple[int, int] | None = None,
    save_frames: bool = False,
    export_ply: bool = True,
) -> dict[str, Any]:
    """Export calibrated neutral cameras, free-space splats, and optional frames as a `splat-bundle`.

    The resulting directory follows `gaussian-capture.bundle/1` so downstream tools such as
    `gaussian-hair from-bundle` can consume it directly without importing `gaussian-head`.
    """
    root = Path(run_dir).resolve()
    scene_path = Path(scene) if scene is not None else (root / "capture" / "scene.npz")
    if not scene_path.is_file():
        raise FileNotFoundError(scene_path)
    cloud_path = _resolve_cloud(root, cloud)

    neutral_path = Path(neutral) if neutral is not None else (root / "capture" / "neutral.npy")
    if neutral is not None and not neutral_path.is_file():
        raise FileNotFoundError(neutral_path)
    if save_frames and not neutral_path.is_file():
        raise FileNotFoundError(f"--save-frames requires neutral frames at {neutral_path}")

    with np.load(scene_path, allow_pickle=False) as sc:
        W = np.asarray(sc["W"], dtype=np.float32)
        K = np.asarray(sc["K"], dtype=np.float32)
        pts_key = "p" if "p" in sc else ("xyz" if "xyz" in sc else None)
        points_mm = np.asarray(sc[pts_key], dtype=np.float32) if pts_key is not None else None
        colors_u8 = np.asarray(sc["rgb"], dtype=np.uint8) if "rgb" in sc else None

    if W.ndim != 3 or W.shape[1:] != (4, 4) or len(W) < 2:
        raise ValueError(f"Expected W shape (N>=2, 4, 4) in {scene_path}, got {W.shape}")
    n_views = int(len(W))
    if K.shape == (3, 3):
        K = np.tile(K[None], (n_views, 1, 1))
    if K.shape != (n_views, 3, 3):
        raise ValueError(f"Expected K shape ({n_views}, 3, 3) in {scene_path}, got {K.shape}")

    with np.load(cloud_path, allow_pickle=False) as sp:
        missing = [k for k in _REQUIRED_CLOUD_KEYS if k not in sp]
        if missing:
            raise ValueError(f"Cloud archive {cloud_path} missing required keys: {', '.join(missing)}")
        splats = {k: np.asarray(sp[k], dtype=np.float32) for k in _REQUIRED_CLOUD_KEYS}
        if "H" in sp:
            splats["H"] = np.asarray(sp["H"], dtype=np.float32)

    frames_arr: np.ndarray | None = None
    if neutral_path.is_file():
        frames_arr = np.load(neutral_path, mmap_mode="r")
        if frames_arr.ndim != 4 or frames_arr.shape[0] != n_views or frames_arr.shape[-1] != 3:
            raise ValueError(
                f"Neutral frames {frames_arr.shape} do not match {n_views} cameras in {scene_path}"
            )
        if frames_arr.dtype != np.uint8:
            raise ValueError(f"Expected uint8 neutral frames, got {frames_arr.dtype}")

    if resolution is not None:
        res = (int(resolution[0]), int(resolution[1]))
    elif frames_arr is not None:
        res = (int(frames_arr.shape[2]), int(frames_arr.shape[1]))
    else:
        res = (int(round(2.0 * float(K[0, 0, 2]))), int(round(2.0 * float(K[0, 1, 2]))))
    if res[0] <= 0 or res[1] <= 0:
        raise ValueError(f"Invalid bundle resolution {res}; pass --resolution W H explicitly")

    default_val = [i for i in DEFAULT_NEUTRAL_CHECK if 0 <= i < n_views]
    splits = make_splits(n_views, holdout=default_val) if default_val else make_splits(n_views)

    out = Path(out_dir)
    frame_paths: list[Path] | None = None
    if save_frames:
        assert frames_arr is not None
        frame_dir = out / "frames"
        frame_dir.mkdir(parents=True, exist_ok=True)
        frame_paths = []
        for i in range(n_views):
            dst = frame_dir / f"{i:05d}.png"
            Image.fromarray(np.asarray(frames_arr[i], dtype=np.uint8)).save(dst)
            frame_paths.append(dst)

    bundle_path = write_bundle(
        out,
        W=W,
        K=K,
        resolution=res,
        splats=splats,
        points_mm=points_mm,
        colors_u8=colors_u8,
        frame_paths=frame_paths,
        splits=splits,
        metadata={
            "source_package": "gaussian-head",
            "cloud_name": cloud_path.name,
        },
        export_ply=export_ply,
    )
    issues = validate_bundle(bundle_path)
    if issues:
        raise RuntimeError(f"Exported splat-bundle failed validation: {'; '.join(issues)}")

    sh_degree = 0
    if "H" in splats:
        sh_degree = int(round(np.sqrt(int(splats["H"].shape[1]) + 1))) - 1
    return {
        "bundle": str(bundle_path.resolve()),
        "num_views": n_views,
        "resolution": list(res),
        "num_splats": int(len(splats["x"])),
        "sh_degree": sh_degree,
        "has_points": points_mm is not None,
        "has_ply": bool(export_ply),
        "saved_frames": len(frame_paths) if frame_paths is not None else 0,
    }
