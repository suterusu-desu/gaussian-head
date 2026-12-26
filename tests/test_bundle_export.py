"""CPU tests for exporting a validated `gaussian-capture.bundle/1` from a `gaussian-head` run."""

from __future__ import annotations

import numpy as np
import pytest

from gaussian_capture import BUNDLE_SCHEMA, read_bundle, validate_bundle
from gaussian_head_actor.bundle_export import export_splat_bundle
from gaussian_head_actor.cli import build_parser, execute


def _make_fake_run(run_dir, *, n_views: int = 8, size: int = 32, with_frames: bool = True):
    (run_dir / "capture").mkdir(parents=True)
    (run_dir / "field").mkdir(parents=True)

    W = np.repeat(np.eye(4, dtype=np.float32)[None], n_views, axis=0)
    W[:, 2, 3] = 850.0
    K = np.array(
        [[600.0, 0.0, size * 0.5], [0.0, 600.0, size * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    rng = np.random.default_rng(19)
    p = rng.normal(0.0, 35.0, size=(20, 3)).astype(np.float32)
    rgb = rng.integers(30, 230, size=(20, 3), dtype=np.uint8)
    np.savez(run_dir / "capture" / "scene.npz", W=W, K=K, p=p, rgb=rgb)

    if with_frames:
        frames = rng.integers(0, 255, size=(n_views, size, size, 3), dtype=np.uint8)
        np.save(run_dir / "capture" / "neutral.npy", frames)

    q = rng.normal(size=(16, 4)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    np.savez(
        run_dir / "field" / "cloud.npz",
        x=rng.normal(0.0, 30.0, size=(16, 3)).astype(np.float32),
        q=q,
        s=rng.uniform(0.5, 2.0, size=(16, 3)).astype(np.float32),
        o=rng.uniform(0.2, 0.9, size=(16,)).astype(np.float32),
        c=rng.uniform(0.1, 0.9, size=(16, 3)).astype(np.float32),
        H=rng.normal(0.0, 0.03, size=(16, 15, 3)).astype(np.float32),
    )


def test_export_splat_bundle_cli_and_frames(tmp_path):
    run_dir = tmp_path / "run-01"
    _make_fake_run(run_dir, n_views=8, size=24, with_frames=True)
    out_dir = tmp_path / "bundle"

    args = build_parser().parse_args(
        ["export-bundle", str(run_dir), "--out", str(out_dir), "--save-frames"]
    )
    report = execute(args)

    assert report["num_views"] == 8
    assert report["num_splats"] == 16
    assert report["sh_degree"] == 3
    assert report["saved_frames"] == 8
    assert validate_bundle(out_dir) == []

    bundle = read_bundle(out_dir)
    assert bundle.manifest["schema"] == BUNDLE_SCHEMA
    assert bundle.resolution == (24, 24)
    assert bundle.sh_degree == 3
    assert len(bundle.frame_paths) == 8
    assert all(p.is_file() for p in bundle.frame_paths)
    assert set(bundle.splits["train"]).isdisjoint(bundle.splits["val"])


def test_export_splat_bundle_without_frames_and_fail_closed(tmp_path):
    run_dir = tmp_path / "run-02"
    _make_fake_run(run_dir, n_views=6, size=32, with_frames=False)

    with pytest.raises(FileNotFoundError, match="--save-frames"):
        export_splat_bundle(run_dir, tmp_path / "fail", save_frames=True)

    report = export_splat_bundle(run_dir, tmp_path / "ok", export_ply=False)
    assert report["resolution"] == [32, 32]
    assert report["has_ply"] is False
    assert validate_bundle(tmp_path / "ok") == []
