"""Verify gaussian-head splat-bundle integration with gaussian-capture."""

from __future__ import annotations

import numpy as np

from gaussian_head_actor.bundle import (
    BUNDLE_SCHEMA,
    export_capture_bundle,
    is_bundle,
    load_capture_bundle,
    validate_bundle,
)


def test_head_bundle_roundtrip(tmp_path):
    W = np.repeat(np.eye(4, dtype=np.float32)[None], 3, axis=0)
    W[:, 2, 3] = 850.0
    K = np.zeros((3, 3, 3), dtype=np.float32)
    K[:, 0, 0] = K[:, 1, 1] = 700.0
    K[:, 0, 2] = K[:, 1, 2] = 180.0
    K[:, 2, 2] = 1.0
    cloud = {
        "x": np.random.default_rng(3).normal(0, 50, (24, 3)).astype(np.float32),
        "q": np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (24, 1)),
        "s": np.full((24, 3), 1.2, np.float32),
        "o": np.full(24, 0.8, np.float32),
        "c": np.full((24, 3), 0.5, np.float32),
    }
    out = export_capture_bundle(
        tmp_path / "head_bundle",
        W=W,
        K=K,
        resolution=(360, 360),
        cloud=cloud,
        splits={"train": [0, 1], "val": [2]},
    )
    assert is_bundle(out)
    assert validate_bundle(out) == []
    loaded = load_capture_bundle(out)
    assert loaded.manifest["schema"] == BUNDLE_SCHEMA
    assert loaded.num_splats == 24
    assert loaded.num_views == 3
