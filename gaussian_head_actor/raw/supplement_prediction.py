"""CPU GLR and camera-conditioned GMR on original, full-frame exposures."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

from . import observations
from .pipeline import _write
from .precision import GLR_PRESET, GLR_REFINEMENTS, check_glr_file
from .prediction import calibrated_predictor
from .supplement import digest, read


def prior_intrinsic(shape):
    # Fixed long-lens studio prior. Neither moving cameras nor held views in
    # another exposure influence the camera-conditioned expression estimate.
    height, width = shape[:2]
    focal = 4.0 * height
    return np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype="f")


def key_indices(n, bucket):
    if bucket == "orbit":
        return np.arange(0, n, 4)
    return np.arange(n)


def stamp(folder, stage):
    """Bind cached evidence to the exact measurement chain, including model mode."""
    if stage == "glr":
        inputs = dict(measure=digest(folder / "measure.json"), preset=GLR_PRESET,
                      refinement_steps=GLR_REFINEMENTS)
    else:
        inputs = dict(glr=digest(folder / "glr.json"), preset="vit_large",
                      signature="inference_with_camera_to_image")
    return dict(version=1, inputs=inputs, sha256=digest(folder / f"{stage}.npz"))


def verify(folder, stage):
    if read(folder / f"{stage}.json") != stamp(folder, stage):
        raise ValueError(f"Inconsistent {stage} prediction cache in {folder}")
    if stage == "glr":
        check_glr_file(folder / "glr.npz")


def landmarks(folder):
    data = folder / "raw.npy"
    hints = np.load(folder / "tracked.npz")["xy"]
    parts = []
    for i in range(0, len(hints), 16):
        end = min(i + 16, len(hints))
        parts.append(observations._infer((data, i, end, hints[i:end], False)))
        print(folder.name, "GLR ViT-L", end, "/", len(hints), flush=True)
    lm = parts[0][0]
    for part in parts:
        np.testing.assert_array_equal(lm, part[0])
    xy, sigma, ok = (np.concatenate([r[i] for r in parts]) for i in range(1, 4))
    if not ok.all():
        raise ValueError(f"Missing GLR observations in {folder.name}")
    np.savez(folder / "glr.npz", lm=lm, xy=xy, sigma=sigma,
             preset=GLR_PRESET, refinement_steps=GLR_REFINEMENTS)


def poses(folder, infer):
    rgb = np.load(folder / "raw.npy", "r")
    xy = np.load(folder / "glr.npz")["xy"]
    bucket = read(folder / "measure.json")["clip"]["bucket"]
    K = prior_intrinsic(rgb.shape[1:])
    keys = key_indices(len(rgb), bucket)
    prior = np.stack([infer(rgb[i].copy(), xy[i], K) for i in keys])
    np.savez(folder / "gmr.npz", keyframes=keys, gmr=prior, K=K)
    print(folder.name, "GMR ViT-L", len(keys), flush=True)


def predict(folders, workers):
    initialized = False
    for folder in folders:
        if not (folder / "glr.json").exists():
            if not initialized:
                observations._initialize(workers)
                initialized = True
            landmarks(folder)
            _write(folder / "glr.json", stamp(folder, "glr"))
        verify(folder, "glr")
    if initialized:
        del observations._detect, observations._model

    infer = None
    for folder in folders:
        if not (folder / "gmr.json").exists():
            if infer is None:
                infer = calibrated_predictor(workers=workers)
            poses(folder, infer)
            _write(folder / "gmr.json", stamp(folder, "gmr"))
        verify(folder, "gmr")


if __name__ == "__main__":
    root, threads, *keys = sys.argv[1:]
    predict([Path(root) / key for key in keys], int(threads))
