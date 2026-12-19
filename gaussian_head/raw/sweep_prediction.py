"""GLR and camera-conditioned GMR on full portrait sensors in the prediction environment."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import observations
from .precision import GLR_PRESET, GLR_REFINEMENTS
from .prediction import calibrated_predictor, keyframes
from .sweeps import JOY_STOP, PERFORMANCES


def predict(folders):
    observations._initialize(6)
    for folder in folders:
        data = folder / "raw.npy"
        rgb = np.load(data, "r")
        hints = np.load(folder / "tracked.npz")["xy"]
        parts = []
        for i in range(0, len(rgb), 24):
            end = min(i + 24, len(rgb))
            parts.append(observations._infer((data, i, end, hints[i:end], False)))
            print(folder.name, "GLR ViT-L", end, "/", len(rgb), flush=True)
        lm = parts[0][0]
        xy, sigma, ok = (np.concatenate([r[i] for r in parts]) for i in range(1, 4))
        if not ok.all():
            raise ValueError(f"Missing GLR observations in {folder.name}")
        np.savez(folder / "glr.npz", lm=lm, xy=xy, sigma=sigma, ok=ok,
                 preset=GLR_PRESET, refinement_steps=GLR_REFINEMENTS)
    # Release the 1.6 GB GLR before instantiating the camera-conditioned GMR.
    del observations._detect, observations._model
    infer = calibrated_predictor()
    for folder in folders:
        rgb = np.load(folder / "raw.npy", "r")
        xy = np.load(folder / "glr.npz")["xy"]
        if folder.name in PERFORMANCES:
            # Frontal performance under the protocol's long-lens prior.
            K = np.array([[5400, 0, 360], [0, 5400, 480], [0, 0, 1]], dtype="f")
        else:
            K = np.load(folder / "stereo.npz")["K"]
        # Reserve the second laugh as a complete sequence. Even motion-based
        # key selection must not depend on speed in the other performance.
        keys = keyframes(xy) if folder.name != "joy" else np.unique(
            np.r_[0:JOY_STOP:4, keyframes(xy[:JOY_STOP]), JOY_STOP + keyframes(xy[JOY_STOP:])]
        )
        print(folder.name, "GLR", len(xy), "GMR", len(keys), "focal", K[0, 0], flush=True)
        poses = np.stack([infer(rgb[i].copy(), xy[i], K) for i in keys])
        np.savez(folder / "gmr.npz", keyframes=keys, gmr=poses, K=K)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    predict(parser.parse_args().folders)
