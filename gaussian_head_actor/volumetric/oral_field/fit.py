# SPDX-License-Identifier: MIT
"""Fit a native 3D Gaussian mouth correction using the prepared nonreserved observations."""

import argparse
import json
import os
import time
from pathlib import Path


def controls(actor, out):
    import numpy as np

    from .photo import load
    from .runtime import signature
    from .sources import digest

    actor = actor.resolve()
    context = json.loads(actor.read_text(encoding="utf-8-sig"))
    actions = (actor.parent / context.get("asset_root", ".") / context["actions"]).resolve()
    marker = json.loads((out / "work/identity.json").read_text())
    if digest(actor) != marker["files"][0] or digest(actions) != marker["files"][3]:
        raise ValueError("Actor or its independent controls changed after preparation")
    fit = load(out / "work/jaw.npz")
    names = ["jaw_surface"] + (["jaw_companion"] if "companion" in fit else [])
    with np.load(actions, allow_pickle=False) as ctrl:
        return signature(*[ctrl[k] for k in names]), fit


def save(data, actor, D, dc, gain, path, correction, shape):
    import numpy as np

    from .runtime import signature

    ctrl, fit = controls(actor, data.out)
    layout = data.layout
    # The output is a static field aligned to the actor. No target images, row numbers,
    # sample embeddings, camera matrices, or source-specific expression vectors are stored.
    keep = (np.abs(D).max(1) > 1.0e-6) | (np.abs(dc).max(1) > 1.0e-6)
    mask = layout["use"].copy()
    mask[mask] = keep
    cloud = signature(layout["coord"][keep], layout["tag"][keep].astype("i"))
    package = {
        "version": 1,
        "mask": mask,
        "cloud": cloud,
        "controls": ctrl,
        "delta": D[keep],
        "light": dc[keep],
        "gain": gain[keep],
        "jaw_surface": (shape * fit["surface"]).astype("f"),
    }
    if not json.loads((data.work / "identity.json").read_text()).get("native_origin", True):
        package["origin"] = layout["inc0"]
    if "companion" in fit:
        axis = fit["refined"] if "refined" in fit and shape == 0.0 else fit["companion"]
        package["jaw_companion"] = (correction * axis).astype("f")
    else:
        package["jaw_surface"] = (correction * fit["surface"]).astype("f")
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **package)
    tmp.replace(path)
    print("saved", path.name, "active", int(mask.sum()), "bytes", path.stat().st_size, flush=True)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--name", default="oral")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--light-steps", type=int, default=60)
    parser.add_argument("--rigid", type=float, default=0.78)
    parser.add_argument("--coverage", type=float, default=0.30)
    parser.add_argument("--companion", type=float, default=1.0)
    parser.add_argument("--surface", type=float, default=0.0)
    parser.add_argument("--reuse-geometry", type=Path)
    args = parser.parse_args()
    if not args.name.isidentifier() or args.epochs < 1:
        raise ValueError("Invalid fit name or epoch count")
    if not all(0.0 <= x <= 1.0 for x in (args.rigid, args.coverage, args.companion, args.surface)):
        raise ValueError("Calibration strengths must be in [0,1]")
    out = args.out.resolve()
    tmp = str(out / "work")
    os.environ.update(
        CUDA_VISIBLE_DEVICES="-1",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        TEMP=tmp,
        TMP=tmp,
        TMPDIR=tmp,
    )
    import cv2
    import numpy as np
    import torch

    from .photo import Data, train
    from .sources import digest

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    data = Data(out)
    data.train_only()
    controls(args.actor, out)
    start = time.perf_counter()
    if args.reuse_geometry is not None:
        with np.load(args.reuse_geometry, allow_pickle=False) as f:
            if str(f["identity"]) != digest(out / "work/identity.json"):
                raise ValueError("Geometry belongs to another prepare pass")
            D = f["D"]
    else:
        D, history = train(data, args.epochs, args.rigid, args.coverage)
        np.savetxt(
            out / (args.name + "_epochs.csv"),
            history,
            delimiter=",",
            fmt="%.6f",
            comments="",
            header="epoch,photo,lower_mass",
        )
        np.savez(
            out / "work" / (args.name + "_geometry.npz"), D=D, identity=digest(out / "work/identity.json")
        )
    dc = np.zeros((len(D), 15), "f")
    gain = np.zeros(len(D), "f")
    save(data, args.actor, D, dc, gain, out / (args.name + "_geometry.npz"), args.companion, args.surface)
    if args.light_steps > 0:
        from .lighting import fit

        dc, gain = fit(data, D, args.light_steps)
    save(data, args.actor, D, dc, gain, out / (args.name + ".npz"), args.companion, args.surface)
    print("done seconds", round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    run()
