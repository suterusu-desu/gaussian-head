# SPDX-License-Identifier: MIT
"""Fit silhouette visibility from the two original orbits after the density pass.

Prepare runs on the CPU and produces the terminal-surface observations.
Solve fits optical support and local material on CUDA. Bind only writes
a new actor manifest and can be repeated for the same dense volume.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from ..volumetric.context import AssetContext, file_sha256
from ..volumetric.train.data import SplitSpec
from .pipeline import _write, provenance


BACKGROUND = np.float32([0.15, 0.16, 0.18])


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _tensor(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _plates(root):
    capture = root / "capture"
    split = SplitSpec()
    photos = np.load(capture / "neutral.npy", mmap_mode="r")
    composites = np.load(capture / "training.npy", mmap_mode="r")[split.segments[-1][1]:]
    if any(a.shape != (split.neutral_count, 720, 720, 3) or a.dtype != np.uint8 for a in (photos, composites)):
        raise ValueError("Expected paired photographic and dark training orbits")
    with np.load(capture / "scene.npz", allow_pickle=False) as scene:
        W, K = scene["W"], scene["K"]
    if W.shape != (len(photos), 4, 4) or K.shape != (len(photos), 3, 3):
        raise ValueError("Expected one calibrated camera per orbit frame")
    return W, K, photos, composites, split.neutral_train()


def transfer(field, dense, source):
    """Derive one unambiguous remapping for fixed sites after density growth."""
    if (source.shape != (len(dense["x"]),) or source.dtype != torch.int64
            or (source < 0).any() or (source >= len(field["x"])).any()):
        raise ValueError("Invalid dense ancestry")
    if not torch.equal(dense["parents"], field["parents"][source]):
        raise ValueError("The density stage changed the parent rig")
    origin = torch.where(field["part"] == 1)[0]
    target = torch.where(field["part"][source] == 1)[0]
    if not torch.equal(origin, source[target]):
        raise ValueError("Density growth changed the order or count of fixed sites")
    for k in "xqsocH":
        if not torch.equal(dense[k][target], field[k][origin]):
            raise ValueError(f"Density growth changed fixed {k}")
    index = torch.full_like(field["part"], -1, dtype=torch.int64)
    index[origin] = target
    return index.numpy()


def prepare(root: Path):
    from ..volumetric.silhouette.contour import fit

    import cv2

    cv2.setNumThreads(1)
    source = _read(root / "inputs.json")
    if source["sha256"] != provenance(source["source"]):
        raise ValueError("Capture files changed after preparation")
    dest = root / "silhouette"
    receipt = dest / "contours.json"
    if dest.exists():
        raise FileExistsError(dest)
    current = _read(root / "dense/fit.json")
    paths = {
        "input_rest_sha256": root / "rest/mobile/rest.pt",
        "dense_sha256": root / "dense/rest.pt",
        "origin_sha256": root / "dense/origin.pt",
    }
    if any(file_sha256(path) != current[k] for k, path in paths.items()):
        raise ValueError("The rest field or density ancestry has changed")
    field = _tensor(paths["input_rest_sha256"])
    index = transfer(field, _tensor(paths["dense_sha256"]), _tensor(paths["origin_sha256"])["src"])
    base = {key: field[key].numpy() for key in ("x", "q", "s", "part", "binding")}
    with np.load(source["source"]["gnm_model"], allow_pickle=False) as model:
        triangles = model["triangles"][base["binding"]]
        attachment = model["skinning_weights"][0][triangles].mean(1)
    if attachment.shape != (len(index),) or not np.isfinite(attachment).all():
        raise ValueError("Expected one GNM root weight per Gaussian")
    data = fit(base, attachment, *_plates(root), BACKGROUND)
    dest.mkdir()
    path = dest / "contours.npz"
    np.savez(path, index=index, attachment=np.float32(attachment), **data)
    sources = [*paths.values(), root / "inputs.json", root / "dense/fit.json", path]
    sources += [root / "capture" / name for name in ("scene.npz", "neutral.npy", "training.npy")]
    _write(receipt, {"inputs": {p.relative_to(root).as_posix(): file_sha256(p) for p in sources}})
    print("Terminal candidates", len(data["terminal"]), flush=True)
    return path


def check(root):
    hashes = _read(root / "silhouette/contours.json")["inputs"]
    if any(file_sha256(root / name) != digest for name, digest in hashes.items()):
        raise ValueError("Contour fit inputs or outputs changed")
    return hashes


def solve(root):
    from ..volumetric.raster import ensure_gsplat
    from ..volumetric.silhouette.refine import reconstruct

    dest = root / "silhouette"
    target = dest / "visibility.npz"
    if target.exists():
        raise FileExistsError(target)
    hashes = check(root)
    context = AssetContext.from_json(root / "actor.json")
    ensure_gsplat(context.gsplat_cuda_dir)
    field = _tensor(root / "rest/mobile/rest.pt")
    with np.load(dest / "contours.npz", allow_pickle=False) as archive:
        params = reconstruct(field, dict(archive), *_plates(root), BACKGROUND)
    np.savez(target, version=1, rest=hashes["dense/rest.pt"], **params)
    _write(dest / "fit.json", dict(visibility=file_sha256(target), inputs=hashes))
    return target


def bind(root, actor, target):
    if actor is None or target is None:
        raise ValueError("Bind requires --actor and --out")
    if target.exists():
        raise FileExistsError(target)
    ctx = AssetContext.from_json(actor)
    if "silhouette" in ctx.calibration or ctx.checkpoint is None:
        raise ValueError("Expected a trained actor without an existing silhouette fit")
    folder = root / "silhouette"
    path = folder / "visibility.npz"
    data = _read(folder / "fit.json")
    if (file_sha256(path) != data["visibility"]
            or file_sha256(ctx.resolve_rest_field()) != data["inputs"]["dense/rest.pt"]):
        raise ValueError("Material and selected rest field disagree")
    ctx.calibration["silhouette"] = path
    _write(target, asdict(ctx))
    return target


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("stage", choices=("prepare", "solve", "bind"))
    cli.add_argument("--actor", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    root = args.run.resolve()
    if args.stage == "bind":
        print(bind(root, args.actor, args.out))
    else:
        print((prepare if args.stage == "prepare" else solve)(root))


if __name__ == "__main__":
    main()
