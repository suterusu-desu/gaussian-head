# SPDX-License-Identifier: MIT
"""Optional CPU fit for the upper lip after fitting the opposed oral field."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from gaussian_head_actor.raw.pipeline import _write
from gaussian_head_actor.volumetric import AssetContext
from gaussian_head_actor.volumetric.base_rig import OfficialGNMRig, upper_basis
from gaussian_head_actor.volumetric.oral_field.fold import Fold, response, rig_signature
from gaussian_head_actor.volumetric.oral_field.sources import digest
from gaussian_head_actor.volumetric.train.capture import RegisteredCapture

from . import fold_fit, upper_rim


def verify_triangles(before, after):
    """Reject inversions and severe changes to area anywhere in the adjusted region."""

    def normals(points):
        a, b, c = np.moveaxis(points, -2, 0)
        return np.cross(b - a, c - a)

    old = normals(before)
    new = normals(after)
    base = np.linalg.norm(old, axis=-1)
    area = np.linalg.norm(new, axis=-1)
    if np.any(base <= 1.0e-7) or np.any((old * new).sum(-1) <= 0.0):
        raise ValueError("Fold calibration would invert a lip triangle")
    ratio = area / base
    if not np.isfinite(ratio).all() or ratio.min() < 0.25 or ratio.max() > 3.0:
        raise ValueError("Excessive distortion of the upper lip")
    return [float(ratio.min()), float(ratio.max())]


def verify(rig, cap, basis, fold, rows):
    # The exposure mask never enters the deployed response. Check the
    # geometry-only guard on every moving training pose, including releases.
    seq = cap.sequence
    train = np.flatnonzero(~seq.check[: seq.dyn_size])
    upper, lower = fold.upper, fold.lower
    ids = torch.cat((upper.flatten(), lower))
    poses = torch.as_tensor(cap.e[train], dtype=torch.float32)
    lip = rig.V_rest[ids] + (poses @ basis[:, ids].flatten(1)).reshape(len(train), -1, 3)
    lift = response(lip[:, :95, 1].reshape(-1, 5, 19), lip[:, 95:, 1], *fold.limits.unbind()).numpy()
    affected = train[lift > 0.0]
    if len(affected) < 3 or not np.isin(affected, rows).all():
        raise ValueError("Insufficient independent upper margin evidence for the fold response")
    faces = rig.F_np[np.isin(rig.F_np, fold.index.numpy()).any(axis=1)]
    sites, inverse = np.unique(faces, return_inverse=True)
    tri = inverse.reshape(faces.shape)
    ids = torch.as_tensor(sites)
    shift = torch.zeros_like(rig.V_rest).index_copy(0, fold.index, fold.delta)[ids]
    ratios = []
    for idx in torch.as_tensor(np.flatnonzero(lift > 0.0)).split(16):
        original = rig.V_rest[ids] + (poses[idx] @ basis[:, ids].flatten(1)).reshape(len(idx), -1, 3)
        revised = original + torch.as_tensor(lift[idx.numpy()])[:, None, None] * shift
        ratios.append(verify_triangles(original[:, tri].numpy(), revised[:, tri].numpy()))
    return {
        "active_training_rows": affected.tolist(),
        "peak_mm": float(lift.max()),
        "area_ratio": [min(pair[0] for pair in ratios), max(pair[1] for pair in ratios)],
    }


def calibrate(actor, capture, footage, out):
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Choose a fresh fold directory")
    raw = json.loads(actor.read_text(encoding="utf-8-sig"))
    if "asset_hashes" in raw or "oral_fold" in (raw.get("calibration") or {}):
        raise ValueError("Use the unpackaged opposed actor before fitting the fold")
    ctx = AssetContext.from_json(actor)
    field = ctx.resolve_calibration("oral_field")
    receipt = json.loads(field.with_name("fit.json").read_text(encoding="utf-8"))
    cap = RegisteredCapture.from_json(capture)
    inputs = {"material": field, "capture": capture, "raw": footage, "driver": cap.driver}
    hashes = {key: digest(path) for key, path in inputs.items()}
    if (
        cap.e.shape[1] != 383
        or receipt.get("oral_version") != 3
        or any(receipt.get(k) != h for k, h in hashes.items())
        or not np.array_equal(receipt.get("train"), np.flatnonzero(~cap.sequence.check))
    ):
        raise ValueError("Mismatched opposed field, training split or registration")
    with np.load(field, allow_pickle=False) as z:
        if z["version"].shape != () or int(z["version"]) != 3:
            raise ValueError("Fit the opposed oral field first")
        profile, origin = z["profile"], z["origin"]
    audit = upper_rim.measure(cap, footage)
    rig = OfficialGNMRig(ctx, device="cpu")
    basis = upper_basis(rig, ctx.resolve_subject()).reshape(383, -1, 3)
    mode, share = fold_fit.solve(rig, basis, cap, audit)
    fold = Fold(rig, profile, origin, mode)
    report = verify(rig, cap, basis, fold, audit["rows"])
    if any(digest(path) != hashes[key] for key, path in inputs.items()):
        raise ValueError("Oral inputs changed during fold calibration")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "oral-fold.npz"
    with path.open("xb") as target:
        np.savez(target, version=1, rig=rig_signature(rig), oral=hashes["material"], mode=mode)
    np.savez(out / "upper-rim.npz", **audit)
    report.update(hashes, actor=digest(actor), direction_share=share, fold=digest(path))
    _write(out / "fit.json", report)
    dst = replace(ctx, calibration=dict(ctx.calibration, oral_fold=path.resolve()))
    _write(out / "actor.json", asdict(dst))
    return out / "actor.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--actor", required=True, type=Path, help="Unpackaged actor with opposed oral field"
    )
    parser.add_argument(
        "--capture", required=True, type=Path, help="The original registered capture.json"
    )
    parser.add_argument("--footage", required=True, type=Path, help="The original full-head raw.json")
    parser.add_argument("--out", required=True, type=Path, help="Fresh private output directory")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(calibrate(args.actor, args.capture, args.footage, args.out))


if __name__ == "__main__":
    main()
