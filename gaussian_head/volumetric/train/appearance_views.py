"""Optional, actor-bound reference observations for oral and chin appearance passes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ...raw.arch_projection import ArchProjection
from ...raw.supplement import validate
from ..context import AssetContext, file_sha256
from .supplemental import detail_objective, labels


def _mask(xy, shape, region, boundary=None):
    import cv2

    pts = np.rint(xy).astype(np.int32)
    span = np.linalg.norm(xy[33] - xy[263])
    if not np.isfinite(span) or span < 32:
        raise ValueError("Invalid facial support")
    mask = np.zeros(shape, np.uint8)
    if region == "dental":
        if boundary is None:
            return mask
        # Sensor rows on the upper side of the projected bite receive more weight.
        loop = pts[[78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]]
        cv2.fillPoly(mask, [loop], 255)
        rr, cc = np.nonzero(mask)
        mask[rr[rr > boundary[cc]], cc[rr > boundary[cc]]] = 60
    elif region == "jaw":
        center = tuple(np.rint(.55 * xy[152] + .45 * xy[17]).astype(int))
        cv2.ellipse(mask, center, (round(.36 * span), round(.21 * span)), 0, 0, 360, 255, -1)
        face = np.zeros_like(mask)
        cv2.fillConvexPoly(face, cv2.convexHull(pts[:468]), 1)
        # Keep silhouettes and the mouth itself out of the chin objective.
        dist = cv2.distanceTransform(face, cv2.DIST_L2, 3)
        mask[(dist < .035 * span) | (np.arange(shape[0])[:, None] < xy[17, 1])] = 0
    else:
        raise ValueError("Unknown region")
    return mask


def export(root, dest, per_clip=12):
    """Seal a portable subset before transferring a head to another machine."""
    root = Path(root).resolve()
    ctx = AssetContext.from_json(root / "actor.json")
    manifest = validate(root)
    arch = ArchProjection.from_context(ctx)
    dest = Path(dest)
    dest.mkdir(exist_ok=False, parents=True)
    records = []
    for key, rules in manifest["supervision"].items():
        folder = root / "supplement" / key
        with np.load(folder / "registration.npz") as reg:
            rows = dict(reg)
        rgb = np.load(folder / "raw.npy", "r")
        for region, actions in (("jaw", {"twist", "open"}), ("dental", {"open", "snarl"})):
            pool = []
            for j in np.flatnonzero(rows["train"]):
                if rows["hold"][j] or not rows["valid"][j]:
                    raise ValueError("Invalid study split")
                tags = labels(rules, rows["f"][j])
                if not tags.intersection(actions) or tags.intersection({"exclude_oral", "soft_skin"}):
                    continue
                xy = rows["xy"][j]
                span = np.linalg.norm(xy[33] - xy[263])
                if rows["lip_score"][j] > .04 * span:
                    continue
                if region == "dental" and (rows["upper_score"][j] > .035 * span
                                            or np.linalg.norm(xy[13] - xy[14]) < .08 * span):
                    continue
                pool.append(j)
            for idx in np.linspace(0, len(pool) - 1, min(per_clip, len(pool)), dtype=int):
                j = pool[idx]
                edge = arch.boundary(rows, j) if region == "dental" else None
                mask = _mask(rows["xy"][j], rgb.shape[1:3], region, edge)
                if np.count_nonzero(mask) < 100:
                    continue
                path = dest / f"{len(records)}.npz"
                np.savez_compressed(path, rgb=rgb[j], mask=mask, **{k: rows[k][j] for k in ("e", "g", "W", "K")})
                records.append(dict(region=region, clip=key, frame=int(rows["f"][j]), sha256=file_sha256(path)))
    if {r["region"] for r in records} != {"jaw", "dental"}:
        raise ValueError("Need clean oral and jaw study frames")
    receipt = dict(subject=file_sha256(ctx.subject), rest=file_sha256(ctx.rest_mesh),
                   manifest=file_sha256(root / "supplement/manifest.json"), records=records)
    (dest / "views.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


class AppearanceViews:
    """Cycle through independent native cameras. Preserve the full primary schedule."""

    def __init__(self, folder, ctx, region, seed):
        self.folder = Path(folder)
        self.rng = np.random.default_rng(seed)
        receipt = json.loads((self.folder / "views.json").read_text(encoding="utf-8"))
        if receipt["subject"] != file_sha256(ctx.subject) or receipt["rest"] != file_sha256(ctx.rest_mesh):
            raise ValueError("Appearance views belong to a different rig")
        self.data = []
        self.history = []
        self.order = []
        for i, row in enumerate(receipt["records"]):
            if row["region"] != region:
                continue
            path = self.folder / f"{i}.npz"
            if file_sha256(path) != row["sha256"]:
                raise ValueError("Appearance view changed")
            with np.load(path) as data:
                self.data.append((row, dict(data)))
        if not self.data:
            raise ValueError("No appearance observations")

    def accumulate(self, parent, step, jaw=None, bound=None):
        if step % 4:
            return
        if not self.order:
            self.order.extend(self.rng.permutation(len(self.data)))
        record, data = self.data[self.order.pop()]
        device = parent.A.bg.device

        def tensor(k):
            return torch.as_tensor(data[k], dtype=torch.float32, device=device)

        e, g, W, K = (tensor(k) for k in ("e", "g", "W", "K"))
        if jaw is None:
            field = parent.field(e, g, W, fade=False)[0]
        else:
            from ..skin_neck import jowl_active

            with torch.no_grad():
                (x, cov, o, c), _, _, v, _ = parent.field(e, g, W, fade=False)
                gate = jowl_active(e)
                x, cov = bound(v, x, cov, gate=gate)
            field = jaw(v, x, cov, o, c, gate=gate)
        rgb = parent.raster(field, W, K, data["rgb"].shape[1::-1])[0]
        loss = detail_objective(rgb, tensor("rgb") / 255., tensor("mask") / 255.)
        (.45 * loss).backward()
        self.history.append([step, record["clip"], record["frame"]])

    def report(self, out):
        (out / "appearance-views.json").write_text(json.dumps(self.history), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    export(args.root, args.dest)
