# SPDX-License-Identifier: MIT
"""Bound increases in unsupported radiance during fixed-site hair repair."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np


def _envelope(c, h):
    # Addition theorem: a complete real orthonormal SH band of degree l
    # evaluates to a vector of length sqrt((2l + 1)/(4*pi)) in any direction.
    # The DC already includes C0. The per-band bound is convex and rotation
    # invariant, so a single blend weight works for every view and channel.
    upper = c.astype(np.float64)
    for level in (1, 2, 3):
        band = h[:, level**2 - 1 : (level + 1)**2 - 1].astype(np.float64)
        upper += np.linalg.norm(band, axis=1) * math.sqrt((2 * level + 1) / (4 * math.pi))
    return upper.max(axis=1).clip(min=0.0)


def limit_radiance(base, repair):
    """Blend only out-of-budget DC/SH pairs toward the original field.

    Both maps hold CPU numpy arrays. base is the dense rest volume and
    repair is a verified visibility archive with dense indices.
    No fit input is modified.
    """
    ids = np.asarray(repair["repair"])
    count = len(base["o"])
    if (
        ids.ndim != 1 or ids.dtype.kind != "i" or np.any(ids[1:] <= ids[:-1])
        or (len(ids) and (ids[0] < 0 or ids[-1] >= count))
    ):
        raise ValueError("Invalid silhouette repair indices")
    for key, tail in (("o", ()), ("c", (3,)), ("H", (15, 3))):
        for mapping, n in ((base, count), (repair, len(ids))):
            array = mapping[key]
            if array.shape != (n, *tail) or array.dtype != np.float32:
                raise ValueError(f"Invalid silhouette {key} tensor")
    a, c, h = (base[key][ids] for key in ("o", "c", "H"))
    b, v, w = (repair[key] for key in ("o", "c", "H"))
    if any(not np.isfinite(z).all() for z in (a, c, h, b, v, w)):
        raise ValueError("Nonfinite silhouette material")
    if any(np.any((z < 0) | (z > 1)) for z in (a, b)):
        raise ValueError("Invalid silhouette opacity")

    old, new = _envelope(c, h), _envelope(v, w)
    # Preserve ordinary sensor-white support, the previous envelope and
    # the original premultiplied budget when opacity decreases. Zero-alpha
    # sites cannot contribute. Geometry and transmittance stay untouched.
    limit = np.maximum(np.maximum(1.0, old) * b, old * a)
    # Refit only extreme extrapolation. The live shader allows 2x sensor
    # white. A repair must exceed both this headroom and 2x the original
    # premultiplied envelope to lose its unsupported lamp gain.
    active = new * b > 2.0 * limit
    amount = (limit[active] - old[active] * b[active]) / ((new[active] - old[active]) * b[active])
    t = amount.clip(0.0, 1.0)[:, None]
    dc, sh = v.copy(), w.copy()
    dc[active] = c[active] + t * (v[active] - c[active])
    sh[active] = h[active] + t[:, :, None] * (w[active] - h[active])
    return {**repair, "c": dc, "H": sh}


def calibrate(actor, out):
    """Write an independent fit against the sealed rest volume. Keep the input intact."""
    from ..volumetric.context import AssetContext, file_sha256
    from .pipeline import _write
    from .silhouette import _tensor

    ctx = AssetContext.from_json(actor)
    source = ctx.calibration.get("silhouette")
    if source is None:
        raise ValueError("An actor with a fitted silhouette is required")
    target = Path(out).resolve()
    if target.exists():
        raise FileExistsError(target)
    dense = ctx.resolve_rest_field()
    with np.load(source, allow_pickle=False) as archive:
        fit = dict(archive)
    if int(fit["version"].item()) != 1 or str(fit["rest"].item()) != file_sha256(dense):
        raise ValueError("The silhouette has a different rest volume or version")
    base = _tensor(dense)
    repair = limit_radiance({k: base[k].numpy() for k in ("c", "H", "o")}, fit)
    ids = repair["repair"]
    # The mobile field stores dense-to-stage2 ancestry. Resolve material labels
    # the same way as the runtime, including split sites.
    parent = base["parents"].numpy()
    part = _tensor(ctx.resolve_stage2())["part_id"].numpy()
    if (parent.shape != (len(base["o"]),) or parent.dtype.kind != "i"
            or part.ndim != 1 or np.any(parent < 0) or np.any(parent >= len(part))):
        raise ValueError("Invalid rest volume ancestry")
    if np.any(part[parent[ids]] != 1):
        raise ValueError("Cannot recalibrate articulated tissue")
    changed = (np.any(repair["c"] != fit["c"], axis=1)
               | np.any(repair["H"] != fit["H"], axis=(1, 2)))
    target.mkdir(parents=True)
    dest = target / "visibility.npz"
    np.savez(dest, **repair)
    ctx.calibration["silhouette"] = dest
    _write(target / "fit.json", {
        "input_actor": file_sha256(actor), "input_silhouette": file_sha256(source),
        "rest": str(fit["rest"].item()), "stage2": file_sha256(ctx.resolve_stage2()),
        "output_silhouette": file_sha256(dest),
        "candidates": len(ids), "changed": int(changed.sum()),
    })
    _write(target / "actor.json", asdict(ctx))
    return target / "actor.json"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(calibrate(args.actor, args.out))


if __name__ == "__main__":
    main()
