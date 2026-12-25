"""CPU export of registered pigment evidence for actors with ocular/oral calibration.

The SH constant is a color observation, not reflectance. Only splats with a
positive weight have a separate pigment estimate. Their weights are the
renderer priors (eye blend, enamel authority or tongue confidence), not a
common statistical measure. Dental splats outside the calibrated crown set
are unclassified, not necessarily gingiva.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .oracle import _save


def _indices(values, size):
    index = np.asarray(values)
    if (
        index.ndim != 1
        or index.dtype.kind not in "iu"
        or not len(index)
        or index.min() < 0
        or index.max() >= size
    ):
        raise ValueError("Invalid calibration indices")
    return index


def pigment_map(x, part, eye, mouth):
    """Join calibration-local indices to dense field rows without reordering."""
    n = len(x)
    ids = _indices(eye["ids"], n)
    blade = _indices(mouth["blade"], n)
    teeth = np.flatnonzero((part == 9) | (part == 10))
    crown = teeth[_indices(mouth["enamel"], len(teeth))]
    if (
        not np.array_equal(np.sort(ids), np.flatnonzero(part == 6))
        or not (part[blade] == 11).all()
        or not np.allclose(x[blade], mouth["origin"], atol=0.001, rtol=0)
    ):
        raise ValueError("Mismatched actor calibration layout")
    pigment = np.zeros_like(x)
    weight = np.zeros(n, np.float32)
    iris = np.zeros(n, np.float32)
    enamel = np.zeros(n, bool)
    enamel[crown] = True
    measured = eye["measured"]
    iris[ids] = measured[:, 4]
    for rows, color, scale in (
        (ids, measured[:, :3], measured[:, 3]),
        (crown, mouth["tone"], mouth["authority"]),
        (blade, mouth["wet"], mouth["confidence"]),
    ):
        if (
            len(np.unique(rows)) != len(rows)
            or color.shape != (len(rows), 3)
            or scale.shape != (len(rows),)
        ):
            raise ValueError("Mismatched pigment rows")
        pigment[rows] = color
        weight[rows] = scale
    for values in (pigment, weight, iris):
        if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
            raise ValueError("Invalid pigment evidence")
    return {"pigment": pigment, "weight": weight, "iris": iris, "enamel": enamel}


def export_material(actor, output):
    import torch
    from gaussian_head.volumetric.context import AssetContext
    from gaussian_head.volumetric.material import verify_hair_sh
    from gaussian_head.volumetric.raster import read_rest

    ctx = AssetContext.from_json(actor)
    model = torch.load(ctx.checkpoint, weights_only=True, map_location="cpu")
    config, weights = model["model"], model["weights"]
    path = ctx.resolve_rest_field(config["source"])
    (x, q, scales, op, c, harmonics), parent, _ = read_rest(path, device="cpu")
    stage = torch.load(ctx.stage2, weights_only=True, map_location="cpu")
    _indices(parent.numpy(), len(stage["part_id"]))
    part = stage["part_id"][parent]
    face = stage["binding"][parent]
    if config.get("hair_sh"):
        ctx.check_hash(path, config["hair_sh"].get("source_hash"), label="rest_field")
        ids, dc, h = (weights[k] for k in ("sh_ids", "sh_dc", "sh_lobes"))
        verify_hair_sh(ids, dc, h, part, c, harmonics)
        c[ids] = dc
    with (
        np.load(ctx.resolve_calibration("ocular_pigment"), allow_pickle=False) as eye,
        np.load(
            ctx.resolve_calibration("oral_calibration"), allow_pickle=False
        ) as mouth,
    ):
        if not np.array_equal(
            eye["measured"], weights["reflection.pigment.measured"].numpy()
        ):
            raise ValueError("Ocular pigment and checkpoint disagree")
        evidence = pigment_map(x.numpy(), part.numpy(), eye, mouth)
    _save(
        output,
        x=x.numpy(),
        dc=c.numpy(),
        opacity=op.numpy(),
        face=face.numpy(),
        part=part.numpy(),
        quaternion=q.numpy(),
        scales=scales.numpy(),
        **evidence,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument("output", type=Path)
    export_material(**vars(parser.parse_args()))
