"""Attach measured rest relief and dynamic residuals to a posed GNM surface."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .provenance import digest
from .surface import Refinement, Surface, normals


def expression_mix(pose):
    """Explicit sample weights for the offline blink and fixed-jaw reversal."""
    if pose in {"blink", "smile", "frown", "brow", "jaw"}:
        return {pose: 1.0}
    if pose in {"blink25", "blink50", "blink75"}:
        return {"blink": int(pose[5:]) / 100}
    if pose in {"jaw_smile", "jaw_smile50", "jaw_mid", "jaw_frown50", "jaw_frown"}:
        weights = {"jaw": 0.70}
        if pose != "jaw_mid":
            action = pose.split("_")[1]
            scale = 0.7 if action.startswith("smile") else 1.0
            weights[action.removesuffix("50")] = scale * (
                0.5 if action.endswith("50") else 1.0
            )
        return weights
    if pose in {"jaw_only", "tongue_out", "tongue_blink"}:
        result = {"jaw": 0.8}
        if pose == "tongue_blink":
            result["blink"] = 1.0
        return result
    if pose == "gaze_blink":
        return {"blink": 1.0}
    if pose in {"neutral", "gaze"}:
        return {}
    raise ValueError(f"No residual mix supplied for {pose}")


def recorded_mix(pose, meta):
    """Use the same jaw residual at refinement and in animated shader drivers."""
    if not pose.startswith("steer_"):
        return expression_mix(pose)
    from .tongue import SWEEP

    values = meta["weights"]
    if (
        pose.removeprefix("steer_") not in SWEEP
        or not isinstance(values, dict)
        or set(values) != {"jaw"}
        or type(values["jaw"]) not in (int, float)
        or not 0 < values["jaw"] <= 1
    ):
        raise ValueError("Invalid tongue probe displacement mix")
    return values


def evaluate(base, triangles, offset, deltas):
    if offset.shape != (len(base),) or not np.isfinite(offset).all():
        raise ValueError("Invalid rest height")
    height = offset.copy()
    for amplitude, field in deltas:
        if (
            not 0 <= amplitude <= 1
            or field.shape != offset.shape
            or not np.isfinite(field).all()
        ):
            raise ValueError("Invalid dynamic height")
        height += amplitude * field
    direction = normals(base, triangles)
    posed = base + height[:, None] * direction

    def area(v):
        a, b, c = v[triangles].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    before, after = area(base), area(posed)
    invalid = (before * after).sum(1) <= 0
    if invalid.any():
        raise ValueError(f"Relief flipped {invalid.sum()} triangles")
    return posed


def build(rig, relief, out, poses, *, probes=None, steering=None):
    (out / "poses").mkdir(exist_ok=True, parents=True)
    cage = Surface.load(rig / "rest.npz")
    refine = Refinement(cage)
    skin = refine.build()
    tri = skin.tri
    with np.load(relief / "neutral.npz", allow_pickle=False) as data:
        static = data["offset"]
    for name in poses:
        records = []
        if steering and name in steering:
            path, jaw, manifest = steering[name]
            weights = recorded_mix(name, {"weights": {"jaw": jaw}})
            records.extend([manifest, rig / "rest.npz"])
        else:
            weights = expression_mix(name)
            origin = (
                probes
                if probes is not None and name not in {"neutral", "blink"}
                else rig
            )
            path = origin / (name + ".npz")
        pose = Surface.load(path)
        if not np.array_equal(pose.quads, cage.quads):
            raise ValueError("Rig pose changed cage topology")
        positions = refine.evaluate(pose.vertices)
        deltas = []
        for action, weight in weights.items():
            with np.load(relief / (action + ".npz"), allow_pickle=False) as data:
                deltas.append((weight, data["offset"]))
        vertices = evaluate(positions, tri, static, deltas)
        if name == "neutral":
            replace(skin, vertices=vertices).save(out / "neutral.npz")
        result = out / "poses" / (name + ".npz")
        np.savez(result, vertices=vertices)
        inputs = [
            path,
            *records,
            relief / "neutral.npz",
            *(relief / (k + ".npz") for k in weights),
        ]
        summary = {
            "weights": weights,
            "sha256": digest(result),
            "inputs": {str(p.resolve()): digest(p) for p in inputs},
            "max_mm": float(np.max(np.linalg.norm(vertices - positions, axis=1))),
        }
        result.with_suffix(".json").write_text(
            json.dumps(summary, indent=2), encoding="utf8"
        )
        print(name, summary["max_mm"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("rig", "relief", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("poses", nargs="+")
    build(**vars(parser.parse_args()))
