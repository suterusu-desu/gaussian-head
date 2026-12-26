# SPDX-License-Identifier: MIT
"""Calibrate one static upper arch from an actor and two original registered low-view sweeps."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
from gaussian_head_actor.volumetric.context import AssetContext, file_sha256

from . import actor, evidence, scan, surface
from .common import array_hash, content_id


def assets(path):
    cfg = AssetContext.from_json(path)
    return {
        "config": file_sha256(path),
        "rest": file_sha256(cfg.rest_mesh),
        "model": file_sha256(cfg.gnm_model),
        "subject": file_sha256(cfg.subject),
    }


def register_pair(rig, first, second, book):
    if first.resolve() == second.resolve():
        raise ValueError("Need two independent physical scans")
    controls = scan.witnesses(rig)
    refs = {k: book[k] for k in ("tri", "upper", "lower", "seal")}
    for key in ("face", "tag", "angle", "b"):
        refs[key] = np.concatenate([book[key], controls[key]])
    cut = len(book["face"])
    pair = []
    anterior = []
    provenance = []
    for directory in (first, second):
        study = scan.study(directory)
        orbit, meshes = scan.register(rig, study)
        limit = orbit["train"]
        active = np.flatnonzero(limit)
        if np.any(limit[180:]) or np.any(orbit["angle"] & limit):
            raise ValueError("Invalid held exposure split")
        if np.median(orbit["elev"][limit]) < 10.0:
            raise ValueError("Missing low-angle tooth exposure")
        raw = np.load(directory / "raw.npy", mmap_mode="r", allow_pickle=False)
        digest = hashlib.sha256()
        for i in active:
            digest.update(raw[i])
        record = {
            "metadata": {
                k: file_sha256(directory / (k + ".npz")) for k in ("glr", "gmr", "tracked", "stereo")
            },
            "accepted": active.tolist(),
            "accepted_rgb": digest.hexdigest(),
            "f": float(orbit["K"][0, 0, 0]),
            "tilt": float(np.median(orbit["elev"][limit])),
            "median_error_px": float(np.median(orbit["score"][limit])),
        }
        if provenance and record["metadata"] == provenance[0]["metadata"]:
            raise ValueError("Duplicate sweep")
        provenance.append(record)
        print(
            "retained",
            len(active),
            "views, median tilt",
            round(record["tilt"], 2),
            "deg, fit",
            round(record["median_error_px"], 2),
            "px",
            flush=True,
        )
        data = scan.observe(rig, study, refs, orbit, meshes)
        for lower, upper, bag in [(0, cut, pair), (cut, len(refs["face"]), anterior)]:
            sample = dict(data)
            for key in ("scale", "rigid", "scale_clean", "rigid_clean"):
                if np.any(data[key][~limit]):
                    raise ValueError("Reserved data in calibration")
                sample[key] = data[key][:, lower:upper]
            bag.append(sample)
    exposure = evidence.entrance(anterior, controls["kind"])
    guide = evidence.fit(book, pair, exposure)
    return guide, provenance


def run(args):
    import cv2

    cv2.setNumThreads(1)
    output = args.output
    receipt = output.with_suffix(".evidence.json")
    if output.suffix.lower() != ".npz" or output.exists() or receipt.exists():
        raise ValueError("Supply a new .npz output path and reserve its sibling .json receipt")
    source = args.sensor_actor or args.actor
    provenance = {"target": assets(args.actor), "sensor": assets(source)}
    cfg = AssetContext.from_json(args.actor)
    for name in ("oral_field", "joint_effort"):
        provenance["target"][name] = file_sha256(cfg.resolve_calibration(name))
    print("reading live actor", flush=True)
    d, s, tissue = actor.actor(args.actor)
    gc.collect()
    rig = scan.anatomy(source)
    if not np.array_equal(rig.F, d["F"]):
        raise ValueError("Matching GNM topology is required")
    book = surface.sample(d, s)
    book["index"] = np.arange(len(book["face"]))
    guide, sensors = register_pair(rig, args.first, args.second, book)
    del rig
    gc.collect()
    package = surface.calibrate(d, s, tissue, book, guide)
    if np.max(abs(package["delta"])) > 8.0 or not np.isfinite(package["delta"]).all():
        raise ValueError("Excessive displacement in optical attachment")
    package.update(
        format="maxilla-1",
        oral_sha256=provenance["target"]["oral_field"],
        effort_sha256=provenance["target"]["joint_effort"],
    )
    package["digest"] = content_id(package)
    provenance.update(
        sensors=sensors,
        admitted_sites=len(guide["index"]),
        supports=len(package["index"]),
        payload={k: array_hash(v) for k, v in package.items()},
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        np.savez(f, **package)
    with receipt.open("x", encoding="utf-8") as f:
        json.dump(provenance, f, allow_nan=False, indent=2)
    print("complete", len(package["index"]), "fixed supports", output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--actor", type=Path, required=True, help="Fitted actor with oral_field and joint_effort"
    )
    parser.add_argument("--sensor-actor", type=Path, help="Optional matching v4 rest gauge for both scans")
    parser.add_argument("--first", type=Path, required=True, help="Prepared low-view expression sweep")
    parser.add_argument("--second", type=Path, required=True, help="Prepared opposite low-view sweep")
    parser.add_argument("--output", type=Path, required=True, help="New local .npz archive")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
