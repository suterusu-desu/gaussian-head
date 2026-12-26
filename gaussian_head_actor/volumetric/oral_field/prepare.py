# SPDX-License-Identifier: MIT
"""Process-isolated CPU calibration. No actor, capture, output cache or path is implicit."""

import argparse
import csv
import json
import os
import time
from pathlib import Path


def write_npz(path, **values):
    import numpy as np

    temp = path.with_suffix(".partial.npz")
    np.savez(temp, **values)
    temp.replace(path)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("actor", "capture", "footage", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--views", type=int, default=192)
    p.add_argument("--jaw-steps", type=int, default=70)
    p.add_argument("--no-hinge-split", action="store_true")
    p.add_argument("--hinge-steps", type=int, default=55)
    p.add_argument(
        "--native-origin",
        action="store_true",
        help="Evaluate the original model chart reference instead of the measured anterior arch",
    )
    p.add_argument("--evaluate", action="store_true", help="Prepare the reserved observations separately")
    return p.parse_args()


def run(args):
    t0 = time.perf_counter()
    if args.views < 12 or args.jaw_steps < 1 or args.hinge_steps < 0:
        raise ValueError("Need at least twelve training views and one geometry update")
    out = args.out.resolve()
    work = out / "work"
    cache = work / ("check" if args.evaluate else "fit")
    cache.mkdir(parents=True, exist_ok=True)
    for var in ("TEMP", "TMP", "TMPDIR"):
        os.environ[var] = str(work)
    os.environ.update(
        CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2"
    )
    import cv2
    import numpy as np
    import torch

    from gaussian_head_actor.volumetric.replay import camera_rows
    from gaussian_head_actor.volumetric.train.capture import RegisteredCapture

    from . import field, jaw, reference, sources
    from .optical import Optical

    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    cv2.setNumThreads(1)
    cap = RegisteredCapture.from_json(args.capture)
    if cap.e.shape[1] != 383:
        raise ValueError("Use the registered GNM driver supplied by capture, before playback refinement")
    seq = cap.sequence
    count = int(seq.check.sum())
    clips, inventory = sources.load_sources(args.footage, seq)
    stage = field.open_stage(args.actor)
    ctx = stage.ctx
    required = [
        args.actor,
        args.capture,
        ctx.checkpoint,
        ctx.actions,
        cap.driver,
        seq.paths.training_frames,
        *seq.paths.held_mattes,
        *sorted(seq.paths.measure_dir.glob("*.npz")),
        *seq.paths.held_fits,
        *sorted(seq.paths.training_frames.parent.glob("native*.npy")),
    ]
    if cap.torso is not None:
        manifest = json.loads(args.capture.read_text(encoding="utf-8-sig"))
        required.append(args.capture.resolve().parent / manifest.get("asset_root", ".") / manifest["torso"])
    digests = [sources.digest(path) for path in required]
    marker = {
        "version": 4,
        "files": digests,
        "source": inventory,
        "views": args.views,
        "steps": args.jaw_steps,
        "hinge": not args.no_hinge_split,
        "hinge_steps": args.hinge_steps,
        "native_origin": args.native_origin,
    }
    flag = work / "identity.json"
    if flag.is_file():
        if json.loads(flag.read_text()) != marker:
            raise ValueError(
                "Use a new output folder after changing raw, registration, matte, model or settings"
            )
    else:
        flag.write_text(json.dumps(marker, indent=2))
    identity = sources.digest(flag)
    origin = None if args.native_origin else torch.from_numpy(reference.estimate(stage.net))
    layout = field.cloud(stage.net, origin)
    print("reference", layout["inc0"].round(3), "native", stage.net.inc0.numpy().round(3), flush=True)
    layout["chart"] = field.chart(layout)
    lut = field.lookup(layout)
    engine = Optical(work)
    print(
        "actor",
        len(layout["use"]),
        "candidate carriers",
        len(layout["tag"]),
        "capture",
        seq.size,
        "reserved",
        count,
        "time",
        round(time.perf_counter() - t0, 1),
        flush=True,
    )
    metric = jaw.measured(stage.net, cap, args.evaluate, origin)
    subset = metric[seq.check == args.evaluate]
    if np.max(abs(subset[:, 0:2] - subset[:, 13:15])) > 0.00002:
        raise ValueError("Inconsistent incisal position or depth descriptors")
    scale, camera = jaw.geometry(metric, cap)
    if args.evaluate:
        if not (work / "layout.npz").is_file():
            raise ValueError("Prepare training data first")
        with np.load(work / "layout.npz") as previous:
            if any(not np.array_equal(previous[k], layout[k]) for k in layout):
                raise ValueError("Actor layout changed")
        selected = np.flatnonzero(seq.check)
    else:
        selected = sources.candidates(seq, metric, scale, camera, args.views)
        fit, stats = jaw.fit(stage, cap, metric, args.jaw_steps, not args.no_hinge_split, origin)
        if args.hinge_steps > 0 and "companion" in fit:
            from .companion import refine

            fit["refined"], hinge = refine(stage, cap, metric, fit, args.hinge_steps, origin)
            np.savetxt(
                out / "axis.csv",
                hinge,
                delimiter=",",
                fmt="%.6f",
                comments="",
                header="jaw,smile,nose,gain,gap_base,gap_peak,gap_refined,wet_base,wet_peak,wet_refined,width_change,corner_change,chin_change,contact_base,contact_peak,contact_refined",
            )
        write_npz(work / "jaw.npz", **fit)
        write_npz(work / "layout.npz", **layout)
        np.savetxt(
            out / "jaw.csv",
            stats,
            delimiter=",",
            fmt="%.6f",
            header="jaw,smile,incisor,opening,width,corner,chin,wet_before,wet_after,pressure_before,pressure_after",
            comments="",
        )
    if np.any(seq.check[selected] != args.evaluate):
        raise AssertionError("Calibration split violation")
    print(
        "selected",
        len(selected),
        "by clip",
        np.bincount(seq.group[selected], minlength=len(seq.ranges) + 1)[1:],
        "time",
        round(time.perf_counter() - t0, 1),
        flush=True,
    )
    slots = {int(k): j for j, k in enumerate(selected)}
    registered = list(camera_rows(cap))
    aggregate = None
    hull = None
    receipt = []
    checksums = [""] * len(selected)
    hashes = [item["sha256"] for item in inventory[2:]]
    for j, (i, rgb) in enumerate(sources.decode(seq, selected, clips, args.evaluate, hashes)):
        key = slots[i]
        path = cache / f"v{key:04d}.npz"
        evidence = cache / f"v{key:04d}.stats.npz"
        if path.is_file() and evidence.is_file():
            with np.load(evidence, allow_pickle=False) as z:
                if (
                    int(z["row"]) != i
                    or bool(z["check"]) != args.evaluate
                    or str(z["identity"]) != identity
                    or str(z["sha256"]) != sources.digest(path)
                ):
                    raise ValueError("Cache split or slot mismatch")
                checksums[key] = str(z["sha256"])
                s, b = z["stats"], z["profile"]
                data = {k: float(z[k]) for k in ("baseline", "support", "matte_error")}
        else:
            row, s, b = field.sample(stage, registered[i], rgb, seq, i, layout, lut, engine)
            write_npz(path, **row)
            checksums[key] = sources.digest(path)
            data = {k: float(row[k]) for k in ("baseline", "support", "matte_error")}
            write_npz(
                evidence,
                row=i,
                check=args.evaluate,
                identity=identity,
                sha256=checksums[key],
                stats=s,
                profile=b,
                **data,
            )
        if aggregate is None:
            aggregate = np.zeros_like(s)
            hull = np.zeros_like(b)
        aggregate += s
        hull += b
        receipt.append(
            dict(
                slot=key,
                row=i,
                take=int(seq.group[i]),
                held=int(seq.kind[i] > 0),
                reserved=int(seq.check[i]),
                gap_mm=float(metric[i, 21]),
                scale=float(scale[i]),
                **data,
            )
        )
        if (j < 3) or ((j + 1) % 12 == 0):
            print(
                "observations",
                j + 1,
                "of",
                len(selected),
                "time",
                round(time.perf_counter() - t0, 1),
                "base",
                round(data["baseline"], 3),
                "support",
                round(data["support"], 3),
                flush=True,
            )
    if len(receipt) != len(selected):
        raise ValueError("Incomplete raw decoding")
    with (cache / "observations.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=receipt[0].keys())
        writer.writeheader()
        writer.writerows(receipt)
    write_npz(
        cache / "complete.npz",
        stats=aggregate,
        profile=hull,
        count=len(receipt),
        check=args.evaluate,
        identity=identity,
        rows=selected,
        sha256=checksums,
        groups=seq.group[selected],
        metric=metric[selected],
    )
    print(
        "complete",
        len(receipt),
        "training" if not args.evaluate else "reserved",
        "seconds",
        round(time.perf_counter() - t0, 1),
        flush=True,
    )


if __name__ == "__main__":
    run(parse())
