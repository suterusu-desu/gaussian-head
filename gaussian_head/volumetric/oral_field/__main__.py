# SPDX-License-Identifier: MIT
"""Calibrate rigid oral surfaces, local illumination and an independent jaw correction on CPU."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ..context import AssetContext
from ..context import file_sha256 as digest


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--actor", type=Path, required=True, help="Trained actor without an oral_field calibration"
    )
    p.add_argument("--capture", type=Path, required=True, help="Registered 383-channel GNM capture JSON")
    p.add_argument("--footage", type=Path, required=True, help="Raw footage manifest associated with capture")
    p.add_argument("--out", type=Path, required=True, help="Fresh external fit directory")
    p.add_argument("--views", type=int, default=192, help="Diverse nonreserved source observations")
    p.add_argument(
        "--sweeps",
        type=Path,
        help="Optional raw sweep directory containing inputs.json and laugh/registration.npz",
    )
    p.add_argument(
        "--evaluate", action="store_true", help="Evaluate all reserved observations in a separate pass"
    )
    return p


def studies(root, ctx):
    """Only a declared and jointly registered held laugh may supply extra arch geometry."""
    if root is None:
        return {}
    from .supplement import exposures

    receipt = root / "inputs.json"
    record = json.loads(receipt.read_text(encoding="utf-8-sig"))
    if ctx.rest_mesh is None or digest(ctx.rest_mesh) != record["rest_sha256"]:
        raise ValueError("Sweep and actor must share their registered rest mesh")
    if "subject_sha256" in record and (
        ctx.subject is None or digest(ctx.subject) != record["subject_sha256"]
    ):
        raise ValueError("Sweep and actor must share their GNM subject")
    if not record.get("source", {}).get("laugh") or not record.get("sha256", {}).get("laugh"):
        raise ValueError("No declared held laugh in the requested sweep")
    source = (root / Path(record["source"]["laugh"]).expanduser()).resolve()
    registration = root / "laugh/registration.npz"
    if digest(source) != record["sha256"]["laugh"]:
        raise ValueError("The supplemental video changed since registration")
    exposures(record["sha256"]["laugh"], ctx.rest_mesh, registration)
    return {"receipt": receipt, "laugh": source, "registration": registration}


def plan(a, extra):
    common = ["--out", a.out]
    prepare = [
        *common,
        "--actor",
        a.actor,
        "--capture",
        a.capture,
        "--footage",
        a.footage,
        "--views",
        a.views,
    ]
    geometry = [*common, "--seed", a.out / "field.npz", "--name", "projected"]
    response = [*common, "--seed", a.out / "projected.npz", "--name", "exposure"]
    yield "prepare", "prepare", prepare, [a.out / "work/fit/complete.npz", a.out / "work/jaw.npz"]
    if extra:
        study = [
            *common,
            "--actor",
            a.actor,
            "--laugh",
            extra["laugh"],
            "--registration",
            extra["registration"],
        ]
        if a.evaluate:
            study.append("--evaluate")
        outputs = [a.out / "work" / ("study_" + item + ".npz") for item in ("geometry", "aperture")]
        yield "study", "supplement", study, [*outputs, a.out / "study.json"]
        geometry.extend(["--scan", outputs[0]])
        response.extend(["--anchor", outputs[1]])
    yield "fit", "fit", [*common, "--actor", a.actor, "--name", "field"], [a.out / "field.npz"]
    yield "anatomy", "anatomy", geometry, [a.out / "projected.npz"]
    yield "response", "response", response, [a.out / "exposure.npz"]
    yield (
        "tissue",
        "tissue",
        [*common, "--seed", a.out / "exposure.npz", "--name", "tissue"],
        [a.out / "tissue.npz"],
    )
    if a.evaluate:
        yield "reserved", "prepare", [*prepare, "--evaluate"], [a.out / "work/check/complete.npz"]
        yield (
            "comparison",
            "check",
            [
                *common,
                "--name",
                "comparison",
                a.out / "field.npz",
                a.out / "exposure.npz",
                a.out / "tissue.npz",
            ],
            [a.out / "comparison/report.json", a.out / "comparison/paired.csv"],
        )


def run(a):
    if a.views < 12:
        raise ValueError("At least twelve training observations are required")
    for item in ("actor", "capture", "footage", "sweeps", "out"):
        path = getattr(a, item)
        if path is not None:
            setattr(a, item, path.expanduser().resolve())
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):
        raise ValueError("Use a fresh external output folder for each solve")
    ctx = AssetContext.from_json(a.actor)
    if "oral_field" in ctx.calibration:
        raise ValueError("Use the trained actor before installing an oral fit")
    if any(p is None for p in (ctx.checkpoint, ctx.actions, ctx.rest_mesh, ctx.subject)):
        raise ValueError("A trained actor with independent controls is required")
    extra = studies(a.sweeps, ctx)
    incoming = dict(
        actor=a.actor,
        capture=a.capture,
        footage=a.footage,
        rest=ctx.rest_mesh,
        subject=ctx.subject,
        checkpoint=ctx.checkpoint,
        actions=ctx.actions,
        **extra,
    )
    if any(not p.is_file() or a.out == p or a.out in p.parents for p in incoming.values()):
        raise ValueError("Expected existing inputs outside the output directory")
    if not shutil.which(os.environ.get("CXX", "g++")):
        raise FileNotFoundError("Set CXX to a local g++ compatible C++17 compiler")
    for mod in ("cv2", "gsplat"):
        if importlib.util.find_spec(mod) is None:
            raise ImportError("Install the raw and cuda extras for CPU fitting of a volumetric stage")
    folder = Path(__file__).resolve().parent
    work = a.out / "work"
    work.mkdir(parents=True)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "-1",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TEMP": str(work),
        "TMP": str(work),
        "TMPDIR": str(work),
    }
    code = [*sorted(folder.glob("*.py")), folder / "rays.cpp", folder / "train.cpp"]
    record = {
        "status": "running",
        "inputs": {k: digest(p) for k, p in incoming.items()},
        "code": {p.name: digest(p) for p in code},
        "tasks": [],
    }
    target = a.out / "run.json"

    def write():
        tmp = target.with_suffix(".partial.json")
        tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
        tmp.replace(target)

    write()
    for task, action, args, expected in plan(a, extra):
        command = [sys.executable, "-B", "-m", __package__ + "." + action, *map(str, args)]
        print("running", task, flush=True)
        start = time.perf_counter()
        log = a.out / (task + ".log")
        with log.open("w", encoding="utf-8") as handle:
            result = subprocess.run(command, check=False, stdout=handle, stderr=subprocess.STDOUT, env=env)
        outputs = {str(p.relative_to(a.out)): digest(p) for p in expected if p.is_file()}
        record["tasks"].append(
            {
                "name": task,
                "command": command,
                "outputs": outputs,
                "exit": result.returncode,
                "seconds": round(time.perf_counter() - start, 3),
            }
        )
        if result.returncode or len(outputs) != len(expected):
            record["status"] = "failed"
            write()
            raise RuntimeError(f"Failed {task}. See {log}")
        write()
    if any(digest(p) != record["inputs"][k] for k, p in incoming.items()) or any(
        digest(p) != record["code"][p.name] for p in code
    ):
        record["status"] = "changed"
        write()
        raise ValueError("A source, input or calibration script changed during fitting")
    record["status"] = "complete"
    write()
    print("fitted", a.out / "tissue.npz", flush=True)


if __name__ == "__main__":
    run(parser().parse_args())
