"""MIT. Render only admitted angular witnesses in a short-lived CUDA subprocess."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from ..context import AssetContext, file_sha256
from ..stage import VolumetricStage
from .basis import Layout
from .photo import check_row, observe, render_sample
from .support import Ocular


def extractor_device(device):
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("Supplementary eye sweeps require CUDA. Use --extract-device cuda with --device cpu.")
    return str(device)


def open_stage(ctx, device):
    if "ocular" in ctx.calibration:
        raise ValueError("Use the actor before ocular calibration")
    stage = VolumetricStage(
        ctx, device=device, graph=False, accelerate=False, reuse=False, fade=False, base=0, verbose=False
    )
    if not stage.directional:
        raise ValueError("Expected a model with integrated ocular radiance")
    return stage


def actor_identity(actor, ctx):
    """Bind both eager stages to the same assets, including earlier calibrations and external GNM."""
    hashes = ctx.actor_hashes()
    hashes["config"] = file_sha256(actor)
    hashes["gnm"] = file_sha256(ctx.resolve_gnm_model())
    groups = ctx.resolve_vertex_groups_dir()
    if groups is not None:
        hashes.update({"group/" + p.name: file_sha256(p) for p in groups.glob("*.npz")})
    return hashes


def _primary(work):
    return {part: file_sha256(work / "primary" / (part + ".npz")) for part in ("corneal", "tarsal")}


def _layout(layout):
    # Floating-point field arithmetic may differ across devices. Identity and ordering must be exact.
    return hashlib.sha256(np.stack([layout.ids, layout.side, layout.role]).astype("<i8").tobytes()).hexdigest()


def _cameras(sweep, indices):
    for i in indices:
        check_row(sweep, i)
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate angular training row")
    # Copy the entire commanded packet (including effort, cheek and lid pressure) once per study.
    # Neither a photograph nor validation cameras, landmarks or source paths cross this boundary.
    return {
        "rows": indices,
        "shape": sweep.rgb.shape[1:],
        "e": sweep.e.tolist(),
        "g": sweep.g.tolist(),
        "W": sweep.W[indices].tolist(),
        "K": sweep.K[indices].tolist(),
    }


def _write_sample(work, digest, group, index, data):
    if type(index) is not int or index < 0:
        raise ValueError("Invalid angular row identifier")
    with (work / f"{group}-{index}.npz").open("xb") as stream:
        np.savez(stream, tag=np.asarray(f"{digest}/{group}/{index}"), **data)


def _read_sample(work, digest, group, index, count):
    with np.load(work / f"{group}-{index}.npz", allow_pickle=False) as data:
        if data["tag"].item() != f"{digest}/{group}/{index}":
            raise ValueError("Mismatched angular request or camera row")
        result = {k: data[k] for k in data.files if k != "tag"}
    if len(result["xyz"]) != count:
        raise ValueError("Mismatched angular carrier count")
    return result


def extract_views(layout, sweeps, schedule, *, actor, identity, stage, work, device, wrapper):
    """CPU orchestration. Wait for the renderer to exit before doing any visibility solves."""
    plan = {
        "actor": str(actor),
        "identity": identity,
        "primary": _primary(work),
        "layout": _layout(layout),
        "device": extractor_device(device),
        "studies": [_cameras(s, ids) for s, ids in zip(sweeps, schedule, strict=True)],
    }
    request = work / "request.json"
    with request.open("x", encoding="utf-8") as f:
        json.dump(plan, f, allow_nan=False)
    digest = file_sha256(request)
    command = [sys.executable, "-m", "gaussian_head_actor.volumetric.ocular.extract", "--request", str(request)]
    subprocess.run([*(wrapper or ()), *command], check=True)

    if actor_identity(actor, stage.ctx) != identity or _primary(work) != plan["primary"]:
        raise ValueError("Actor or primary ocular calibration changed during extraction")
    eps, globe = float(stage.net.A.eps), len(stage.net.A.globe)
    return [
        [
            observe(s, i, eps, globe, **_read_sample(work, digest, k, i, len(layout.ids)))
            for i in ids
        ]
        for k, (s, ids) in enumerate(zip(sweeps, schedule, strict=True))
    ]


def render_request(request):
    """Render selected cameras, streaming one uncompressed numeric file at a time."""
    work = request.parent
    body = request.read_bytes()
    digest = hashlib.sha256(body).hexdigest()
    plan = json.loads(body)
    device = extractor_device(plan["device"])
    ctx = AssetContext.from_json(plan["actor"])
    if actor_identity(plan["actor"], ctx) != plan["identity"] or _primary(work) != plan["primary"]:
        raise ValueError("Actor or primary ocular calibration changed before extraction")
    stage = open_stage(ctx, device)
    layout = Layout.actor(stage.net)
    if _layout(layout) != plan["layout"]:
        raise ValueError("Mismatched angular carrier order")
    support = Ocular(stage.net, work / "primary")
    for k, group in enumerate(plan["studies"]):
        e, g = np.asarray(group["e"]), np.asarray(group["g"])
        cameras = zip(group["rows"], group["W"], group["K"], strict=True)
        for i, W, K in cameras:
            sample = render_sample(stage, support, layout, e, g, np.asarray(W), np.asarray(K), group["shape"])
            _write_sample(work, digest, k, i, sample)
            del sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    render_request(parser.parse_args().request)


if __name__ == "__main__":
    main()
