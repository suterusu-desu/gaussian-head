"""Fit an actor's ocular response from its registered capture and optional native held gaze studies."""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..context import AssetContext, file_sha256
from ..train.capture import RegisteredCapture
from . import CalibratedEyes
from .archive import read, save
from .extract import actor_identity, extract_views, extractor_device, open_stage
from .fit import fit_ocular
from .registration import registered_sweeps
from .train import fit_contact


def studies(root, ctx, seq):
    """Bind the registration to the photographs and the primary head, including its gauge."""
    manifest = json.loads((root / "inputs.json").read_text(encoding="utf-8-sig"))
    if manifest["rest_sha256"] != file_sha256(ctx.rest_mesh):
        raise ValueError("Supplementary registration uses another rest mesh")
    if "subject_sha256" in manifest and manifest["subject_sha256"] != file_sha256(ctx.resolve_subject()):
        raise ValueError("Supplementary registration uses another subject")
    names = [key for key in ("high", "temple") if key in manifest["source"]]
    if not names:
        raise ValueError("Expected a high or temple gaze study")
    registered = registered_sweeps(seq, ctx, [root / key for key in names])
    for name, record in zip(names, registered, strict=True):
        expected = manifest["sha256"][name]
        if record.source_sha256 != expected or file_sha256(root / manifest["source"][name]) != expected:
            raise ValueError("Changed source video or mismatched registration")
    return registered


def train(actor, capture, output, *, sweeps=None, device="cuda", steps=3200, seed=2038, limit=28,
          extract_device=None, extract_wrapper=None):
    """Create one portable archive and a separate evidence receipt. Existing actors are left untouched."""
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    if steps < 1 or not 6 <= limit <= 128:
        raise ValueError("Invalid ocular calibration budget")
    if extract_wrapper is not None and (
        not isinstance(extract_wrapper, (list, tuple)) or not extract_wrapper
        or not all(isinstance(p, str) and p for p in extract_wrapper)
    ):
        raise ValueError("Expected a nonempty wrapper argument list")
    if sweeps is not None:
        extract_device = extractor_device(device if extract_device is None else extract_device)
    actor = Path(actor).expanduser().resolve()
    ctx = AssetContext.from_json(actor)
    if ctx.rest_mesh is None:
        raise ValueError("Expected the canonical rest mesh")
    identity = actor_identity(actor, ctx) if sweeps is not None else None
    cap = RegisteredCapture.from_json(capture)
    takes = studies(Path(sweeps).expanduser().resolve(), ctx, cap.sequence) if sweeps is not None else ()
    stage = open_stage(ctx, "cpu")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {}
    with TemporaryDirectory(prefix="eye-fit-", dir=output.parent) as temporary:
        work = Path(temporary)
        primary = work / "primary"
        print("Fitting primary ocular support", flush=True)
        report["primary"] = fit_ocular(stage.net, cap, primary, steps=steps, seed=seed, stage=stage)
        parts = {"tarsal": primary / "tarsal.npz", "corneal": primary / "corneal.npz"}
        if takes:
            print("Fitting angular response from", len(takes), "held gaze studies", flush=True)
            extract = partial(
                extract_views, actor=actor, identity=identity, stage=stage, work=work,
                device=extract_device, wrapper=extract_wrapper,
            )
            contact, follow, receipt = fit_contact(stage, cap.sequence, takes, None, limit=limit, extract=extract)
            report["sweeps"] = receipt
            parts["contact"] = contact
            if follow is not None:
                parts["follow"] = follow
        ready = work / "result"
        ready.mkdir()
        path = ready / "ocular.npz"
        save(path, ctx.rest_mesh, parts)
        CalibratedEyes(stage.net, read(path, ctx.rest_mesh))
        report["ocular_sha256"] = file_sha256(path)
        report["rest_sha256"] = file_sha256(ctx.rest_mesh)
        with (ready / "receipt.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        if output.exists():
            raise FileExistsError(output)
        ready.rename(output)
    return output / "ocular.npz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, required=True, help="Uncalibrated actor JSON")
    parser.add_argument("--capture", type=Path, required=True, help="Registered primary capture JSON")
    parser.add_argument(
        "--sweeps", type=Path, help="Output of gaussian_head_actor.raw.sweeps with high or temple studies"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New private directory for ocular.npz and receipt.json"
    )
    parser.add_argument("--device", default="cuda", help="Default sweep renderer device. Fitting always uses CPU.")
    parser.add_argument("--extract-device", help="Override the supplemental CUDA renderer device (e.g. cuda:0)")
    parser.add_argument(
        "--extract-wrapper-json", type=json.loads, dest="extract_wrapper",
        help="Optional JSON argument list prepended only to the supplemental CUDA renderer command",
    )
    parser.add_argument("--steps", type=int, default=3200)
    parser.add_argument("--seed", type=int, default=2038)
    parser.add_argument("--limit", type=int, default=28, help="Maximum training cameras per held study")
    path = train(**vars(parser.parse_args()))
    print(json.dumps({"calibration": {"ocular": str(path)}}))


if __name__ == "__main__":
    main()
