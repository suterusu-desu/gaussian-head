# SPDX-License-Identifier: MIT
"""Rebuild the performance and independent articulation from a shared fitted bind.

The same facial surfaces, measured relief, masks and registered landmarks drive
both passes. Recalibrating a corrective on its evaluation pose would conceal
motion loss. This stage requires no GNM runtime, GPU or Blender installation.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from . import (
    alar,
    aperture,
    deform,
    nares,
    oral_motion,
    rig_lids,
    rig_measure,
    rig_qa,
    rig_scalp,
    vermilion,
)
from .rig import TAKES, Registration, Take
from .rig_contact import CAGE_GLOBE_SCALE
from .surface import Surface

# These describe the displacement mix for the poses evaluated by rig_probes.
# The full PCA and joint controls are already present in the supplied cages.
CHECKS = (
    Take("neutral"),
    Take("blink", blink=1),
    Take("gaze", from_probe=True),
    Take("gaze_blink", blink=1, from_probe=True),
    Take("jaw_only", jaw=0.8, from_probe=True),
    Take("tongue_out", jaw=0.8, from_probe=True),
    Take("tongue_blink", jaw=0.8, blink=1, from_probe=True),
)


def aligned(main, checks):
    """The reference pair must survive the two paths without any drift."""
    if deform.digest(main / "neutral.npz") != deform.digest(checks / "neutral.npz"):
        raise ValueError("Neutral template differs across performances")
    for name in ("neutral", "blink"):
        for group in ("poses", "combined"):
            rel = Path(group) / (name + ".npz")
            if deform.digest(main / rel) != deform.digest(checks / rel):
                raise ValueError(
                    f"Reference motion differs across performances at {rel}"
                )


def verify(folder, takes, subject, scalp):
    """Check the complete posed shells. Never qualify only a subset of parts."""
    from .rig_scalp import scalp_weights

    base = Surface.load(folder / "neutral.npz")
    with np.load(scalp, allow_pickle=False) as f:
        roots, _ = scalp_weights(base, f["triangles"], 6.0)
    meta = json.loads((folder / "aperture.json").read_text(encoding="utf8"))
    records = {}
    for take in takes:
        name = take.name
        pose = folder / "poses" / (name + ".npz")
        record = meta["poses"][name]
        with np.load(pose, allow_pickle=False) as f:
            points = f["vertices"]
        if (
            deform.digest(pose) != record["sha256"]
            or deform.digest(folder / "combined" / pose.name)
            != record["combined_sha256"]
        ):
            raise ValueError(f"Stale pose {name}")
        if name == "neutral" and not np.array_equal(points, base.vertices):
            raise ValueError("Neutral vertices disagree with the rendered template")
        motion = float(
            np.linalg.norm(points[roots] - base.vertices[roots], axis=1).max()
        )
        if not np.isfinite(motion) or motion > 0.05:
            raise ValueError(f"Cranial motion exceeds 0.05 mm in {name}")
        records[name] = {"sha256": record["sha256"], "scalp_max_mm": motion}
    rig_lids.exposure_report(subject, folder, takes=takes)
    if not rig_qa.audit(folder, list(records), 0, posed_surface=folder):
        raise ValueError(f"Whole head contact failed for {folder}")
    for name, stats in records.items():
        stats["strict_report_sha256"] = deform.digest(
            folder / "qa-displaced" / (name + ".json")
        )
    return records


def fit_form(neutral, cage, subject, oracle, output):
    """Measure one correction on rest. No refitting on expressions or controls."""
    from . import lip_form, nasal_form

    with np.load(subject, allow_pickle=False) as f:
        frame = Registration(f["R"], f["t"])
    surface = Surface.load(neutral)
    raw = Surface.load(cage)
    lip, lips = lip_form.solve(surface, raw, frame, oracle / "neutral")
    tip, nose = nasal_form.solve(surface, raw, frame, oracle / "neutral")
    combined = lip + tip
    if (
        not np.isfinite(combined).all()
        or np.any(combined[surface.group("skin") < 0.5])
        or np.any((lip != 0).any(1) & (tip != 0).any(1))
    ):
        raise ValueError("Unsupported or overlapping surface correction")
    np.savez(output / "form.npz", lip=lip, nose=tip)
    report = {
        "nose": nose,
        "lip": lips,
        "inputs": {
            str(p): deform.digest(p)
            for p in (neutral, cage, subject, output / "form.npz")
        },
    }
    (output / "form.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )
    return combined


def transfer_form(source, dest, delta, record):
    """Update signed and tangential corrections together for each delivered sample."""
    from .fit_maps import split_delta

    base = Surface.load(source / "neutral.npz")
    topology = base.tri
    template = base.vertices + delta
    upstream = json.loads((source / "aperture.json").read_text(encoding="utf8"))
    for folder in ("poses", "combined"):
        (dest / folder).mkdir(parents=True)
    replace(base, vertices=template).save(dest / "neutral.npz")
    inputs = {
        str(path): deform.digest(path)
        for path in (source / "neutral.npz", source / "aperture.json", record)
    }
    upstream["inputs"].update(inputs)
    for name, entry in upstream["poses"].items():
        before, meta = aperture.load_pose(source, name)
        shape = source / "poses" / (name + ".npz")
        previous = source / "combined" / shape.name
        if entry["combined_sha256"] != deform.digest(previous) or entry[
            "sha256"
        ] != deform.digest(shape):
            raise ValueError("Stale surface correction")
        after = before + delta
        rig_scalp.orientation_check(before, after, topology)
        drift = float(abs((after - template) - (before - base.vertices)).max())
        if not (drift <= 1e-10):
            raise ValueError("Expression delta changed during form transfer")
        with np.load(previous, allow_pickle=False) as f:
            shift = f["delta"] + delta
            normal = f["normals"]
        signed, tangent = split_delta(np.zeros_like(shift), normal, shift)
        target = dest / "poses" / shape.name
        packed = dest / "combined" / shape.name
        np.savez(target, vertices=after)
        np.savez(packed, delta=shift, signed=signed, tangent=tangent, normals=normal)
        meta["inputs"].update(
            {
                **inputs,
                str(shape): entry["sha256"],
                str(previous): entry["combined_sha256"],
            }
        )
        entry.update(
            sha256=deform.digest(target),
            combined_sha256=deform.digest(packed),
            form_motion_error_mm=drift,
        )
        meta.update(entry)
        target.with_suffix(".json").write_text(
            json.dumps(meta, indent=2, allow_nan=False), encoding="utf8"
        )
    (dest / "aperture.json").write_text(
        json.dumps(upstream, indent=2, allow_nan=False), encoding="utf8"
    )


def build(
    rig,
    probes,
    subject,
    relief,
    scalp,
    oracle,
    registration,
    atlas,
    output,
    *,
    follicles=None,
    globe_scale=CAGE_GLOBE_SCALE,
    closed_smile=False,
    fit_bind=False,
    refine_form=False,
    tongue_sweep=None,
    tongue_bind_scale=1.0,
):
    """Compose the registered corrections and check the exact resulting geometry."""
    cv2.setNumThreads(2)
    output.mkdir(exist_ok=False, parents=True)
    cage = rig / "rest.npz"
    steering = {}
    if tongue_sweep is not None:
        from .tongue import sweep_sources

        steering = sweep_sources(tongue_sweep, cage)
    if tongue_bind_scale != 1.0 and (
        not fit_bind or not steering or not -0.5 <= tongue_bind_scale <= 1.0
    ):
        raise ValueError(
            "Tongue adjustment requires a fitted bind and a steering sweep"
        )
    checks = CHECKS + tuple(
        Take(name, jaw=jaw, from_probe=True) for name, (_, jaw, _) in steering.items()
    )
    branches = (("performance", TAKES, None), ("articulation", checks, probes))
    for key, takes, extra in branches:
        d = output / key
        deform.build(
            rig,
            relief,
            d / "displaced",
            [t.name for t in takes],
            probes=extra,
            steering=steering if extra else None,
        )
        rig_scalp.build(d / "displaced", scalp, d / "scalp", takes=takes)
        rig_lids.build(subject, d / "scalp", d / "lids", takes=takes)
        nares.build(d / "lids", oracle / "neutral", d / "nares", takes=takes)
        vermilion.build(
            subject,
            cage,
            d / "nares",
            registration,
            oracle / "neutral",
            d / "lips",
            takes=takes,
        )
    main, controls = output / "performance", output / "articulation"
    aligned(main / "lips", controls / "lips")
    alar.build(
        main / "lips",
        oracle / "neutral",
        output / "alar",
        articulation=controls / "lips",
    )
    stage = "bind" if refine_form else "final"
    for key, _, extra in branches:
        d = output / key
        aperture.build(
            main / "lips",
            subject,
            cage,
            atlas,
            registration,
            output / "alar/deltas",
            d / "limit",
            articulation=d / "lips" if extra else None,
            follicles=follicles,
            globe_scale=globe_scale,
        )
        oral_motion.prepare(
            d / "limit",
            subject,
            cage,
            oracle,
            d / stage,
            closed_smile=closed_smile and extra is None,
            fit_bind=fit_bind and extra is None,
            calibration=main / stage / "oral.json" if extra else None,
            tongue_bind_scale=tongue_bind_scale if extra is None else 1.0,
        )
    if refine_form:
        aligned(main / stage, controls / stage)
        shift = fit_form(main / stage / "neutral.npz", cage, subject, oracle, output)
        for branch in (main, controls):
            transfer_form(branch / stage, branch / "final", shift, output / "form.json")
    aligned(main / "final", controls / "final")
    values = rig_measure.diagnose(subject, cage, main / "final", scalp)
    (main / "final/measure.json").write_text(
        json.dumps(values, indent=2, allow_nan=False), encoding="utf8"
    )
    report = {
        key: verify(output / key / "final", takes, subject, scalp)
        for key, takes, _ in branches
    }
    (output / "verified.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in (
        "rig",
        "probes",
        "subject",
        "relief",
        "scalp",
        "oracle",
        "registration",
        "atlas",
        "output",
    ):
        parser.add_argument(field, type=Path)
    parser.add_argument("--follicles", type=Path)
    parser.add_argument("--globe-scale", type=float, default=CAGE_GLOBE_SCALE)
    parser.add_argument("--closed-smile", action="store_true")
    parser.add_argument("--fit-bind", action="store_true")
    parser.add_argument("--refine-form", action="store_true")
    parser.add_argument("--tongue-sweep", type=Path)
    parser.add_argument("--tongue-bind-scale", type=float, default=1.0)
    build(**vars(parser.parse_args()))
