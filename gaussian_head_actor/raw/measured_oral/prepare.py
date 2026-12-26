# SPDX-License-Identifier: MIT
"""Training-only, full-sensor calibration of a registered full-head capture.
Invoke in a separate CPU process because field.open_stage selects the CPU SH backend.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from gaussian_head_actor.raw.lower_contact import body
from gaussian_head_actor.volumetric import AssetContext
from gaussian_head_actor.volumetric.oral_field import field, jaw, reference, sources, stereo
from gaussian_head_actor.volumetric.oral_field.runtime import signature
from gaussian_head_actor.volumetric.train.capture import RegisteredCapture


def data(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def inventory(path, cap):
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if doc.get("full_head") is not True:
        raise ValueError("A registered full-head performance is required")
    directory = Path(cap.sequence.paths.training_frames).parent
    marker = directory / "full_head.json"
    if not marker.is_file() or json.loads(marker.read_text()) != json.loads(
        (directory / "sources.json").read_text()
    ):
        raise ValueError("Unverified full-head acquisition")
    clips, info = sources.load_sources(path, cap.sequence)
    if not all(item["registered"] for item in info):
        raise ValueError("The complete raw videos must be registered by SHA256")
    digests = [item["sha256"] for item in info[2:]]
    return clips, info, digests


def geometry(stage, cap):
    n = stage.net
    origin = torch.from_numpy(reference.estimate(n))
    layout = field.cloud(n, origin)
    layout["chart"] = field.chart(layout)
    seq = cap.sequence
    if cap.e.shape[1] != 383:
        raise ValueError("Expected a registered GNM facial performance")
    train = np.flatnonzero(~seq.check)
    if not len(train):
        raise ValueError("No training rows")
    m = np.full((seq.size, 31), np.nan, "f")
    lips = np.full((seq.size, len(n.lip), 3), np.nan, "f")
    for i in range(0, len(train), 10):
        rows = train[i : i + 10]
        mesh = body(n, torch.as_tensor(cap.e[rows], dtype=torch.float32))
        m[rows] = jaw.descriptors(n, mesh, origin).numpy()
        lips[rows] = mesh[:, n.lip].numpy()
    if not np.isfinite(m[train]).all() or not np.isfinite(lips[train]).all():
        raise ValueError("Nonfinite GNM measurement")
    return dict(**layout, metric=m, lip=lips, train=train)


def visibility(stage, directory):
    # This is the upstream training survey. Check-only images are
    # absent. An invisible parent is preferred to a new independent primitive.
    dense = Path(directory)

    def read(name):
        return torch.load(dense / name, map_location="cpu", weights_only=True, mmap=True)

    parent = read("origin.pt")["src"].numpy()
    mass = read("visibility.pt")["mass"].numpy()
    field0 = read("rest.pt")
    points = field0["x"].numpy()
    pigment = field0["c"].numpy()
    A = stage.A
    if points.shape != pigment.shape or not np.isfinite(pigment).all():
        raise ValueError("Missing measured rest pigments")
    if not np.array_equal(points, A.x.detach().cpu().numpy()):
        raise ValueError("Dense rest field does not belong to the actor")
    if (
        mass.ndim != 3
        or not mass.size
        or mass.shape[2] != 8
        or parent.shape != (len(points),)
        or parent.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid dense visibility survey")
    size = mass.shape[1]
    if not (np.array_equal(parent[:size], np.arange(size)) and parent.min() >= 0 and parent.max() < size):
        raise ValueError("Wrong dense parent correspondence")
    receipt = json.loads((dense / "fit.json").read_text(encoding="utf-8-sig"))
    if receipt.get("dense_sha256") != sources.digest(dense / "rest.pt"):
        raise ValueError("Wrong dense field receipt")
    if receipt.get("origin_sha256") != sources.digest(dense / "origin.pt"):
        raise ValueError("Wrong origin receipt")
    dose = np.zeros(size, "d")
    for split in mass:
        dose += split[:, 0]
    if not np.isfinite(dose).all() or np.any(dose < 0.0):
        raise ValueError("Invalid optical dose")
    return {
        "base": points.copy(),
        "rgb": pigment.copy(),
        "dose": dose[parent].astype("f"),
        "part": A.part.detach().cpu().numpy(),
        "b": A.b.detach().cpu().numpy(),
        "F": A.r.F.detach().cpu().numpy(),
        "V0": A.r.V_rest.detach().cpu().numpy(),
    }


class Survey:
    def __init__(self, cap, raw, layout):
        self.cap = cap
        self.seq = cap.sequence
        self.layout = layout
        self.train = np.flatnonzero(~self.seq.check)
        if not np.array_equal(self.train, layout["train"]):
            raise ValueError("The registered split has changed")
        self.clips, self.info, self.digests = inventory(raw, cap)
        sources.mapping(self.seq, self.train, source_ids=self.digests)
        self.frames = np.concatenate([x["frame"] for x in self.seq.meas])

    def samples(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        if not np.isin(ids, self.train).all():
            raise ValueError("Attempted to train on a check frame")
        for j, rgb in sources.decode(self.seq, ids, self.clips, source_ids=self.digests):
            K = sources.sensor(self.cap.K[j], rgb)
            yield {
                "row": j,
                "frame": int(self.frames[j]),
                "kind": int(self.seq.kind[j]),
                "group": int(self.seq.group[j]),
                "metric": self.layout["metric"][j],
                "K": K,
                "W": self.cap.W[j],
                "raw": rgb,
            }

    def hold(self, num):
        ids = self.train[self.seq.kind[self.train] == num]
        if len(ids) < 6 or num < 1:
            raise ValueError("Too few distinct nonreserved views of this hold")
        m = self.layout["metric"][ids]
        if np.ptp(m, axis=0).max() > 0.02 or m[0, 21] <= 7.0:
            raise ValueError("A repeated open GNM aperture is required")
        W = self.cap.W[ids]
        if np.ptp(np.unwrap(np.arctan2(W[:, 2, 0], W[:, 2, 2]))) <= 0.28:
            raise ValueError("The hold lacks angular coverage")
        return Hold(self, ids)


class Hold:
    def __init__(self, survey, ids):
        self.layout = survey.layout
        self.rows = list(survey.samples(ids))
        self.ids = np.asarray([r["row"] for r in self.rows])
        if not np.array_equal(np.sort(self.ids), np.sort(ids)):
            raise ValueError("Incomplete registered exposure set")
        self.receipt = {"metric": self.layout["metric"][self.ids]}

    def row(self, index):
        item = self.rows[index]
        W, K = item["W"], item["K"]
        p = self.layout["lip"][item["row"]] @ W[:3, :3].T + W[:3, 3]
        q = p @ K.T
        xy = q[:, :2] / q[:, 2:]
        # Mark the physical 3D mouth projection. Keep the complete source raster.
        mask = np.zeros(item["raw"].shape[:2], "u1")
        cv.fillConvexPoly(mask, cv.convexHull(np.int32(xy.round())), 1)
        mask = cv.GaussianBlur(cv.dilate(mask, np.ones((5, 5), "u1")).astype("f"), (0, 0), 1.1)
        return {
            "W": W,
            "K": K,
            "metric": item["metric"],
            "R": item["metric"][22:].reshape(3, 3),
            "box": np.zeros(2, "i"),
            "goal": item["raw"].astype("f") / 255.0,
            "mask": mask,
        }


@torch.no_grad()
def build(args):
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    folder = args.output
    folder.mkdir(exist_ok=True, parents=True)
    cap = RegisteredCapture.from_json(args.capture)
    if args.upper_hold == args.lower_hold:
        raise ValueError("Use separate, angularly diverse holds for each arch")
    ctx = AssetContext.from_json(args.actor)
    if ctx.asset_root is None or not ctx.actions or not ctx.checkpoint:
        raise ValueError("Need a trained actor with its own actions")
    if Path(cap.sequence.paths.scene_npz).resolve() != (ctx.asset_root / "capture/scene.npz").resolve():
        raise ValueError("Actor and capture belong to different runs")
    if ctx.rest_field is None or ctx.rest_field.resolve() != (args.dense / "rest.pt").resolve():
        raise ValueError("Use the actor's own dense survey")
    wet = ctx.resolve_calibration("oral_calibration")
    # open_stage selects a CPU spherical-harmonics implementation. Confine
    # that selection to this fit even when a caller imports the raw command.
    previous = field.material.shade, field.hooks.shade, field.raster.shade
    try:
        stage = field.open_stage(args.actor)
        layout = geometry(stage, cap)
        support = visibility(stage, args.dense)
    finally:
        field.material.shade, field.hooks.shade, field.raster.shade = previous
    np.savez_compressed(folder / "geometry.npz", **layout)
    np.savez_compressed(folder / "support.npz", **support)
    del stage, support
    survey = Survey(cap, args.footage, layout)
    receipt = {
        "actor": sources.digest(args.actor),
        "capture": sources.digest(args.capture),
        "raw": sources.digest(args.footage),
        "inputs": survey.info,
        "driver": sources.digest(cap.driver),
        "wet": sources.digest(wet),
        "dense": [sources.digest(args.dense / k) for k in ("rest.pt", "visibility.pt", "origin.pt")],
        "split": signature(cap.sequence.check),
        "checkpoint": sources.digest(ctx.checkpoint),
        "actions": sources.digest(ctx.actions),
        "holds": [args.upper_hold, args.lower_hold],
        "train": layout["train"].tolist(),
    }
    for lower, number in enumerate(receipt["holds"]):
        hold = survey.hold(number)
        chart = stereo.measure(hold, range(len(hold.rows)), bool(lower), 0.22)
        np.savez_compressed(folder / ("lower.npz" if lower else "upper.npz"), **chart, rows=hold.ids)
        print(
            "Arch",
            lower,
            "frames",
            len(hold.ids),
            "angle and pigment supported",
            int((chart["uniform"] > 0.45).sum()),
            flush=True,
        )
        del hold
    (folder / "evidence.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Survey complete", len(layout["train"]), "registered training rows", flush=True)
