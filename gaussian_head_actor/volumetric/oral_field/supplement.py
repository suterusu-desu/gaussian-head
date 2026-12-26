# SPDX-License-Identifier: MIT
"""Create optional geometry-only evidence from a bound native held-expression raw clip."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import study
from .sources import digest


def stamp(value):
    a = np.asarray(value)
    if a.shape != () or a.dtype.kind not in ("S", "U"):
        raise ValueError("Expected a scalar source SHA256 string")
    word = a.item()
    if isinstance(word, bytes):
        word = word.decode("ascii")
    if len(word) != 64 or any(c not in "0123456789abcdef" for c in word):
        raise ValueError("Invalid source hash")
    return word


def explicit(root, path):
    return (root / Path(path).expanduser()).resolve()


def camera(actor, raw, registration, work):
    metadata = json.loads((work / "identity.json").read_text(encoding="utf-8-sig"))
    if metadata["files"][0] != digest(actor):
        raise ValueError("The study requires the prepared actor")
    record = json.loads(actor.read_text(encoding="utf-8-sig"))
    root = explicit(actor.parent, record.get("asset_root", "."))
    rest = explicit(root, record["rest_mesh"])
    source = digest(raw)
    if any(entry["sha256"] == source for entry in metadata["source"]):
        raise ValueError("Supplemental raw clip repeats an existing training source")
    table = exposures(source, rest, registration)
    with np.load(work / "layout.npz", allow_pickle=False) as layout:
        origin = layout["inc0"]
        centre = layout["arch_c"]
    if origin.shape != (3,) or centre.shape != (3,) or not np.isfinite([origin, centre]).all():
        raise ValueError("Invalid prepared oral geometry")
    return table, origin, centre, source


def exposures(source, rest, registration):
    """Validate the camera table against raw-video and registered-rest digests."""
    with np.load(registration, allow_pickle=False) as z:
        if source != stamp(z["source_sha256"]) or digest(rest) != stamp(z["rest_sha256"]):
            raise ValueError("Study registration does not match the raw video and actor mesh")
        table = {k: z[k] for k in ("f", "W", "K", "yaw", "xy", "train", "hold")}
    f = table["f"]
    n = len(f)
    if f.shape != (n,) or f.dtype.kind not in "iu" or n < 12 or np.min(f) < 0 or np.any(f[1:] <= f[:-1]):
        raise ValueError("Expected a finite ordered raw exposure set")
    for key, shape in (("W", (n, 4, 4)), ("K", (n, 3, 3)), ("yaw", (n,)), ("xy", (n, 478, 2))):
        a = table[key]
        if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
            raise ValueError("Invalid registered " + key)
    W, K = table["W"], table["K"]
    R = W[:, :3, :3]
    if (
        not np.allclose(W[:, 3], [0.0, 0.0, 0.0, 1.0], atol=1.0e-4)
        or np.max(abs(R @ R.transpose(0, 2, 1) - np.eye(3))) > 0.004
        or np.min(np.linalg.det(R)) < 0.995
        or np.any(K[:, 0, 0] <= 0.0)
        or np.any(K[:, 1, 1] <= 0.0)
        or not np.allclose(K[:, 2], [0.0, 0.0, 1.0], atol=1.0e-5)
        or np.max(abs(K[:, 0, 1])) > 0.0001
        or np.max(abs(K[:, 1, 0])) > 0.0001
    ):
        raise ValueError("Invalid pinhole or world-to-camera convention")
    train, hold = table["train"], table["hold"]
    if (
        train.shape != (n,)
        or hold.shape != (n,)
        or train.dtype != np.bool_
        or hold.dtype != np.bool_
        or np.any(train == hold)
        or train.sum() < 12
        or hold.sum() < 1
    ):
        raise ValueError("Expected explicit disjoint calibration and withheld views")
    angle = table["yaw"][train]
    if np.ptp(angle) < 28.0 or np.sum(abs(angle) <= 10.0) < 3:
        raise ValueError("Insufficient angular support for a 3D contour")
    return table


def decode(raw, table, training=True):
    import cv2

    chosen = table["train" if training else "hold"]
    selected = {int(f): int(j) for j, f in enumerate(table["f"]) if chosen[j]}
    cap = cv2.VideoCapture(str(raw), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    if not cap.isOpened():
        raise OSError("Could not decode the additional held video")
    size = None
    try:
        for k in range(max(selected) + 1):
            if not cap.grab():
                raise ValueError("Study frame index out of bounds")
            if k not in selected:
                continue
            ok, image = cap.retrieve()
            if not ok or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError("Expected RGB image data")
            if size is not None and size != image.shape:
                raise ValueError("Sensor changed during an exposure")
            size = image.shape
            i = selected[k]
            view = table["xy"][i]
            lip = view[study.INNER]
            if np.any(lip < 0.0) or np.any(lip >= image.shape[1::-1]):
                raise ValueError("Measured mouth outside sensor, check native coordinates")
            patch, origin, mask = study.score(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), view)
            y = patch[:, :, 1].astype("f") / 255.0
            lo = cv2.GaussianBlur(y, (0, 0), 1.55)
            detail = np.clip((y - lo) / np.maximum(lo, 0.20), -0.45, 0.38)
            yield {
                "W": table["W"][i].astype("f"),
                "K": table["K"][i].astype("f"),
                "yaw": table["yaw"][i],
                "box": origin,
                "image": patch.copy(),
                "detail": detail,
                "mask": mask,
                "edges": study.contours(mask),
            }
    finally:
        cap.release()


def solve(raw, table, origin, centre):
    training = list(decode(raw, table))
    if len(training) != int(table["train"].sum()):
        raise ValueError("Incomplete calibration data")
    charts = []
    surfaces = []
    stat = []
    for lower in (False, True):
        chart = study.chart_measure(training, lower, origin)
        surface = study.arch(chart, lower)
        keep = abs(surface[:, 0]) < 6.0
        if np.sum(surface[keep, 4] > 0.5) < 9:
            raise ValueError("Insufficient central arch exposure")
        stat.append([float(np.median(chart["edge"][keep])), float(np.median(surface[keep, 3]))])
        charts.append(chart)
        surfaces.append(surface)
    train = table["train"]
    P = table["K"][train] @ table["W"][train, :3]
    corner = []
    deviation = []
    for k in (78, 308):
        position, err = study.point(P, table["xy"][train, k])
        corner.append(position[0])
        deviation.append(float(np.median(err)))
    gap = stat[1][0] - stat[0][0]
    width = corner[1] - corner[0]
    top, lip = stat[0][1], stat[1][1]
    witness = np.array([gap, -top, lip, gap + top + lip, width], "f")
    if (
        not np.isfinite(witness).all()
        or not 1.0 < gap < 43.0
        or not 2.0 < top < 16.0
        or not 0.5 < lip < 10.0
        or not 21.0 < width < 90.0
        or max(deviation) > 12.0
    ):
        raise ValueError("Held aperture is not well-constrained")
    upper = charts[0]
    keep = (abs(surfaces[0][:, 0]) < 5.0) & (surfaces[0][:, 4] > 0.5)
    y = np.median(upper["edge"][keep])
    level = np.array([*centre, y, np.median(abs(upper["edge"][keep] - y))], "f")
    if not np.isfinite(level).all() or level[4] > 0.65 or abs(level[3] - origin[1]) > 6.0:
        raise ValueError("Upper contour is inconsistent with the prepared subject")
    return charts, surfaces, witness, level, deviation


def held_errors(raw, table, charts):
    def stats(values):
        if not len(values):
            return None
        return {"median_px": float(np.median(values)), "p90_px": float(np.percentile(values, 90))}

    errors = [[], []]
    valid = [[], []]
    exposure_count = 0
    for row in decode(raw, table, False):
        exposure_count += 1
        for lower, chart in enumerate(charts):
            x = chart["x"]
            W, K = row["W"], row["K"]
            xyz = np.column_stack([x, chart["edge"], chart["depth"]])
            camera = (xyz @ W[:3, :3].T + W[:3, 3]) @ K.T
            uv = camera[:, :2] / camera[:, 2:] - row["box"] - 0.5
            face = (chart["normal"] @ W[2, :3] > 0.24) & (abs(x - chart["prior"][0]) < 14.0)
            face &= (chart["uniform"].max(0) > 0.54) & (chart["visibility"].max(0) > 3.0)
            observed = row["edges"][lower, :, 1 - lower]
            y = np.interp(uv[:, 0], np.arange(len(observed)), observed, left=np.nan, right=np.nan)
            usable = face & np.isfinite(y)
            valid[lower].append(float(usable.sum() / max(1, face.sum())))
            if usable.sum() >= 7:
                errors[lower].append(float(np.median(abs(uv[usable, 1] - y[usable]))))
    return {
        "views": exposure_count,
        "arch": [
            {"measured": len(e), "error": stats(e), "median_visible_fraction": float(np.median(v))}
            for e, v in zip(errors, valid)
        ],
    }


def write(path, **values):
    temp = path.with_suffix(".partial.npz")
    np.savez_compressed(temp, **values)
    temp.replace(path)


def run(a):
    import cv2

    cv2.setNumThreads(1)
    work = a.out.resolve() / "work"
    actor = a.actor.resolve()
    table, origin, centre, source = camera(actor, a.laugh, a.registration, work)
    binding = digest(a.registration)
    print(
        "registered supplemental study",
        int(table["train"].sum()),
        "calibration,",
        int(table["hold"].sum()),
        "withheld",
        flush=True,
    )
    charts, surfaces, witness, level, deviation = solve(a.laugh, table, origin, centre)
    if digest(a.laugh) != source or digest(a.registration) != binding:
        raise ValueError("Source changed during study")
    evidence = {"video": source, "registration": binding}
    fields = dict(upper=surfaces[0], lower=surfaces[1], **evidence)
    write(work / "study_geometry.npz", **fields)
    write(work / "study_aperture.npz", witness=witness, **evidence)
    report = dict(
        train=int(table["train"].sum()),
        hold=int(table["hold"].sum()),
        corner_error_px=deviation,
        aperture_mm=witness.tolist(),
        upper_level_mm=float(level[3]),
        upper_mad_mm=float(level[4]),
        **evidence,
    )
    if a.evaluate:
        report["withheld"] = held_errors(a.laugh, table, charts)
    (a.out / "study.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("geometric aperture", witness.round(3), "height", round(float(level[3]), 3), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for item in ("out", "actor", "laugh", "registration"):
        p.add_argument("--" + item, type=Path, required=True)
    p.add_argument("--evaluate", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
