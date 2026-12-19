# SPDX-License-Identifier: MIT
"""Paired pre-encoding source metrics on every reserved dynamic and held observation."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .photo import Data, exposure, load, optical
from .runtime import metric_features, signature
from .sources import digest


def read(data, path):
    z = load(path)
    if int(z["version"]) != 1:
        raise ValueError("Unsupported package")
    layout = data.layout
    active = z["mask"]
    if active.shape != layout["use"].shape or np.any(active & ~layout["use"]):
        raise ValueError("Invalid active set")
    selected = active[layout["use"]]
    if signature(layout["coord"][selected], layout["tag"][selected].astype("i")) != str(z["cloud"]):
        raise ValueError("Mismatched calibrated field")
    return z, selected


def support(data, component, row):
    if component is None or "crown" not in component[0]:
        return row
    from .gate import gate_row

    z, selected = component
    if not np.all(selected):
        raise ValueError("The visibility operator requires the whole fitted oral region")
    return gate_row(
        row,
        data.layout,
        z["crown"],
        selected,
        z["occlusion"],
        z["profile"],
        z["gate"],
        z.get("coverage"),
        z.get("rim"),
        z.get("tissue"),
        z.get("contact"),
    )


def apply(data, component, row):
    z, selected = component
    D = np.zeros((len(data.tag), 10), "f")
    frame = torch.from_numpy(row["metric"])
    origins = torch.from_numpy(data.layout["inc0"])
    signal = metric_features(frame, origins).numpy()
    intensity = 0.21 * z["gain"] * np.tanh((z["light"] @ signal) / 0.21)
    # The underlying transform applies the same aperture gate to all soft terms.
    intensity *= np.where(data.soft[selected], 1.0, exposure(row["metric"]))
    D[selected] = z["delta"]
    D[selected, 5:8] += intensity[:, None]
    return D


def white(img):
    r, g, b = np.moveaxis(img, 2, 0)
    return (r > 0.50) & (g > 0.447) & (b > 0.35) & (r - g < 0.155) & (g - b < 0.145) & (g - b > -0.075)


def metrics(row, img, parts, baseline):
    target = row["goal"]
    active = row["mask"] > 0.24
    enamel = white(target)
    H = len(target)
    y = np.arange(H)[:, None] / H
    high = (y < 0.55) & active & enamel
    low = (y > 0.55) & active & enamel & (baseline[:, :, 1, 0] < 0.2)
    line = cv2.morphologyEx(enamel.astype("u1"), cv2.MORPH_GRADIENT, np.ones((3, 3), "u1")).astype(bool)
    edge = active & line

    def derivative(im, axis):
        return cv2.Sobel(im.astype("f"), cv2.CV_32F, 1 - axis, axis, ksize=3, scale=0.25)

    def delta(a):
        return 255.0 * np.mean(np.abs(a), axis=2)

    def avg(x, m):
        return float(np.mean(x[m])) if np.count_nonzero(m) > 12 else None

    pixel = delta(img - target)
    gy0, gy = derivative(target, 1), derivative(img, 1)
    gx0, gx = derivative(target, 0), derivative(img, 0)
    return {
        "box": float(pixel.mean()),
        "inside": avg(pixel, active),
        "edge": avg(pixel, edge),
        "high": avg(pixel, high),
        "low": avg(pixel, low),
        "bias_high": avg((img - target)[:, :, 1] * 255.0, high),
        "dose_upper": avg(parts[:, :, 1, 0], high),
        "dose_lower": avg(parts[:, :, 0, 0], low),
        "gradient": avg(delta(gy - gy0), edge),
        "horizontal": avg(delta(gx - gx0), edge),
        "energy": avg(delta(gy), edge),
        "source_energy": avg(delta(gy0), edge),
        "n_low": int(low.sum()),
        "n_high": int(high.sum()),
    }


def compare(data, packages, name):
    if not data.evaluation:
        raise ValueError("Source assessment requires the reserved split")
    models = [(p.stem, read(data, p)) for p in packages]
    with (data.cache / "observations.csv").open() as f:
        indices = {int(r["slot"]): r for r in csv.DictReader(f)}
    paths = data.out / name
    paths.mkdir(exist_ok=True)
    records = []
    candidates = {}
    for j in range(data.count):
        original = indices[j]
        if int(original["reserved"]) != 1:
            raise AssertionError("Unexpected training data")
        slot = int(original["row"])
        group = int(original["take"])
        row = data.row(j)
        panels = [row["goal"]]
        for label, model in [("release", None), *models]:
            posed = support(data, model, row)
            D = np.zeros((len(data.tag), 10), "f") if model is None else apply(data, model, posed)
            image, mix, *_ = optical(data, posed, D, False, True)
            if model is None:
                baseline = mix
            panels.append(image)
            info = metrics(row, image, mix, baseline)
            records.append(dict(row=slot, take=group, model=label, **info))
        panels = np.rint(np.clip(np.hstack(panels) * 255.0, 0.0, 255.0)).astype("u1")
        if records[-1]["inside"] is not None:
            value = records[-1]["inside"] - records[-1 - len(models)]["inside"]
            candidates.setdefault(group, []).append((value, slot, panels))
    with (paths / "paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    report = {"views": data.count, "packages": {p.stem: digest(p) for p in packages}, "groups": {}}
    for group in [0, *sorted(candidates.keys())]:
        selected = [r for r in records if group == 0 or r["take"] == group]
        values = {}
        for label in ["release", *[p.stem for p in packages]]:
            subset = [r for r in selected if r["model"] == label]
            vals = {"count": len(subset)}
            for key in list(subset[0])[3:]:
                a = [r[key] for r in subset if r[key] is not None]
                if a:
                    vals[key] = round(float(np.mean(a)), 6)
                    vals[key + "_rows"] = len(a)
            values[label] = vals
            print(
                "take",
                group,
                label,
                "n",
                len(subset),
                "inside/edge/gradient/lower mass",
                [
                    round(vals[k], 4) if k in vals else None
                    for k in ("inside", "edge", "gradient", "dose_lower")
                ],
                flush=True,
            )
        report["groups"][str(group)] = values
        if group:
            ranked = sorted(candidates[group], key=lambda q: q[0])
            if not ranked:
                continue
            pictures = []
            for delta, slot, panel in (ranked[0], ranked[len(ranked) // 2], ranked[-1]):
                width = 320 * (2 + len(models))
                target = cv2.resize(
                    panel, (width, round(width * len(panel) / panel.shape[1])), interpolation=cv2.INTER_CUBIC
                )
                cv2.putText(
                    target,
                    f"row {slot}, mean error change {delta:+.2f}",
                    (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (225, 255, 240),
                    1,
                    cv2.LINE_AA,
                )
                pictures.append(target)
            cv2.imwrite(str(paths / f"take{group}-best-median-worst.png"), np.vstack(pictures)[..., ::-1])
    (paths / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--name", default="check")
    parser.add_argument("packages", nargs="+", type=Path)
    args = parser.parse_args()
    if not args.name.isidentifier():
        raise ValueError("Invalid diagnostics directory name")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    compare(Data(args.out, evaluate=True), args.packages, args.name)
