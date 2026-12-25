# SPDX-License-Identifier: MIT
"""Sample the projected margin curves after the final displacement and pose."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .rig import TAKES, Registration
from .rig_contact import cycle, graph, rings
from .surface import Refinement, Surface


def interpolate_y(vertices, ids, x):
    points = vertices[ids]
    order = np.argsort(points[:, 0])
    return np.interp(x, points[order, 0], points[order, 1])


def span(values):
    return dict(
        zip(
            ("min", "median", "max"),
            np.percentile(values, [0, 50, 100]).tolist(),
            strict=True,
        )
    )


def diagnose(subject, cage, directory, scalp):
    """Sample L2 at retained cage indices. Gaps are projected, not 3D clearances."""
    with np.load(subject, allow_pickle=False) as fit:
        registration = Registration(fit["R"], fit["t"])
    source = Surface.load(cage)
    refined = Surface.load(directory / "neutral.npz")
    if not np.array_equal(refined.quads, Refinement(source).quads):
        raise ValueError("Unknown correspondence to the cage")
    with np.load(scalp, allow_pickle=False) as roots:
        ids = roots["triangles"]
        if (
            ids.dtype.kind not in "iu"
            or not len(ids)
            or ids.min() < 0
            or ids.max() >= 2 * len(refined.quads)
        ):
            raise ValueError("Invalid scalp triangle set")
        eligible = np.unique(refined.tri[ids])

    def read(name):
        with np.load(directory / "poses" / f"{name}.npz", allow_pickle=False) as pose:
            return registration.upright(pose["vertices"])

    neutral = read("neutral")
    rest = registration.upright(source.vertices)
    groups = dict(zip(source.group_names, source.groups > 0.5, strict=True))
    edges = graph(source.quads, len(rest))
    sock = groups["mouth_sock"]
    start = cycle(edges, rest, (edges @ sock > 0) & ~sock)
    lip = groups["upper_lip"] | groups["lower_lip"]
    lip[start] = False
    rows = [start, *rings(edges, start, lip, 4)]
    xs = np.linspace(-17, 17, 101)
    report = {
        "frame": "upright GNM, +Y down, -Z anterior, mm",
        "measurement": "Frontal orthographic L2 samples at retained cage indices. Eye rim without 0.5 mm canthus ends. Mouth envelope across 5 rows, 34 mm centrally.",
        "scalp_vertices": len(eligible),
        "poses": {},
    }
    for pose in TAKES:
        points = read(pose.name)
        region = {}
        for side in ("left", "right"):
            ring = cycle(edges, rest, groups["eyelid_shrinkwrap"] & groups[side])
            split = np.argmin(rest[ring, 0])
            lower = ring[: split + 1]
            upper = np.r_[ring[split:], ring[:1]]
            margin = [
                j
                for i in upper[1:-1]
                for j in edges[i].indices
                if not groups["eye_sockets"][j]
            ]
            x = np.linspace(
                points[upper, 0].min() + 0.5, points[upper, 0].max() - 0.5, 101
            )
            region[side] = {
                "projected_gap_mm": span(
                    interpolate_y(points, lower, x) - interpolate_y(points, upper, x)
                ),
                "upper_support_anterior_extremum_change_mm": float(
                    neutral[margin, 2].min() - points[margin, 2].min()
                ),
                "upper_support_anterior_vertex_travel_mm": span(
                    neutral[margin, 2] - points[margin, 2]
                ),
            }
        lips = {}
        for name in ("upper_lip", "lower_lip"):
            lips[name] = np.stack(
                [interpolate_y(points, row[groups[name][row]], xs) for row in rows]
            )
        lower_arch = groups["lower_teeth_and_gums"]
        region["lip_projected_gap_mm"] = span(
            lips["lower_lip"].min(0) - lips["upper_lip"].max(0)
        )
        region["arch_drop_mm"] = float(
            (
                points[: len(rest)][lower_arch, 1] - neutral[: len(rest)][lower_arch, 1]
            ).mean()
        )
        region["scalp_motion_mm"] = span(
            np.linalg.norm(points[eligible] - neutral[eligible], axis=1)
        )
        report["poses"][pose.name] = region
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("subject", "cage", "directory", "scalp", "report"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    values = diagnose(args.subject, args.cage, args.directory, args.scalp)
    args.report.write_text(json.dumps(values, indent=2), encoding="utf-8")
    if any(
        values["poses"][t.name]["scalp_motion_mm"]["max"] > 0.05
        for t in TAKES
        if t.blink
    ):
        raise SystemExit("Cranial scalp exceeds blink tolerance")
