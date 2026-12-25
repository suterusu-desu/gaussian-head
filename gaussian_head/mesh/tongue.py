# SPDX-License-Identifier: MIT
"""Fit one tongue rest position against an explicit family of OpenXR controls.

A protrusion can clear the lower incisors while the same protrusion plus a
lateral gesture intersects the arch. Project the floor of the oral cavity
back to the *same vertex at rest* in each requested pose. Choose a smooth
one-sided lift of the bind. The pose basis is never attenuated or clamped.

This is a proposal and can fail. Vertical samples do not cover triangle
edges, lateral walls or tongue self-contact. Require strict cage, subdivided
and final displaced checks separately.
"""

from __future__ import annotations

import json

import numpy as np

from .provenance import digest
from .rig_contact import oral_frame

CHANNELS = (
    "jaw_drop",
    "tongue_out",
    "tongue_left",
    "tongue_right",
    "tongue_up",
    "tongue_down",
)
SWEEP = ("jaw_only", "out", "left", "right", "up", "down")


def controls(records):
    """Canonicalize explicit controls so a saved calibration can be replayed."""
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty list of tongue controls")
    table = []
    for row in records:
        if (
            not isinstance(row, dict)
            or not row
            or set(row).difference(CHANNELS)
            or any(type(v) not in (float, int) or not 0 <= v <= 1 for v in row.values())
        ):
            raise ValueError("Expected named jaw or tongue controls in [0,1]")
        table.append([row.get(k, 0.0) for k in CHANNELS])
    return np.asarray(table, dtype=float)


def sweep_sources(folder, rest):
    """Read six bound probes. Each reuses its actual jaw weight for wrinkles."""
    manifest = folder / "tongue.json"
    data = json.loads(manifest.read_text(encoding="utf8"))
    if not isinstance(data, dict) or set(data) != set(SWEEP):
        raise ValueError("Incomplete tongue sweep")
    table = controls([data[name]["controls"] for name in SWEEP])
    jaw, protrusion, amount = table[0, 0], table[1, 1], table[2, 2]
    expected = np.zeros_like(table)
    expected[:, 0] = jaw
    expected[1:, 1] = protrusion
    expected[2:, 2:] = np.eye(4) * amount
    if min(jaw, protrusion, amount) <= 0 or not np.array_equal(table, expected):
        raise ValueError("Inconsistent tongue sweep")
    identity = digest(rest)
    probes = {}
    for name in SWEEP:
        path = folder / (name + ".npz")
        row = data[name]
        if row["rest_sha256"] != identity or row["sha256"] != digest(path):
            raise ValueError(f"Stale tongue probe {name}")
        probes["steer_" + name] = (path, float(jaw), manifest)
    return probes


def incisor_midpoint(positions, upper, lower):
    """Height between the central incisors in upright dental coordinates."""
    central = np.abs(positions[:, 0]) < 9
    roof = positions[upper & central, 1]
    floor = positions[lower & central, 1]
    if not len(roof) or not len(floor):
        raise ValueError("Missing central dental support")
    high = np.quantile(roof, 0.99)
    low = np.quantile(floor, 0.01)
    if not high < low:
        raise ValueError("No opening between central arches")
    return float((high + low) * 0.5)


def interval(points, triangles, tongue, seed):
    """Bounds on a common vertical translation, +Y downward in arch units."""
    from .projection import Rays

    active = tongue[triangles]
    if not tongue.any() or np.any(active.any(1) != active.all(1)):
        raise ValueError("Expected a separate tongue component")
    rays = Rays(points, triangles[~active.any(1)])
    tongue_points = points[tongue]
    origin = tongue_points.copy()
    origin[:, 1] = seed
    result = []
    for sign in (-1, 1):
        direction = np.zeros_like(origin)
        direction[:, 1] = sign
        hit, _, distance = rays.cast(origin, direction)
        available = seed + sign * distance - tongue_points[:, 1]
        result.append(np.where(hit >= 0, available, sign * np.inf))
    return np.asarray(result)


def lift(average, limits):
    """Minimum requested lift followed by constrained one-ring diffusion."""
    limits = np.asarray(limits, dtype=float)
    if (
        limits.ndim != 3
        or not len(limits)
        or limits.shape[1] != 2
        or average.shape != (limits.shape[2],) * 2
        or np.isnan(limits).any()
    ):
        raise ValueError("Invalid tongue motion intervals")
    ceiling = limits[:, 0].max(0)
    floor = limits[:, 1].min(0)
    # Stay within the observed aperture and leave a small chord allowance
    # under the mobile tip. This proposal can lift the tongue only.
    lower = ceiling + 0.10
    goal = np.minimum(floor - 0.80, 0)
    if np.any(lower > goal):
        raise ValueError("No common vertical clearance for these tongue controls")
    y = goal.copy()
    for _ in range(54):
        y = np.clip(0.985 * (average @ y) + 0.015 * goal, lower, goal)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite tongue lift")
    return y


def calibrate(rig, table):
    """Refine a jaw-calibrated bind. Keep the preceding fit on any failure."""
    if (
        table.ndim != 2
        or not len(table)
        or table.shape[1] != len(CHANNELS)
        or not ((table >= 0) & (table <= 1)).all()
    ):
        raise ValueError("Invalid tongue calibration table")
    fit = rig.contact
    g = fit.groups
    upper, lower, tongue = (
        g[k] for k in ("upper_teeth_and_gums", "lower_teeth_and_gums", "tongue")
    )
    center, size = oral_frame(fit.rest, upper)
    average = fit.average[tongue][:, tongue]
    samples, limits = [], []
    for row in table:
        pca = rig.control(dict(zip(CHANNELS, row, strict=True)))
        raw, _ = rig.registered_pose(pca, np.zeros((4, 3), np.float32))
        points = rig.registration.upright(raw)
        jaw = float(row[0])
        samples.append((points, jaw))
        posed = points.copy()
        fit._oral(posed, jaw, 0)
        local = (posed - center) / size
        seed = incisor_midpoint(local, upper, lower)
        limits.append(interval(local, fit.triangles, tongue, seed))
    delta = lift(average, limits) * size
    prior = fit.oral_delta
    candidate = prior.copy()
    candidate[tongue, 1] += delta
    fit.oral_delta = candidate
    try:
        for points, jaw in samples:
            fit.solve(points, blink=0, jaw=jaw, smile=0)
    except Exception:
        fit.oral_delta = prior
        raise
    return delta
