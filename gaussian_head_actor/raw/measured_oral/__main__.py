# SPDX-License-Identifier: MIT
"""Calibrate an always-anchored oral field on CPU from complete registered footage.

Run in a separate process. The two angular holds must be distinct rigid GNM
poses, one exposing the upper arch and one exposing the lower. A full sweep
of moving training poses determines joint offsets and irradiance. No reserved
view enters the fit. A fresh actor references the fitted material only.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from gaussian_head_actor.raw.pipeline import _write
from gaussian_head_actor.volumetric import AssetContext
from gaussian_head_actor.volumetric.oral_field import sources
from gaussian_head_actor.volumetric.oral_field.runtime import signature
from gaussian_head_actor.volumetric.oral_field.sources import smooth

from . import carrier, clearance, exposure, opposed, prepare


def offsets(measured):
    """Equal-take consensus in the upper and lower rigid frames."""
    result = []
    for lower, prefix in enumerate(("up_", "lo_")):
        use = (
            (measured[prefix + "n"] >= 80)
            & (measured[prefix + "count"] >= 40)
            & (measured[prefix + "spread"] < 1.6)
        )
        if lower:
            use &= (measured["lip"] > 1.5) & (measured["gap"] >= 13.0)
        else:
            use &= (measured["width"] > 30.0) & (measured["top"] < -3.0)
        estimates = []
        for number in np.unique(measured["group"]):
            good = use & (measured["group"] == number)
            if good.sum() >= 8:
                estimates.append(float(np.median(measured[prefix + "delta"][good])))
        if len(estimates) < 3:
            raise ValueError("Not enough independently registered incisal margins")
        estimate = np.median(estimates)
        # Winsorise per-take projections one half-millimetre either side of
        # their median. A long repeated aperture cannot outvote a whole orbit.
        result.append(float(estimate + np.mean(np.clip(estimates - estimate, -0.50, 0.50))))
    if max(abs(v) for v in result) > 3.0:
        raise ValueError("Disagreement between stereo and registered occlusal margins")
    return result


def pressure(measured, upper_hold, shade):
    anchor = measured["kind"] == upper_hold
    open_rows = (
        (measured["kind"] == 0)
        & (measured["up_count"] > 45)
        & (measured["lo_count"] > 45)
        & (measured["up_spread"] < 1.5)
        & (measured["lo_spread"] < 1.5)
        & (measured["up_n"] > 80)
        & (measured["lo_n"] > 80)
    )
    if anchor.sum() < 6 or open_rows.sum() < 25:
        raise ValueError("Insufficient jointly observed pressure states")
    close = np.median(measured["inc"][anchor])
    median = np.median(measured["gap"][anchor])
    clear = np.percentile(measured["inc"][open_rows], 70)
    width = np.median(measured["gap"][open_rows])
    if clear - close < 0.8 or width - median < 1.0:
        raise ValueError("The calibration lacks a resolved change of contact")
    wet = shade["wet_rgb"][shade["wet_weight"] > 0.65, 1]
    if not len(wet):
        raise ValueError("Insufficient reliable wet tissue")
    ceiling = np.percentile(wet, 95.0)
    return np.asarray([close, clear, median, width, ceiling], "f")


def assemble(args):
    root = args.output
    stamp = json.loads((root / "evidence.json").read_text())
    for key, path in (("actor", args.actor), ("capture", args.capture), ("raw", args.footage)):
        if stamp[key] != sources.digest(path):
            raise ValueError("Changed " + key)
    layout = prepare.data(root / "geometry.npz")
    supports = prepare.data(root / "support.npz")
    survey = np.genfromtxt(root / "measurements.csv", delimiter=",", names=True)
    if (
        not np.array_equal(layout["train"], stamp["train"])
        or not np.isin(survey["row"], layout["train"]).all()
    ):
        raise ValueError("Unverified survey split")
    registration = offsets(survey)
    print("Joint offsets", registration, flush=True)
    origin = layout["inc0"]
    use = layout["use"]
    space = layout["coord"]
    tag = layout["tag"]
    with_pressure = getattr(args, "opposed", False)
    if not np.array_equal(space, supports["base"][use]) or not np.array_equal(tag, supports["part"][use]):
        raise ValueError("Registration changed")
    dose = supports["dose"][use]
    n = len(tag)
    template = np.zeros((n, 16), "f")
    for arch, (name, step, depth) in enumerate((("upper", 0.365, 0.64), ("lower", 0.265, -0.51))):
        chart = prepare.data(root / (name + ".npz"))
        if not np.isin(chart["rows"], layout["train"]).all() or len(chart["rows"]) != len(
            np.unique(chart["rows"])
        ):
            raise ValueError("Unverified stereo observations")
        if arch == 0:
            chart = clearance.refine(args, layout, chart, survey, registration[arch], depth)
        if arch == 0 and with_pressure:
            sites = opposed.upper(args, layout, chart, survey, registration[arch], depth, step, stamp)
        else:
            sites = carrier.geometry(
                carrier.resample(chart, step), origin, bool(arch), registration[arch], depth
            )
        selected, matched = carrier.slots(layout, dose, 9 + arch, sites)
        template[selected] = matched
    # Use the dense survey to protect high-use native support and preserve
    # those same IDs across every pose and view.
    prior = smooth((dose * exposure.enamel(supports["rgb"][use]) / (dose + 0.18) - 0.015) / 0.40)
    profile = carrier.envelope(template, tag, origin)
    rigid = {
        "version": 2,
        "origin": origin,
        "mask": use,
        "cloud": signature(space, tag),
        "crown": template,
        "occlusion": prior.astype("f"),
        "profile": profile,
    }
    wet = AssetContext.from_json(args.actor).resolve_calibration("oral_calibration")
    if stamp["wet"] != sources.digest(wet):
        raise ValueError("Mucosal samples changed")
    shade = prepare.data(root / "illumination.npz")
    shade.update(carrier.wet_samples(layout, prepare.data(wet)))
    shade["bounce"] = pressure(survey, stamp["holds"][0], shade)
    wall = carrier.wall_layout(
        supports["F"],
        supports["V0"],
        supports["part"],
        supports["b"],
        supports["dose"][supports["part"] == 8],
        supports["rgb"],
    )
    wall["layout"] = signature(supports["base"], supports["part"])
    combined = dict(rigid, **shade, **{"lining_" + k: v for k, v in wall.items()})
    if with_pressure:
        opposed.fit(args, layout, supports, survey, registration, combined, stamp)
    field = root / "rigid.npz"
    np.savez_compressed(field, **combined)
    ctx = AssetContext.from_json(args.actor)
    if stamp["checkpoint"] != sources.digest(ctx.checkpoint) or stamp["actions"] != sources.digest(
        ctx.actions
    ):
        raise ValueError("Actor changed during oral registration")
    stamp.update(
        material=sources.digest(field),
        offset_mm=registration,
        exposed_rows=len(survey),
        lining_sites=len(wall["index"]),
        crown_sites=int((template[:, 12] > 0).sum()),
    )
    _write(root / "fit.json", stamp)
    dst = replace(ctx, calibration=dict(ctx.calibration, oral_field=field.resolve()))
    _write(root / "actor.json", asdict(dst))
    return root / "actor.json"


def calibrate(args):
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        raise ValueError("Choose a fresh output directory")
    spec = json.loads(args.actor.read_text(encoding="utf-8-sig"))
    if "asset_hashes" in spec or "oral_field" in (spec.get("calibration") or {}):
        raise ValueError("Use the trained actor before oral fitting and packaging")
    prepare.build(args)
    exposure.collect(args)
    exposure.fit(args.output)
    return assemble(args)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor", type=Path, required=True, help="Trained actor without an oral_field")
    p.add_argument("--capture", type=Path, required=True, help="Registered capture.json with GNM track")
    p.add_argument("--footage", type=Path, required=True, help="Registered full-head raw.json")
    p.add_argument(
        "--dense", type=Path, required=True, help="Dense training directory including visibility.pt"
    )
    p.add_argument(
        "--out", dest="output", type=Path, required=True, help="Fresh external output directory"
    )
    p.add_argument("--upper-hold", type=int, default=2, help="1-based held_raw index of the held smile")
    p.add_argument(
        "--opposed",
        action="store_true",
        help="Fit posterior support, wet-rim strain and opposing arch clearance with CPU C++17 probes",
    )
    p.add_argument(
        "--lower-hold", type=int, default=3, help="1-based held_raw index of the held open vowel"
    )
    return p


if __name__ == "__main__":
    print(calibrate(parser().parse_args()))
