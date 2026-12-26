# SPDX-License-Identifier: MIT
"""Full-actor optical calibration of a measured version 3 oral field on CPU."""

import cv2 as cv
import numpy as np
import torch

from gaussian_head_actor.volumetric.oral_field import field, optical
from gaussian_head_actor.volumetric.oral_field.opposed import PRIOR, OpposedField
from gaussian_head_actor.volumetric.train.capture import RegisteredCapture

from . import lining, posterior, prepare, pressure


class Probe(OpposedField):
    """One fixed pressure per measurement. Only the fitted response ships."""

    def pressure(self, finish, net, V, center, R):
        return V.new_tensor(self.level)


def render(engine, stage, cap, frame):
    i = frame["row"]
    torso = cap.torso[i] if cap.torso is not None else None
    result = stage.field(cap.e[i], cap.g[i], frame["W"], torso)
    values = [v.detach().cpu().numpy() for v in result]
    points = optical.project(*values, frame["W"], frame["K"], (0, 0), stage.A.eps)
    # The original integrator works on blocks of at most 720 by 720.
    # Preserve the complete native 720x960 portrait, including the last
    # 240 lines. Each block receives the entire sorted field.
    h, w = frame["raw"].shape[:2]
    if w != 720 or h not in (720, 960):
        raise ValueError("Unexpected oral sensor")
    result = np.empty((h, w, 3), "f")
    bg = stage.A.bg.detach().cpu().numpy()
    for top in range(0, h, 720):
        tile = result[top : top + 720]
        points[:, 1] -= top
        tile[:] = engine.integrate(points, bg, tile.shape[:2])[0]
        points[:, 1] += top
    return np.clip(result * 255.0 + 0.5, 0.0, 255.0).astype("u1")


def probes(stage, survey, engine, package, selected):
    module = Probe(stage.net, package).eval()
    handle = stage.net.enamel_finish.register_forward_hook(module)
    force = np.array([0.0, 0.55, 1.12, 1.75], "f")
    ids = selected["probes"]
    results = {}
    try:
        for frame in survey.samples(ids):
            rays, distance, length = pressure.lines(package["profile"], package["origin"], frame)

            def read(rgb, rays=rays):
                return cv.remap(rgb, rays, None, cv.INTER_LINEAR).astype("f")

            observations = [read(frame["raw"])]
            for amount in force:
                module.level = float(amount)
                observations.append(read(render(engine, stage, survey.cap, frame)))
            results[frame["row"]] = pressure.score(np.stack(observations), distance, length)
            print("Opposing arches", len(results), "of", len(ids), flush=True)
    finally:
        handle.remove()
    if not np.array_equal(np.sort(list(results)), np.sort(ids)):
        raise ValueError("Incomplete opposing arch survey")
    cost, count = zip(*(results[row] for row in ids), strict=True)
    return np.asarray(cost), np.asarray(count), force


def upper(args, layout, chart, table, height, depth, step, stamp):
    cap = RegisteredCapture.from_json(args.capture)
    survey = prepare.Survey(cap, args.footage, layout)
    data = posterior.observations(survey, chart, table, depth)
    update = posterior.reinforce(chart, posterior.margins(chart, data), data)
    stamp["posterior_rows"] = data["rows"].tolist()
    return posterior.geometry(update, layout["inc0"], step, height, depth)


@torch.no_grad()
def fit(args, layout, support, table, offsets, package, stamp):
    cap = RegisteredCapture.from_json(args.capture)
    survey = prepare.Survey(cap, args.footage, layout)
    selected = pressure.select(table, layout, cap.sequence, args.upper_hold, offsets)
    previous = field.material.shade, field.hooks.shade, field.raster.shade
    try:
        # Keep the compiler output separate from the material. A new
        # directory avoids reusing a binary supplied with an input bundle.
        cache = (args.output / "probe-build").resolve()
        cache.mkdir()
        engine = optical.Optical(cache)
        stage = field.open_stage(args.actor)
        colors, rows, pixels = lining.measure(stage.net, support, survey)
        print("Wet-rim survey", len(rows), "views", pixels, "visible samples", flush=True)
        wall = lining.layout(support, package, colors)
        package.update({"strain_" + key: v for key, v in wall.items()})
        package.update(version=3, opposed=np.asarray(PRIOR, "f"))
        cost, count, force = probes(stage, survey, engine, package, selected)
        del stage, engine
    finally:
        field.material.shade, field.hooks.shade, field.raster.shade = previous
    coef, target = pressure.fit(layout, cap.sequence, selected, cost, count, force)
    package["opposed"] = coef
    minimum = pressure.minimum_distance(layout, package)
    np.savez_compressed(
        args.output / "pressure.npz",
        **selected,
        cost=cost,
        count=count,
        force_mm=force,
        posterior_mm=target,
        coefficients=coef,
    )
    stamp.update(
        oral_version=3,
        wet_rim_rows=rows.tolist(),
        wet_rim_pixels=pixels,
        opposing_rows=selected["probes"].tolist(),
        opposing_min_center_mm=minimum,
    )
