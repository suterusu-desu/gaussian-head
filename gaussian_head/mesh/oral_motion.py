"""Refine an open lip trajectory against posed volumetric depth.

The reference geometry and viewing rays are fixed for the linearisation.
Fit a small displacement of the lip banks. An optional calibration changes
only the bind shape of the oral interior, retaining each original pose delta.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear

from .deform import digest
from .projection import Rays, interpolate, ramp
from .rig import Registration
from .rig_contact import oral_frame
from .rig_scalp import orientation_check
from .surface import Surface, normals
from .vermilion import profile, tracks


def aperture_weights(local, pair, skin):
    """Split the lip roll into upper and lower displacements in arch units."""
    width = np.linspace(-15, 15, 121)
    _, gap = profile(local, pair, width)
    extent = np.median(gap)
    opening = ramp((extent - 4) / 26)
    ids = np.flatnonzero(
        skin
        & (abs(local[:, 0]) < 34)
        & (local[:, 2] < -17)
        & (local[:, 1] > -26)
        & (local[:, 1] < 56)
    )
    x, y, z = local[ids].T
    # Near a commissure the support loop can double back in X. Sampling
    # the steep polyline there directly can invert neighboring quads.
    # A one-unit Gaussian preserves the plateau in the body of each lip.
    domain = np.linspace(-37, 37, 593)
    center, span = profile(local, pair, domain)
    height = np.interp(x, domain, gaussian_filter1d(center[:, 1], 8))
    span = np.interp(x, domain, gaussian_filter1d(span, 8))
    vertical = y - height
    lower = ramp((vertical + 4) / 8)
    roll = vertical - (lower - 0.5) * span
    falloff = (
        ramp((33 - abs(x)) / 12) * ramp((18 - abs(roll)) / 10) * ramp((-z - 18) / 15)
    )
    weights = np.zeros((len(local), 2))
    weights[ids] = np.column_stack((1 - lower, lower)) * (opening * falloff)[:, None]
    return weights, float(extent)


def design(directions, normal, support, axes):
    """Jacobian of camera depth at fixed pixels for two moving lip banks.

    Ray directions advance one camera-z unit per step. A displacement v
    shifts a local tangent plane hit by (normal . v) / (normal . ray).
    Ignore almost tangent rays before division.
    """
    incidence = -np.sum(normal * directions, axis=1)
    use = incidence > 0.35
    dual = -(normal[use] @ axes[:, [2, 1]]) / incidence[use, None]
    return use, (support[use, :, None] * dual[:, None, :]).reshape(-1, 4)


def observe_lips(path, vertices, tri, lip, weights, normal, rays, axes):
    with np.load(path, allow_pickle=False) as data:
        lip_prob = data["lip"].astype("f4")
        k, w = data["K"], data["W"]
        rows, cols = np.where(lip_prob > 0.56)
        starts = -w[:3, :3].T @ w[:3, 3]
        sensor = np.column_stack((cols + 0.5, rows + 0.5, np.ones(len(cols))))
        directions = sensor @ np.linalg.inv(k).T @ w[:3, :3]
        hit, bc, _ = rays.cast(np.broadcast_to(starts, directions.shape), directions)
        ids = tri[hit]
        strength = interpolate(lip, ids, bc)
        valid = (hit >= 0) & (strength > 0.58)
        probe = (rows[valid], cols[valid])
        target = data["depth"][probe].astype(float)
        width = data["sigma"][probe].astype(float)
        confidence = lip_prob[probe] * strength[valid] / (1 + (width / 2.3) ** 2)
    ids, bc = ids[valid], bc[valid]
    depth = interpolate(vertices, ids, bc) @ w[2, :3] + w[2, 3]
    ok, a = design(
        directions[valid],
        interpolate(normal, ids, bc),
        interpolate(weights, ids, bc),
        axes,
    )
    return a, (target - depth)[ok], confidence[ok]


def solve(samples, unit):
    """Robustly fit each lip's posterior and vertical offsets in arch units."""
    a, b, w = [np.concatenate(x) for x in zip(*samples, strict=True)]
    b = b / unit
    if (
        len(b) < 128
        or not np.isfinite(a).all()
        or not np.isfinite([b, w]).all()
        or (w < 0).any()
        or np.linalg.matrix_rank(a * w[:, None]) < 4
    ):
        raise ValueError("Insufficient supported lip samples")
    limits = np.array([1.0, 0.5, 2.1, 0.72])
    q = np.zeros(4)
    for _ in range(8):
        error = a @ q - b
        support = w / np.sqrt(1 + (error / 0.58) ** 2)
        aw = a.T * support
        # Original pose is the prior. Prefer axial adjustments, and cap
        # the change to protect the seated teeth and the moving mouth lining.
        system = aw @ a + np.diag([0.007, 0.053, 0.007, 0.053]) * support.sum()
        rhs = aw @ b
        chol = np.linalg.cholesky(system)
        q = lsq_linear(chol.T, np.linalg.solve(chol, rhs), bounds=(-limits, limits)).x
    return q, {
        "observations": len(b),
        "before_mm": float(unit * np.average(abs(b), weights=w)),
        "linear_prediction_mm": float(unit * np.average(abs(a @ q - b), weights=w)),
    }


def calibrate(source, oracle, frame, pair, center, unit, surface):
    with np.load(source / "poses" / "jaw.npz", allow_pickle=False) as data:
        v = data["vertices"]
    tri = surface.tri
    local = (frame.upright(v) - center) / unit
    weights, gap = aperture_weights(local, pair, surface.group("skin") > 0.5)
    lip = np.maximum(surface.group("lower_lip"), surface.group("upper_lip"))
    normal = normals(v, tri)
    rays = Rays(v, tri)
    obs = []
    records = []
    for view in (0, 1, 2, 9, 12):
        path = oracle / "jaw" / f"{view:03}.npz"
        data = observe_lips(
            path, v, tri, lip, weights, normal, rays, frame.upright_axes
        )
        obs.append(data)
        candidate, check = solve([data], unit)
        records.append(
            {
                "view": view,
                "sha256": digest(path),
                "per_view": candidate.tolist(),
                **check,
            }
        )
    coeff, info = solve(obs, unit)
    # Depth alone rewards lowering the lower margin, even when it
    # incorrectly reveals more incisors. Preserve the PCA vertical motion.
    applied = coeff.copy()
    applied[3] = 0
    return {
        "coefficients": applied.tolist(),
        "unconstrained_y_fit": coeff.tolist(),
        "order": ["upper_z", "upper_y", "lower_z", "lower_y"],
        "views": records,
        "gap": gap,
        **info,
    }


def open_lips(local, pair, skin, coefficients):
    weights, gap = aperture_weights(local, pair, skin)
    delta = np.zeros_like(local)
    delta[:, [2, 1]] = weights @ np.asarray(coefficients).reshape(2, 2)
    return delta, gap


def confirm_closed(oracle):
    """Require a matching expression oracle before closing a smile."""
    records = []
    for view in (0, 5, 6):
        path = oracle / "smile" / f"{view:03}.npz"
        with np.load(path, allow_pickle=False) as z:
            lip, oral, teeth = (
                int((z[k] > 0.5).sum()) for k in ("lip", "oral", "teeth")
            )
        if lip < 256 or oral + teeth > 0.005 * lip:
            raise ValueError("Insufficient evidence to seal this smile")
        records.append(
            {
                "view": view,
                "sha256": digest(path),
                "lip": lip,
                "oral": oral,
                "teeth": teeth,
            }
        )
    return records


def compressed_fold(local, pair, skin):
    """Authored shear of a supported closed smile in dental coordinates."""
    domain = np.linspace(-25, 25, 101)
    center, _ = profile(local, pair, domain)
    ids = np.flatnonzero(
        skin
        & (np.abs(local[:, 0]) < 40)
        & (local[:, 2] < -10)
        & (local[:, 1] > -25)
        & (local[:, 1] < 20)
    )
    x, y, z = local[ids].T
    dy = y - np.polyval(np.polyfit(domain, center[:, 1], 2), x)
    dz = z - np.polyval(np.polyfit(domain, center[:, 2], 2), x)
    delta = np.zeros_like(local)
    w = ramp((38 - abs(x)) / 14) * ramp((14 - abs(dy)) / 8) * ramp((13 - abs(dz)) / 7)
    u = np.maximum(0, abs(dy) - 1.75)
    squeeze = 0.88 * (dy - np.sign(dy) * (u - 0.8 * np.tanh(u / 0.8)))
    # Keep a rolled seam as the two lip margins approach. A planar pinch
    # leaves a slit visible along oblique rays through the oral cavity.
    delta[ids, 1] = w * (
        -squeeze
        - 0.60
        - 0.464 * np.tanh((dz + 0.35) / 1.6)
        - 0.26 * np.exp(-(((dz - 0.9) / 1.4) ** 2))
    )
    delta[ids, 2] = w * ramp((19 - abs(x)) / 10) * 0.5
    return delta


def prepare(
    source,
    subject,
    cage,
    oracle,
    output,
    *,
    closed_smile=False,
    calibration=None,
    fit_bind=False,
    tongue_bind_scale=1.0,
):
    from dataclasses import replace
    from shutil import copyfile

    from . import gum_visibility, oral_bind
    from .aperture import load_pose
    from .deform import recorded_mix
    from .fit_maps import split_delta
    from .surface import Refinement

    with np.load(subject, allow_pickle=False) as f:
        frame = Registration(f["R"], f["t"])
    base = Surface.load(source / "neutral.npz")
    raw = Surface.load(cage)
    if not np.array_equal(Refinement(raw).quads, base.quads):
        raise ValueError("Unknown oral topology")
    pair = tracks(raw, frame)
    center, unit = oral_frame(
        frame.upright(raw.vertices), raw.group("upper_teeth_and_gums") > 0.5
    )
    inputs = {
        str(p): digest(p)
        for p in (subject, cage, source / "neutral.npz", source / "aperture.json")
    }
    if tongue_bind_scale != 1.0 and not fit_bind:
        raise ValueError("Set tongue bind scale only when fitting a common bind")
    if calibration:
        if fit_bind:
            raise ValueError("Independent controls must reuse the fitted bind")
        copied = json.loads(calibration.read_text(encoding="utf8"))
        for p in (subject, cage):
            if copied["inputs"].get(str(p)) != inputs[str(p)]:
                raise ValueError("Oral fit belongs to another registration")
        if digest(source / "neutral.npz") != copied["neutral_sha256"]:
            raise ValueError("Neutral differs from the calibrated actor")
        fit = copied["fit"]
        inputs[str(calibration)] = digest(calibration)
    else:
        fit = calibrate(source, oracle, frame, pair, center, unit, base)
        inputs[str(source / "poses/jaw.npz")] = digest(source / "poses/jaw.npz")
        if fit_bind:
            jaw, _ = load_pose(source, "jaw")
            motion, _ = open_lips(
                (frame.upright(jaw) - center) / unit,
                pair,
                base.group("skin") > 0.5,
                fit["coefficients"],
            )
            jaw += motion @ frame.upright_axes.T * unit
            proposal = oral_bind.capture_delta(frame, center, unit, base, 1.0)
            fit["bind"] = oral_bind.calibrate(oracle, jaw, base.tri, proposal)
    support = confirm_closed(oracle) if closed_smile else []
    if output.exists():
        raise FileExistsError("Choose a fresh destination")
    for name in ("poses", "combined"):
        (output / name).mkdir(parents=True)
    bind = np.zeros_like(base.vertices)
    if "bind" in fit:
        bind = oral_bind.capture_delta(
            frame, center, unit, base, fit["bind"]["strength"]
        )
        bound = replace(base, vertices=base.vertices + bind)
        if fit_bind:
            proposal = gum_visibility.capture_delta(frame, center, unit, bound, 1.0)
            fit["gum_visibility"] = oral_bind.calibrate(
                oracle, jaw + bind, base.tri, proposal
            )
        if "gum_visibility" in fit:
            bind += gum_visibility.capture_delta(
                frame, center, unit, bound, fit["gum_visibility"]["strength"]
            )
        if fit_bind and tongue_bind_scale != 1.0:
            fit["tongue_bind_scale"] = tongue_bind_scale
        if "tongue_bind_scale" in fit:
            adjusted = oral_bind.scale_tongue(
                bind, base.group("tongue") > 0.5, fit["tongue_bind_scale"]
            )
            if fit_bind:
                study = oral_bind.calibrate(
                    oracle, jaw + bind, base.tri, adjusted - bind
                )
                # The last row is the selected contact constraint, irrespective
                # of which unconstrained depth fit scored lowest.
                fit["tongue_tradeoff"] = {**study, "applied_fraction": 1.0}
            bind = adjusted
        replace(base, vertices=base.vertices + bind).save(output / "neutral.npz")
    else:
        copyfile(source / "neutral.npz", output / "neutral.npz")
    changed_bind = np.any(bind != 0, axis=1)
    protected = base.group("skin") < 0.5
    report = {
        "fit": fit,
        "neutral_sha256": digest(source / "neutral.npz"),
        "output_neutral_sha256": digest(output / "neutral.npz"),
        "bind_moved": int(changed_bind.sum()),
        "bind_peak_mm": float(np.max(np.linalg.norm(bind, axis=1))),
        "closed_smile": support,
        "unit": unit,
        "inputs": inputs,
        "poses": {},
    }
    upstream = json.loads((source / "aperture.json").read_text(encoding="utf8"))
    skin = base.group("skin") > 0.5
    tri = base.tri
    for name, record in upstream["poses"].items():
        before, meta = load_pose(source, name)
        path = source / "poses" / (name + ".npz")
        combined = source / "combined" / path.name
        if record["sha256"] != digest(path) or record["combined_sha256"] != digest(
            combined
        ):
            raise ValueError("Stale oral inputs")
        after = before.copy()
        local = (frame.upright(before) - center) / unit
        method = "unchanged"
        if name == "smile" and closed_smile:
            delta = compressed_fold(local, pair, skin)
            method = "closed"
        elif recorded_mix(name, meta).get("jaw", 0) > 0:
            delta, gap = open_lips(local, pair, skin, fit["coefficients"])
            if gap <= 4:
                raise ValueError("Measured open trajectory requires an open mouth")
            method = "open"
        else:
            delta = np.zeros_like(local)
        active = (delta != 0).any(1)
        after[active] += delta[active] @ frame.upright_axes.T * unit
        if not np.isfinite(after).all() or np.any(active & ~skin):
            raise ValueError("Invalid oral motion")
        after[changed_bind] += bind[changed_bind]
        error = (after[protected] - (base.vertices + bind)[protected]) - (
            before[protected] - base.vertices[protected]
        )
        drift = float(np.abs(error).max())
        if not np.isfinite(drift) or drift > 1e-10:
            raise ValueError("Interior pose delta changed")
        dest = output / "poses" / path.name
        cp = output / "combined" / path.name
        if method == "unchanged" and not changed_bind.any():
            copyfile(path, dest)
            copyfile(combined, cp)
        else:
            orientation_check(before, after, tri)
            with np.load(combined, allow_pickle=False) as z:
                total = z["delta"] + (after - before)
                normal = z["normals"]
            height, tangent = split_delta(np.zeros_like(total), normal, total)
            np.savez(cp, delta=total, signed=height, tangent=tangent, normals=normal)
            np.savez(dest, vertices=after)
        change = {
            "method": method,
            "moved": int((active | changed_bind).sum()),
            "internal_motion_drift_mm": drift,
            "peak_mm": float(np.max(np.linalg.norm(after - before, axis=1))),
            "input_pose": record["sha256"],
            "input_combined": record["combined_sha256"],
        }
        report["poses"][name] = change
        record.update(sha256=digest(dest), combined_sha256=digest(cp), oral=change)
        # Independent articulation probes have a shorter receipt than a take.
        meta.setdefault("inputs", {})[str(path)] = change["input_pose"]
        meta["inputs"][str(combined)] = change["input_combined"]
        meta.update(record)
        dest.with_suffix(".json").write_text(
            json.dumps(meta, indent=2, allow_nan=False), encoding="utf8"
        )
        print(name, method, change["peak_mm"], flush=True)
    (output / "oral.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )
    upstream["inputs"][str(output / "oral.json")] = digest(output / "oral.json")
    (output / "aperture.json").write_text(
        json.dumps(upstream, indent=2, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "subject", "cage", "oracle", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--closed-smile", action="store_true")
    parser.add_argument("--fit-bind", action="store_true")
    parser.add_argument("--calibration", type=Path)
    prepare(**vars(parser.parse_args()))
