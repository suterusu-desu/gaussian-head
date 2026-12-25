# SPDX-License-Identifier: MIT
"""Numerical motion transfer controls using a local GNM library and calibrated rig."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .provenance import digest
from .rig import TAKES, HeadRig, Registration, saved_bind
from .rig_contact import ContactFit
from .surface import EYE_MARKERS, cornea_axis
from .tongue import SWEEP


def transfer(raw, actual):
    if (
        raw.shape != actual.shape
        or not len(raw)
        or not np.isfinite(raw).all()
        or not np.isfinite(actual).all()
    ):
        raise ValueError("Incompatible pose deltas")
    error = np.linalg.norm(raw - actual, axis=1)
    return {
        "raw_mean_mm": raw.mean(0).tolist(),
        "fitted_mean_mm": actual.mean(0).tolist(),
        "raw_peak_mm": float(np.linalg.norm(raw, axis=1).max()),
        "fitted_peak_mm": float(np.linalg.norm(actual, axis=1).max()),
        "error_mm_rms": float(np.sqrt((error**2).mean())),
        "error_mm_p95": float(np.percentile(error, 95)),
        "error_mm_max": float(error.max()),
    }


def covariance(raw_a, raw_b, fitted_a, fitted_b):
    """Recover the relative rigid transform from raw markers, not fitted outputs."""
    origin = raw_a.mean(0)
    target = raw_b.mean(0)
    u, _, vt = np.linalg.svd((raw_a - origin).T @ (raw_b - target))
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        raise ValueError("Expected proper rotation")
    predicted = (fitted_a - origin) @ rotation + target
    return {
        "degrees": float(np.rad2deg(Rotation.from_matrix(rotation).magnitude())),
        "max_error_mm": float(np.linalg.norm(predicted - fitted_b, axis=1).max()),
        "raw_fit_error_mm": float(
            np.linalg.norm((raw_a - origin) @ rotation + target - raw_b, axis=1).max()
        ),
    }


def combined_blinks(rig, save, rotations):
    """Hold both lids closed and vary non-jaw, non-smile OpenXR controls."""
    blink = {"eyes_closed_l": 1.0, "eyes_closed_r": 1.0}
    tests = {
        "baseline": ({}, ()),
        "pucker": (
            {"lip_pucker_l": 0.5, "lip_pucker_r": 0.5},
            ("upper_lip", "lower_lip"),
        ),
        "sideways": ({"jaw_sideways_left": 0.5}, ("lower_lip", "lower_teeth_and_gums")),
        "puff": (
            {"cheek_puff_l": 0.7, "cheek_puff_r": 0.7},
            ("left_cheek_region", "right_cheek_region"),
        ),
    }
    result = {}
    for name, (expression, groups) in tests.items():
        pca = rig.control({**blink, **expression})
        raw = rig.registration.upright(rig.pose(pca, rotations))
        # Apply the same contact policy to both members of each pair. Do
        # not subtract an isolated or artificially sealed control.
        fitted, _ = rig.contact.solve(raw, blink=1, jaw=0, smile=0)
        save("mixed_" + name, fitted, pca, rotations, rig.registration)
        if not groups:
            rest, base = raw, fitted
            continue
        result[name] = {}
        for group in groups:
            ids = rig.surface.group(group) > 0.5
            metric = transfer(raw[ids] - rest[ids], fitted[ids] - base[ids])
            if (
                metric["raw_peak_mm"] < 0.30
                or metric["fitted_peak_mm"] < 0.50 * metric["raw_peak_mm"]
            ):
                raise ValueError(f"Combined blink lost {name} motion on {group}")
            result[name][group] = metric
    return result


def calibrated_rig(actor, mapper, poses):
    with np.load(poses / "rest.npz", allow_pickle=False) as rest:
        convention = saved_bind(rest)
    rig = HeadRig(
        json.loads(actor.read_text(encoding="utf-8")), mapper, joint_bind=convention
    )
    rig.restore_contact(poses / "rest.npz")
    return rig


def gaze_error(base, turned, expected):
    """Independent estimate from corresponding eye vertices, including twist.

    Remove the unknown pivot with centering. A constant or reversed gaze
    fails even if the pupil and outer shell agree perfectly with each other.
    """
    a = base - base.mean(0)
    b = turned - turned.mean(0)
    u, singular, vt = np.linalg.svd(a.T @ b)
    measured = (u @ vt).T
    if singular[-1] <= 0 or np.linalg.det(measured) < 0:
        raise ValueError("Invalid eye registration")
    delta = Rotation.from_matrix(measured).inv() * expected
    angle = float(np.rad2deg(delta.magnitude()))
    residual = float(np.linalg.norm(expected.apply(a) - b, axis=1).max())
    if not (angle < 0.001 and residual < 0.0001):
        raise ValueError(f"Eye misses requested gaze by {angle} degrees, {residual} mm")
    return {"rotation_error_deg": angle, "point_error_mm": residual}


def gaze_sweep(actor, mapper, poses, directory):
    """Exercise non-axial gaze, roll, unequal eyes and asynchronous eyelids."""
    rig = calibrated_rig(actor, mapper, poses)
    frame = rig.registration
    directory.mkdir(exist_ok=True, parents=True)
    cases = [
        ("diagonal", (-15, -15, 0), (-15, -15, 0), 1, 1),
        ("superior", (-20, 0, 0), (-20, 0, 0), 1, 1),
        ("diagonal75", (-20, -15, 0), (-20, -15, 0), 0.75, 0.75),
        ("pitch90", (-20, -15, 0), (-20, 0, 0), 0.90, 0.90),
        ("unequal", (-12, 0, 0), (12, 0, 0), 1, 0),
        ("lateral", (0, 22, 0), (0, 20, 0), 0.5, 0.75),
        ("roll", (10, 10, 6), (-5, 5, -6), 0.6, 0.8),
        ("inferior", (20, 0, 0), (20, 0, 0), 0, 0),
    ]
    records = {}
    for name, left, right, bl, br in cases:
        turns = np.zeros((4, 3), "f4")
        for key, angles in (("left_eye", left), ("right_eye", right)):
            turns[rig.model.joint_names.index(key)] = np.deg2rad(angles)
        pca = rig.control({"eyes_closed_l": bl, "eyes_closed_r": br})
        reference = frame.upright(rig.pose(pca, np.zeros_like(turns)))
        # World to upright is the fixed GNM axis change. Registration
        # rotation and translation have already been removed by upright().
        axes = rig.model.bone_aligned_to_world_aligned_rotations(turns)
        axes = axes * [1, -1, -1]
        raw = frame.upright(rig.pose(pca, turns))
        fitted, _ = rig.contact.solve(
            raw,
            blink=(bl, br),
            jaw=0,
            smile=0,
            isolate_blink=bool(bl or br),
            seal_lips=True,
        )
        result = {}
        for side, markers in EYE_MARKERS.items():
            ids = list(markers)
            axis = cornea_axis(raw[ids])
            moved = cornea_axis(fitted[ids])
            joint = rig.model.joint_names.index(side + "_eye")
            expected = Rotation.from_rotvec(axes[joint])
            target = expected.apply(cornea_axis(reference[ids]))
            pole_error = float(np.linalg.norm(axis - target))
            if not pole_error < 1e-5:
                raise ValueError(f"Wrong optical axis on {side} {name}")
            checks = {}
            for part in ("eye_interiors", "eye_exteriors"):
                region = rig.contact.groups[side] & rig.contact.groups[part]
                checks[part] = gaze_error(reference[region], raw[region], expected)
            mask = rig.contact.groups[side] & rig.contact.groups["eye_exteriors"]
            a = raw[mask] - raw[mask].mean(0)
            b = fitted[mask] - fitted[mask].mean(0)
            scale = float((a * b).sum() / (a * a).sum())
            error = float(np.linalg.norm(a * scale - b, axis=1).max())
            drift = float(np.linalg.norm(axis - moved))
            if not (scale >= 1 - 1e-10 and error < 1e-6 and drift < 1e-8):
                raise ValueError(f"Posed cornea changed shape on {name}")
            result[side] = {
                "axis": axis.tolist(),
                "axis_error": drift,
                "target_axis_error": pole_error,
                "joints": checks,
                "scale": scale,
                "shape_error_mm": error,
            }
        rig.save(
            directory / f"{name}.npz",
            frame.from_upright(fitted),
            pca=pca,
            rotations=turns,
            blink=np.array([bl, br]),
        )
        records[name] = result
    (directory / "markers.json").write_text(
        json.dumps(records, indent=2, allow_nan=False), encoding="utf8"
    )


def tongue_sweep(actor, mapper, poses, directory, *, jaw, out, amount):
    """Hold jaw and asymmetric gaze constant during protrusion and steering."""
    rig = calibrated_rig(actor, mapper, poses)
    directory.mkdir(exist_ok=True, parents=True)
    frame = rig.registration
    if not all(0 < value <= 1 for value in (jaw, out, amount)):
        raise ValueError("Expected positive jaw, protrusion and steering weights")
    turns = np.zeros((4, 3), "f4")
    for key, angles in (("left_eye", (-11, 13, 5)), ("right_eye", (-7, 9, -4))):
        turns[rig.model.joint_names.index(key)] = np.deg2rad(angles)
    axes = rig.model.bone_aligned_to_world_aligned_rotations(turns) * [1, -1, -1]
    reference, _ = rig.registered_pose(rig.control({}), np.zeros_like(turns))
    upright = frame.upright(reference)
    neutral, _ = rig.contact.solve(upright, blink=0, jaw=0, smile=0, seal_lips=True)
    snapshots = {}
    reports = {}
    identity = digest(poses / "rest.npz")
    for name in SWEEP:
        vector = {"jaw_drop": jaw}
        if name != "jaw_only":
            vector["tongue_out"] = out
        if name not in ("jaw_only", "out"):
            vector["tongue_" + name] = amount
        pca = rig.control(vector)
        raw, _ = rig.registered_pose(pca, turns)
        raw = frame.upright(raw)
        fitted, _ = rig.contact.solve(raw, blink=0, jaw=jaw, smile=0)
        snapshots[name] = (raw, fitted)
        base = "out" if name not in ("jaw_only", "out") else "jaw_only"
        source, target = snapshots[base]
        result = {"controls": vector, "relative_to": base}
        for part in (
            "upper_teeth_and_gums",
            "lower_teeth_and_gums",
            "tongue",
            "tongue_tip",
        ):
            ids = rig.contact.groups[part]
            record = transfer((raw - source)[ids], (fitted - target)[ids])
            if record["error_mm_max"] > 1e-6:
                raise ValueError(f"Changed oral motion on {name} {part}")
            result[part] = record
        if name != base and result["tongue_tip"]["raw_peak_mm"] < 1e-6:
            raise ValueError(f"Static tongue on {name}")
        for side in EYE_MARKERS:
            expected = Rotation.from_rotvec(
                axes[rig.model.joint_names.index(side + "_eye")]
            )
            mask = rig.contact.groups[side] & rig.contact.groups["eye_exteriors"]
            result[side] = gaze_error(neutral[mask], fitted[mask], expected)
        rig.save(
            directory / f"{name}.npz",
            frame.from_upright(fitted),
            pca=pca,
            rotations=turns,
            openxr_estimate=rig.reverse(pca, turns),
        )
        result["rest_sha256"] = identity
        result["sha256"] = digest(directory / f"{name}.npz")
        reports[name] = result
    (directory / "tongue.json").write_text(
        json.dumps(reports, indent=2, allow_nan=False), encoding="utf8"
    )


def build(actor, mapper, poses, directory):
    rig = calibrated_rig(actor, mapper, poses)
    directory.mkdir(exist_ok=True, parents=True)
    base = rig.surface
    frame = rig.registration
    rest = frame.upright(base.vertices)

    def mask(name):
        return base.group(name) > 0.5

    def read(name):
        with np.load(poses / (name + ".npz"), allow_pickle=False) as data:
            return frame.upright(data["vertices"]), data["pca"]

    output = {}
    neutral, _ = read("neutral")
    for take in TAKES:
        moved, pca = read(take.name)
        raw = np.einsum("i,ijk->jk", pca, rig.basis) @ frame.upright_axes
        output[take.name] = {
            name: transfer(raw[mask(name)], (moved - neutral)[mask(name)])
            for name in ("upper_teeth_and_gums", "lower_teeth_and_gums", "tongue")
        }
        if any(record["error_mm_max"] > 1e-6 for record in output[take.name].values()):
            raise ValueError(f"Oral PCA delta changed on {take.name}")

    def save(name, vertices, pca, rot, registration):
        rig.save(
            directory / (name + ".npz"),
            registration.from_upright(vertices),
            pca=pca,
            rotations=rot,
            R=registration.linear,
            t=registration.offset,
        )

    zeros = np.zeros((4, 3), np.float32)

    def sample(name, jaw, tongue=0, gaze=0, blink=0, head=0):
        pca = rig.control(
            {
                "jaw_drop": jaw,
                "tongue_out": tongue,
                "eyes_closed_l": blink,
                "eyes_closed_r": blink,
            }
        )
        rot = zeros.copy()
        for side in ("left_eye", "right_eye"):
            rot[rig.model.joint_names.index(side), 1] = np.deg2rad(gaze)
        rot[rig.model.joint_names.index("head"), 1] = np.deg2rad(head)
        raw = frame.upright(rig.pose(pca, rot))
        solve = rig.contact.solve_head_pose if head else rig.contact.solve
        fitted, _ = solve(
            raw,
            blink=blink,
            jaw=jaw,
            smile=0,
            isolate_blink=name in {"blink", "gaze_blink"},
            seal_lips=name in {"gaze", "blink", "gaze_blink", "head_turn"},
        )
        save(name, fitted, pca, rot, frame)
        return raw, fitted

    gaze_raw, gaze_fit = sample("gaze", 0, gaze=12)
    output["gaze_covariance"] = {}
    for side in ("left_eye", "right_eye"):
        ids = mask(side) & mask("eye_exteriors")
        output["gaze_covariance"][side] = covariance(
            rest[ids], gaze_raw[ids], neutral[ids], gaze_fit[ids]
        )

    jaw_raw, jaw_fit = sample("jaw_only", 0.8)
    tongue_raw, tongue_fit = sample("tongue_out", 0.8, tongue=0.6)
    output["tongue_independent"] = {}
    for part in ("tongue", "tongue_tip", "lower_teeth_and_gums"):
        ids = mask(part)
        output["tongue_independent"][part] = transfer(
            (tongue_raw - jaw_raw)[ids], (tongue_fit - jaw_fit)[ids]
        )
        if output["tongue_independent"][part]["error_mm_max"] > 1e-6:
            raise ValueError(f"Independent tongue delta changed on {part}")

    blink_raw, blink_fit = sample("blink", 0, blink=1)
    gaze_blink_raw, gaze_blink_fit = sample("gaze_blink", 0, gaze=12, blink=1)
    output["gaze_blink_covariance"] = {}
    for side in ("left_eye", "right_eye"):
        ids = mask(side) & mask("eye_exteriors")
        output["gaze_blink_covariance"][side] = covariance(
            blink_raw[ids], gaze_blink_raw[ids], blink_fit[ids], gaze_blink_fit[ids]
        )
    combined_raw, combined_fit = sample("tongue_blink", 0.8, tongue=0.6, blink=1)
    ids = mask("tongue_tip")
    output["tongue_blink"] = transfer(
        (combined_raw - jaw_raw)[ids], (combined_fit - jaw_fit)[ids]
    )
    turn_raw, turn_fit = sample("head_turn", 0, head=9)
    ids = mask("upper_teeth_and_gums")
    output["posed_head"] = covariance(
        rest[ids], turn_raw[ids], neutral[ids], turn_fit[ids]
    )
    # Second identity from the actual PCA model without the actor residual.
    # Re-register in a rotated/translated capture, solve in the upright frame.
    second = 0.65 * rig.identity
    attitude = Rotation.from_euler("xyz", [12, -18, 6], degrees=True).as_matrix()
    other = Registration(
        frame.linear @ attitude.T, frame.offset + np.array([17, -29, 31])
    )

    def alternate(pca):
        xyz = rig.model(identity=second, expression=pca)
        return other.upright(other.capture(xyz))

    base_pca = rig.control({})
    alt = alternate(base_pca)
    alt_pca = rig.control({"lip_corner_puller_l": 0.4, "lip_corner_puller_r": 0.4})
    moving = alternate(alt_pca)
    delta = moving - alt
    solver = ContactFit(alt, base)
    solver.calibrate_oral(delta)
    alt_neutral, _ = solver.solve(alt, blink=0, jaw=0, smile=0, seal_lips=True)
    save("alternate", alt_neutral, base_pca, zeros, other)
    alt_smile, _ = solver.solve(moving, blink=0, jaw=0, smile=0.4)
    save("alternate_smile", alt_smile, alt_pca, zeros, other)
    output["alternate"] = {
        "identity_delta_norm": float(np.linalg.norm(second - rig.identity)),
        "neutral_rms_mm": float(np.sqrt(np.mean(np.sum((alt - rest) ** 2, axis=1)))),
        "registration_error_mm": float(
            np.max(
                np.abs(alt - frame.upright(frame.capture(rig.model(identity=second))))
            )
        ),
        "smile_lower_arch": transfer(
            (moving - alt)[mask("lower_teeth_and_gums")],
            (alt_smile - alt_neutral)[mask("lower_teeth_and_gums")],
        ),
    }
    output["mixed_blink"] = combined_blinks(rig, save, zeros)
    scale = 1.23
    translation = np.array([27.0, -55.0, 31.0])
    scaled = ContactFit(scale * alt + translation, base)
    scaled.calibrate_oral(scale * delta)
    rotated = (scale * moving + translation) @ attitude.T - translation
    posed, _ = scaled.solve_head_pose(rotated, blink=0, jaw=0, smile=0.4)
    target = (scale * alt_smile + translation) @ attitude.T - translation
    error = np.max(np.linalg.norm(posed - target, axis=1))
    output["scaled_head"] = {"scale": scale, "max_error_mm": float(error)}
    if not error < 0.001:
        raise ValueError("Pose fit changed with head scale or orientation")
    (directory / "motion-transfer.json").write_text(
        json.dumps(output, indent=2, allow_nan=False), encoding="utf-8"
    )
    if any(
        record["max_error_mm"] > 0.001 or record["degrees"] < 10
        for family in ("gaze_covariance", "gaze_blink_covariance")
        for record in output[family].values()
    ):
        raise ValueError("Loss of rigid eye covariance")
    if (
        output["posed_head"]["max_error_mm"] > 0.001
        or output["posed_head"]["degrees"] < 8
    ):
        raise ValueError("Loss of head covariance")
    if (
        output["alternate"]["registration_error_mm"] > 0.001
        or output["alternate"]["neutral_rms_mm"] < 1.0
        or output["alternate"]["smile_lower_arch"]["error_mm_rms"] > 0.1
        or output["alternate"]["smile_lower_arch"]["error_mm_max"] > 1e-6
    ):
        raise ValueError("Alternate identity or frame mismatch")
    for record in (
        output["smile"]["tongue"],
        output["tongue_independent"]["tongue"],
        output["smile"]["lower_teeth_and_gums"],
        output["tongue_independent"]["tongue_tip"],
        output["tongue_blink"],
    ):
        if (
            record["raw_peak_mm"] < 1
            or record["error_mm_rms"] > 0.1 * record["raw_peak_mm"]
        ):
            raise ValueError("Oral motion transfer failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("actor", "mapper", "poses", "directory"):
        parser.add_argument(key, type=Path)
    sweeps = parser.add_mutually_exclusive_group()
    sweeps.add_argument("--gaze-sweep", action="store_true")
    sweeps.add_argument(
        "--tongue-sweep", type=float, nargs=3, metavar=("JAW", "OUT", "DIRECTION")
    )
    options = vars(parser.parse_args())
    tongue = options.pop("tongue_sweep")
    run = gaze_sweep if options.pop("gaze_sweep") else build
    if tongue is not None:
        tongue_sweep(**options, jaw=tongue[0], out=tongue[1], amount=tongue[2])
    else:
        run(**options)
