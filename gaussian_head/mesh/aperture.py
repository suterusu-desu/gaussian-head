"""Fit a photographed upper fold and constrain lid depth on sampled blink poses."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .deform import digest
from .fit_maps import split_delta
from .projection import ramp, sample
from .rig import Registration
from .rig_contact import CAGE_GLOBE_SCALE, cycle, eye_frame, graph
from .rig_lids import local_eye
from .rig_scalp import orientation_check
from .surface import Surface

SWEEP = ("neutral", "blink25", "blink50", "blink75", "blink")


def observe_fold(gray, center, radius, side):
    """Trace the negative crease above the lashes in units of measured iris radius."""
    u = np.linspace(-1.82, 1.82, 129)
    v = np.linspace(-1.70, 0.20, 161)
    grid = np.stack(np.meshgrid(u, v), axis=-1)
    xy = center + radius * grid
    if (
        radius < 18
        or np.any(xy.min((0, 1)) < 1)
        or np.any(xy.max((0, 1)) >= gray.shape[::-1])
    ):
        raise ValueError("Insufficient resolution or framing to trace the upper lid")
    a = sample(gray, xy.reshape(-1, 2)).reshape(len(v), len(u)).astype(float)
    band = gaussian_filter1d(a, 1, axis=1)
    score = gaussian_filter1d(band, 7, axis=0) - gaussian_filter1d(band, 1.45, axis=0)
    # The search window is a prior. It cannot supply missing observations.
    prior = -1.06 + 0.112 * u**2 - 0.097 * side * u
    score *= np.exp(-(((v[:, None] - prior) / 0.24) ** 2))
    idx = score.argmax(0)
    strength = score.max(0)
    valid = strength > 9
    central = valid & (np.abs(u) < 0.72)
    if valid.mean() < 0.65 or central.sum() < 20:
        raise ValueError("No reliable fold on this side")
    coeff = np.polyfit(u[valid], v[idx[valid]], 3, w=np.sqrt(strength[valid]))
    track = np.polyval(coeff, u)
    between = (v[:, None] > track + 0.18) & (v[:, None] < track + 0.77)
    dark = np.argmin(np.where(between, band, 255), axis=0)
    residual = np.median(abs(track[valid] - v[idx[valid]]))
    if residual > 0.075:
        raise ValueError("Ambiguous upper fold")
    return {
        "coefficients": coeff.tolist(),
        "visible_fraction": float(valid.mean()),
        "fold_median_residual_px": float(residual * radius),
        "lash_center_radii": float(np.median(v[dark[central]])),
    }


def evert(local, marker, blink):
    """Roll the nasal end of the existing lid forward in scleral-radius units.

    The depth and lateral excursions are anatomical priors. No extra surface
    is introduced, and the deformation is evaluated in the cranial frame.
    """
    x, y, f = local.T
    pole = local[marker]
    if len(pole) < 8:
        raise ValueError("Insufficient medial landmarks")
    c = np.median(pole[pole[:, 0] < pole[:, 0].min() + 0.033], axis=0)
    support = ramp((f + 0.05) / 0.57) * ramp((1.165 - f) / 0.61)
    w = (
        np.exp(-(((x - c[0]) / 0.218) ** 2) - ((y - c[1] - 0.019) / 0.162) ** 2)
        * support
    )
    w[w < 1e-4] = 0
    return (1 - 0.55 * blink) * w[:, None] * [0.155, 0, 0.283]


def eye_shape(frame, surface, vertices, first_step, charts, blink):
    """Only the exterior fold and eyelid carrier move. Preserve the two globes."""
    neutral = frame.upright(surface.vertices)
    g = surface.group
    out = vertices.copy()
    for side, data in charts.items():
        half, center, _, r = local_eye(neutral, surface, side)
        x, y, z = ((neutral - center) / r).T
        gate = (
            ramp((0.37 - y) / 0.51)
            * ramp((1.42 + y) / 0.65)
            * ramp((1.32 - abs(x)) / 0.53)
            * ramp((-z - 0.4) / 0.5)
        )
        # Resting drape borrows at most one fifth of the first quarter-step,
        # blending into the measured driver exactly at its first sample.
        strength = data["drape_fraction"] * max(0, 1 - 4 * blink)
        out += first_step * (gate * half * g("skin") * strength)[:, None]
    upright = frame.upright(out)
    for side in charts:
        half, center, _, radius = local_eye(upright, surface, side)
        skin = half & (g("skin") > 0.5)
        signs = np.array([side, 1, -1])
        local = (upright[skin] - center) * signs / radius
        delta = evert(local, g("eyelid_shrinkwrap")[skin] > 0.5, blink)
        out[skin] += (delta * signs * radius) @ frame.upright_axes.T
    # The fold line is observed. Its cross-section and excursion are priors.
    upright = frame.upright(out)
    for side, data in charts.items():
        half, _, _, _ = local_eye(neutral, surface, side)
        origin = neutral[half & (g("pupils") > 0.6)].mean(0)
        r = data["apparent_radius_mm"]
        x, y, z = ((upright - origin) / r).T
        d = (y - np.polyval(data["coefficients"], x)) * r
        use = (
            half
            * ramp((1.74 - abs(x)) / 0.45)
            * ramp((0.37 - z) / 0.44)
            * g("skin_exterior")
        )
        use *= (1 - g("eye_sockets")) * ramp((1.4 - abs(d)) / 0.38)
        relief = (
            np.exp(-((d / 0.33) ** 2))
            - 0.31 * np.exp(-(((d + 0.54) / 0.47) ** 2))
            - 0.12 * np.exp(-(((d - 0.55) / 0.48) ** 2))
        )
        out += (use * relief * 0.265 * (1 - blink))[:, None] * frame.upright_axes[:, 2]
    return out


def support_indices(cage, frame):
    """Exterior carrier vertices adjacent to both upper aperture rims."""
    rest = frame.upright(cage.vertices)
    regions = dict(zip(cage.group_names, cage.groups > 0.5, strict=True))
    edges = graph(cage.quads, len(rest))
    ids = []
    for side in ("left", "right"):
        ring = cycle(edges, rest, regions["eyelid_shrinkwrap"] & regions[side])
        upper = np.r_[ring[np.argmin(rest[ring, 0]) :], ring[:1]]
        ids.extend(
            j
            for i in upper[1:-1]
            for j in edges[i].indices
            if not regions["eye_sockets"][j]
        )
    if not ids:
        raise ValueError("Missing upper lid support")
    return np.asarray(ids)


def posterior_envelope(points, ids, skin, spread=1.95, margin=0.008):
    """Extend a monotone support curve to the local skin in material space.

    Earlier poses can move anteriorly to clear the measured envelope. Later
    ones never move into the cornea. A rigid attachment cannot be verified
    from this constraint alone. Refit and test the actual lashes afterwards.
    """
    if len(points) < 2 or spread <= 0 or margin < 0 or not len(ids):
        raise ValueError("Invalid posterior envelope")
    z = points[:, :, 2]
    offset = np.zeros_like(z)
    tree = cKDTree(points[0])
    bands = []
    for j in ids:
        near = np.array(
            tree.query_ball_point(points[0, j], spread * np.sqrt(np.log(100)))
        )
        d2 = np.sum((points[0, near] - points[0, j]) ** 2, 1)
        bands.append((near, np.exp(-d2 / spread**2) * skin[near]))
    for _ in range(12):
        current = z[:, ids] - offset[:, ids]
        target = current.copy()
        for i in reversed(range(len(current) - 1)):
            target[i] = np.minimum(current[i], target[i + 1] - margin)
        need = current - target
        if need.max() < 0.00005:
            break
        increment = np.zeros_like(offset)
        for j, (near, falloff) in enumerate(bands):
            increment[:, near] = np.maximum(
                increment[:, near], need[:, j, None] * falloff
            )
        offset += increment
    travel = np.diff(z[:, ids] - offset[:, ids], axis=0)
    if travel.min() < margin - 0.0001 or offset.max() > 1.0:
        raise ValueError("Cannot reconcile sampled upper lid depths within 1 mm")
    return offset, travel


def seat_envelope(points, ids, skin, cranial, camera, *, spread=1.52, margin=0.012):
    """Constrain every corner of a lash host in skull and studio depth.

    Each transition contributes a nonnegative, locally extended clearance.
    Apply it to *all* preceding poses. A repair for a later interval then
    leaves earlier motion unchanged. The closed shape stays fixed. Barycentric
    attachment implies the same bound on roots inside the host triangles.
    """
    dot = float(cranial @ camera)
    if (
        dot < 0.70
        or not np.allclose([np.linalg.norm(cranial), np.linalg.norm(camera)], 1)
        or len(points) < 2
        or not len(ids)
        or spread <= 0
        or margin < 0
        or np.any(skin[ids] < 0.999)
    ):
        raise ValueError("Invalid lash host or incompatible profile axes")
    moves = np.diff(points[:, ids], axis=0)
    need = np.maximum(
        0, np.maximum(margin - moves @ camera, (margin - moves @ cranial) / dot)
    )
    shift = np.zeros(points.shape[:2])
    tree = cKDTree(points[0])
    for i, j in enumerate(ids):
        if not need[:, i].any():
            continue
        near = np.asarray(tree.query_ball_point(points[0, j], spread * 2.5))
        d2 = np.sum((points[0, near] - points[0, j]) ** 2, 1)
        falloff = np.exp(-d2 / spread**2) * skin[near]
        shift[:-1, near] = np.maximum(shift[:-1, near], need[:, i : i + 1] * falloff)
    if not np.all(np.isfinite(shift)) or np.max(shift.sum(0)) > 0.85:
        raise ValueError("Lash clearance exceeds the supported 0.85 mm range")
    return np.cumsum(shift[::-1], axis=0)[::-1]


def load_pose(folder, name):
    path = folder / "poses" / (name + ".npz")
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    if digest(path) != meta["sha256"]:
        raise ValueError(f"Pose receipt mismatch for {name}")
    with np.load(path, allow_pickle=False) as z:
        return z["vertices"], meta


def posed_center(neutral, posed, center):
    """Transport the original sphere centre by the eye rotation and translation."""
    a, b = neutral.mean(axis=0), posed.mean(axis=0)
    u, d, v = np.linalg.svd((neutral - a).T @ (posed - b))
    r = u @ v
    if (
        d[-1] <= 0
        or np.linalg.det(r) <= 0
        or np.max(abs((neutral - a) @ r + b - posed)) > 0.001
    ):
        raise ValueError("Non-rigid globe")
    return (center - a) @ r + b


def interior_bind(cage, base, posed, amount):
    """Release part of the cage's clearance allowance at the subdivided limit.

    Apply the same radial bind to each posed eye in its own frame. Changing
    the radius invalidates all prior clearance and optical calibration tests.
    Do not change the tear film or the surrounding tissues in this step.
    """
    if not CAGE_GLOBE_SCALE <= amount <= 1:
        raise ValueError("Invalid inner globe scale")
    moved = posed.copy()
    for tile, side in ((1002, "left"), (1004, "right")):
        mask = cage.group(side) > 0.5
        center, _, _ = eye_frame(
            cage.vertices[mask & (cage.group("sclera_exteriors") > 0.5)],
            cage.vertices[mask & (cage.group("pupils") > 0.5)],
        )
        ids = base.tile == tile
        pivot = posed_center(base.vertices[ids], posed[ids], center)
        moved[ids] = pivot + (posed[ids] - pivot) * (amount / CAGE_GLOBE_SCALE)
    return moved


def build(
    source,
    subject,
    cage,
    atlas,
    registration,
    alar,
    output,
    *,
    articulation=None,
    follicles=None,
    globe_scale=CAGE_GLOBE_SCALE,
):
    """Combine alar, lip and lid corrections with complete signed/vector records."""
    if output.exists():
        raise FileExistsError("Choose an unused output folder")
    cv2.setNumThreads(3)
    with np.load(subject, allow_pickle=False) as fit:
        frame = Registration(fit["R"], fit["t"])
    base = Surface.load(source / "neutral.npz")
    first = load_pose(source, "blink25")[0] - base.vertices
    eyes = json.loads((atlas / "atlas.json").read_text(encoding="utf8"))["eyes"]
    ref = json.loads((registration / "registration.json").read_text(encoding="utf8"))[
        "front"
    ]
    gray = cv2.imread(ref["source"], cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError("Missing registered eye source")
    charts = {}
    for side, key in [(1, "1002"), (-1, "1004")]:
        q = eyes[key]
        info = observe_fold(gray, np.asarray(q["center"]), q["radius_px"], side)
        info["apparent_radius_mm"] = q["radius_mm"] * q["assumed_magnification"]
        # Conservative prior ramp from fully exposed to partially covered iris.
        info["drape_fraction"] = 0.20 * float(
            ramp((info["lash_center_radii"] + 0.75) / 0.21)
        )
        charts[side] = info
    del gray
    sequence = []
    for i, name in enumerate(SWEEP):
        q = eye_shape(frame, base, load_pose(source, name)[0], first, charts, i * 0.25)
        sequence.append(frame.upright(q))
    coarse = Surface.load(cage)
    ids = support_indices(coarse, frame)
    shift, travel = posterior_envelope(np.stack(sequence), ids, base.group("skin"))
    input_dir = articulation or source
    tri = base.tri
    folder = output / "poses"
    folder.mkdir(parents=True)
    (output / "combined").mkdir()
    report = {
        "charts": charts,
        "upper_support_vertices": len(ids),
        "globe_scale": globe_scale,
        "posterior_step_min_mm": travel.min(1).tolist(),
        "envelope_peak_mm": shift.max(1).tolist(),
        "inputs": {
            str(f): digest(f)
            for f in (
                subject,
                cage,
                atlas / "atlas.json",
                Path(ref["source"]),
                source / "neutral.npz",
                source / "poses/blink25.npz",
            )
        },
        "poses": {},
    }
    scale = frame.upright_axes[:, 2]
    if follicles:
        with np.load(follicles, allow_pickle=False) as z:
            lash = np.isin(z["group"], ["lower", "upper"])
            which = z["host"][lash]
            if not len(which) or which.min() < 0 or which.max() >= len(tri):
                raise ValueError("Missing lash host correspondence")
            carrier = np.unique(tri[which])
        xyz = frame.from_upright(np.stack(sequence))
        xyz -= shift[:, :, None] * scale
        # The fixed studio maps capture +Z to posterior (world -X). The
        # independently fitted head axes need not equal those of the camera.
        from .studio import similarity

        depth = -similarity(np.zeros(3))[0, :3] * 1000
        correction = seat_envelope(xyz, carrier, base.group("skin"), scale, depth)
        adjusted = xyz - correction[:, :, None] * depth
        steps = np.diff(adjusted[:, carrier], axis=0)
        support = np.diff(adjusted[:, ids], axis=0) @ scale
        if min((steps @ scale).min(), (steps @ depth).min(), support.min()) <= 0:
            raise ValueError("Anterior lid motion after seating")
        report.update(
            posterior_step_min_mm=support.min(1).tolist(),
            host_vertices=len(carrier),
            host_skull_min_mm=(steps @ scale).min(1).tolist(),
            host_camera_min_mm=(steps @ depth).min(1).tolist(),
            seat_peak_mm=correction.max(1).tolist(),
        )
        report["inputs"][str(follicles)] = digest(follicles)
    outputs = sorted((input_dir / "poses").glob("*.npz"))
    if not outputs or not any(p.stem == "neutral" for p in outputs):
        raise ValueError("Missing neutral input")
    for path in outputs:
        name = path.stem
        before, meta = load_pose(input_dir, name)
        index = (
            SWEEP.index(name)
            if name in SWEEP
            else (4 if name.endswith("_blink") else 0)
        )
        target = eye_shape(frame, base, before, first, charts, index * 0.25)
        target -= shift[index, :, None] * scale
        if follicles:
            target -= correction[index, :, None] * depth
        alar_path = alar / (name + ".npz")
        with np.load(alar_path, allow_pickle=False) as z:
            target += z["delta"]
        delta = target - before
        if not np.all(np.isfinite(target)) or np.any(delta[base.group("skin") < 0.5]):
            raise ValueError("Changed internal anatomy")
        if globe_scale != CAGE_GLOBE_SCALE:
            target = interior_bind(coarse, base, target, globe_scale)
            delta = target - before
            protected = (base.group("skin") < 0.5) & ~np.isin(base.tile, (1002, 1004))
            if not np.isfinite(target).all() or np.any(delta[protected]):
                raise ValueError("Globe fit changed wet shell or internal anatomy")
        orientation_check(before, target, tri)
        combined = input_dir / "combined" / path.name
        with np.load(combined, allow_pickle=False) as orig:
            full = orig["delta"] + delta
            normal = orig["normals"]
        signed, tangent = split_delta(np.zeros_like(full), normal, full)
        cp = output / "combined" / path.name
        np.savez(cp, delta=full, signed=signed, tangent=tangent, normals=normal)
        dest = folder / path.name
        np.savez(dest, vertices=target)
        if name == "neutral":
            with np.load(source / "neutral.npz", allow_pickle=False) as z:
                np.savez(output / "neutral.npz", **{**dict(z), "vertices": target})
        entry = {
            "sha256": digest(dest),
            "combined_sha256": digest(cp),
            "source_sha256": digest(path),
            "alar_sha256": digest(alar_path),
            "change_max_mm": float(np.max(np.linalg.norm(delta, axis=1))),
        }
        meta.update(entry)
        dest.with_suffix(".json").write_text(
            json.dumps(meta, indent=2), encoding="utf8"
        )
        report["poses"][name] = entry
        print(name, entry["change_max_mm"], flush=True)
    (output / "aperture.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "source",
        "subject",
        "cage",
        "atlas",
        "registration",
        "alar",
        "output",
    ):
        parser.add_argument(name, type=Path)
    parser.add_argument("--articulation", type=Path)
    parser.add_argument("--follicles", type=Path)
    parser.add_argument("--globe-scale", type=float, default=CAGE_GLOBE_SCALE)
    build(**vars(parser.parse_args()))
