"""Signed displacement fit, held-view validation and pose-paired wrinkle isolation."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags

from .measure import load_samples
from .projection import ramp
from .surface import Refinement, Surface, normals


def neighborhood(surface, normal=None):
    """No shortcuts between nearby sheets, across a lip, or through a helix."""
    a = surface.quads.ravel()
    b = np.roll(surface.quads, -1, axis=1).ravel()
    length = np.linalg.norm(surface.vertices[a] - surface.vertices[b], axis=1)
    weights = 1 / np.maximum(length, 0.12)
    if normal is not None:
        weights *= 0.04 + 0.96 * ramp(((normal[a] * normal[b]).sum(1) - 0.3) / 0.66)
    count = len(surface.vertices)
    matrix = csr_matrix((weights, (a, b)), shape=(count, count))
    matrix = matrix + matrix.T
    return (diags(1 / np.maximum(matrix.sum(1).A1, 1e-10)) @ matrix).astype("f4")


def relax(x, adj, iterations=1):
    for _ in range(iterations):
        x = 0.5 * (x + adj @ x)
    return x


def weighted_median(x, w):
    ids = np.argsort(x, axis=1)
    sorted_w = np.take_along_axis(w, ids, axis=1)
    half = sorted_w.sum(1) * 0.5
    col = np.argmax(np.cumsum(sorted_w, 1) >= half[:, None], axis=1)
    row = np.arange(len(x))
    return np.where(half > 0, x[row, ids[row, col]], 0)


def robust_offset(x, w, scale=0.32):
    """Tukey-like iterated reweighting keeps subpixel agreement between views."""
    if (
        x.shape != w.shape
        or x.ndim != 2
        or not x.shape[1]
        or not (np.isfinite(x).all() and np.isfinite(w).all() and (w >= 0).all())
    ):
        raise ValueError("Invalid depth observations")
    center = weighted_median(x, w)
    for _ in range(2):
        adjusted = w / (1 + ((x - center[:, None]) / scale) ** 2)
        support = adjusted.sum(1)
        center = (x * adjusted).sum(1) / np.maximum(support, 1e-9)
    count = (adjusted > 0.04).sum(1)
    return center, support, count


def protection(surface, adj):
    """Only measured exterior skin may move. Fade before wet contact boundaries."""
    g = surface.group
    wet = np.maximum.reduce(
        [
            g("eye_sockets"),
            g("eyelid_thickness"),
            g("eyelid_shrinkwrap"),
            g("mouth_sock"),
        ]
    )
    # A ring on either side of each boundary stays attached to the mechanical rig.
    fixed = (wet > 0.03) | (g("skin_exterior") < 0.98)
    for _ in range(2):
        fixed |= (adj @ fixed.astype("f4")) > 0
    inner = g("mouth_sock") > 0.5
    for _ in range(12):
        inner |= (adj @ inner.astype("f4")) > 0
    fixed |= inner
    lip = np.maximum(g("upper_lip"), g("lower_lip"))
    eyes = np.maximum(g("eyelid_keepabove"), g("eyelid_shrinkwrap"))
    limit = (1 - 0.89 * lip) * (1 - 0.88 * eyes) * (1 - 0.66 * g("ears"))
    # Keep the scalp and the unsupported neck opening unchanged in every pose.
    v = surface.vertices
    center = v[g("pupils") > 0.5].mean(0)
    zmin = v[g("forehead_region") > 0.5, 1].min()
    neck = v[g("chin_region") > 0.5, 1].max()
    support = ramp((v[:, 1] - zmin + 9) / 12) * ramp((neck + 48 - v[:, 1]) / 28)
    support *= np.maximum(g("ears"), ramp((center[2] + 111 - v[:, 2]) / 33))
    bank = v[g("upper_lip") > 0.5]
    for point in (bank[bank[:, 0].argmin()], bank[bank[:, 0].argmax()]):
        support *= ramp((np.linalg.norm(v - point, axis=1) - 3.5) / 5)
    return ((~fixed) * relax((~fixed).astype("f4"), adj, 5) * support * limit).astype(
        "f4"
    )


def motion_envelope(cage, poses):
    """Identify folds where the rig already consumes most of the local clearance.

    The same bind-space envelope is used throughout motion. A narrow or
    concave compressed edge has little room for further normal displacement.
    """
    from scipy.spatial import cKDTree

    ref = Refinement(cage)
    rest = ref.evaluate(cage.vertices)
    q = ref.quads
    a, b = q.ravel(), np.roll(q, -1, axis=1).ravel()
    base = np.linalg.norm(rest[a] - rest[b], axis=1)
    protected = np.zeros(len(rest), bool)
    for pose in poses:
        if not np.array_equal(pose.quads, cage.quads):
            raise ValueError("Pose mesh correspondence lost")
        v = ref.evaluate(pose.vertices).astype("f4")
        n = normals(v, np.concatenate((q[:, [0, 1, 2]], q[:, [0, 2, 3]])))
        e = v[a] - v[b]
        lengths = np.linalg.norm(e, axis=1)
        curvature = (e * (n[a] - n[b])).sum(1) / np.maximum(lengths**2, 1e-8)
        fold = (lengths < 0.63 * base) & (curvature < -0.34)
        protected[a[fold]] = True
        protected[b[fold]] = True
    if not protected.any():
        return np.ones(len(rest), "f4")
    dist, _ = cKDTree(rest[protected]).query(rest, workers=3)
    return ramp((dist - 1.25) / 5.0).astype("f4")


def fair_height(surface, normal, raw, strength, gate, width):
    """Minimize robust data error plus surface membrane energy in real mm.

    Penalize the variation of the displacement *vector*. Smoothing a scalar
    alone allows offsets through a tightly curved fold. Keep zero anchors as
    Dirichlet conditions inside the solve to avoid clipping steps afterwards.
    """
    from scipy.sparse.linalg import cg

    a, b = surface.quads.ravel(), np.roll(surface.quads, -1, axis=1).ravel()
    length = np.linalg.norm(surface.vertices[a] - surface.vertices[b], axis=1)
    # Edge lengths provide the local integration scale. Keep the system
    # symmetric by using identical coupling in both directions.
    dot = np.clip((normal[a] * normal[b]).sum(1), 0, 1)
    active = gate > 1e-4
    mass = np.bincount(a, weights=length**2, minlength=len(raw))
    data = mass * (0.25 + 0.75 * strength)
    tether = mass * 0.38 * (1 - gate) / (gate + 0.045)
    stiffness = width**2 / 2
    diagonal = data + tether + stiffness * np.bincount(np.r_[a, b], minlength=len(raw))
    coupling = csr_matrix(
        (stiffness * dot * active[a] * active[b], (a, b)), shape=(len(raw), len(raw))
    )
    matrix = diags(diagonal) - coupling - coupling.T
    rhs = data * strength * raw * gate * active
    result, status = cg(matrix, rhs, M=diags(1 / diagonal), rtol=2e-5, maxiter=400)
    if status != 0 or not np.isfinite(result).all():
        raise ValueError("Surface solve failed to converge")
    return result.astype("f4")


def fit(surface, normal, data, paired=None, envelope=None):
    """In dynamic mode remove the posed cage and neutral residual in the same view."""
    adj = neighborhood(surface, normal)
    gate = protection(surface, adj)
    if envelope is not None:
        gate *= envelope
    if paired is None:
        x, w = data["offset"], data["weight"]
        edge, edge_w = data["edge"], data["edge_w"]
        target, support, count = robust_offset(x, w)
        contour, mass, _ = robust_offset(edge, edge_w, 0.55)
        # Only let a real silhouette contribute where the surface itself was seen.
        gain = 0.22 * ramp((mass - 0.2) / 1.5) * ramp((support - 0.15) / 0.8)
        raw = target + gain * np.clip(contour - target, -0.55, 0.55)
        strength = ramp((support - 0.06) / 1.2) * ramp(count / 3.0)
        cap = 1.95
    else:
        if paired["offset"].shape != data["offset"].shape:
            raise ValueError("Unpaired dynamic views")
        x = data["offset"] - paired["offset"]
        w = np.minimum(data["weight"], paired["weight"])
        raw, support, count = robust_offset(x, w, 0.14)
        strength = ramp((support - 0.05) / 0.9) * ramp(count / 3.0)
        cap = 0.25
    # Normalized diffusion of the supported field with a bounded range. No
    # extrapolation across missing sheets. Keep only the motion band in a delta.
    seed = np.clip(raw, -cap, cap)

    def filtered(it):
        numerator = relax(seed * strength, adj, it)
        return numerator / np.maximum(0.015, relax(strength, adj, it))

    mid = filtered(5)
    broad = filtered(30)
    if paired is None:
        constrained = np.clip(0.67 * mid + 0.33 * broad, seed - 0.40, seed + 0.40)
        amount = fair_height(surface, normal, constrained, strength, gate, 3.95)
        fine = (filtered(2) - mid) * 0.47
    else:
        # Remove slow changes in projected opacity as the entire cheek moves.
        amount = fair_height(
            surface, normal, 0.62 * (mid - broad), strength, gate, 0.68
        )
        fine = (filtered(2) - mid) * 0.55
    fine = np.clip(fine, -0.09, 0.09) * strength * gate
    return {
        "offset": amount,
        "fine": fine,
        "support": support,
        "samples": count.astype("u2"),
        "observed": raw,
        "confidence": strength,
        "mask": gate,
    }


def scores(surface, fields, test):
    """Keep views withheld from the fit separate from production measurements."""
    metrics = {}
    for group in (
        "skin_exterior",
        "hockey_mask",
        "eyelid_keepabove",
        "nose_region",
        "upper_lip",
        "lower_lip",
        "left_cheek_region",
        "right_cheek_region",
        "ears",
        "chin_region",
    ):
        region = surface.group(group) > 0.5
        active = region & (fields["confidence"] > 0.1)
        entry = {
            "vertices": int(region.sum()),
            "supported": int(active.sum()),
            "nonzero": int(np.count_nonzero(fields["offset"][region])),
        }
        if active.any():
            entry["mm_p05_p50_p95"] = np.percentile(
                fields["offset"][active], [5, 50, 95]
            ).tolist()
        if test is not None:
            x = test["offset"][region]
            w = test["weight"][region]
            error = x - fields["offset"][region, None]
            if w.sum() > 0:
                entry.update(
                    held_weight=float(w.sum()),
                    held_mae_before_mm=float(np.average(abs(x), weights=w)),
                    held_mae_after_mm=float(np.average(abs(error), weights=w)),
                )
        metrics[group] = entry
    return metrics


def solve(surface, samples, out, pose, envelope=None):
    directory = samples / pose
    with np.load(directory / "pose.npz") as observed:
        normal = observed["normals"]
    count = len(surface.vertices)
    data = load_samples(directory, count, ("offset", "weight", "edge", "edge_w"))
    paired = None
    reports = {}
    if pose == "neutral":
        # Broad renderer hair support also covers both pinnae. Accept only
        # chromatic, geometrically concordant rays under the ear chart.
        ear = surface.group("ears") > 0.2
        for i in range(data["offset"].shape[1]):
            with np.load(directory / f"{i:03}.npz", allow_pickle=False) as z:
                use = ear[z["index"]]
                ids = z["index"][use]
                rgb = z["diffuse"][use]
                residual = abs(z["offset"][use])
                skin = ramp((rgb[:, 0] - rgb[:, 2] - 0.045) / 0.12) * ramp(
                    (rgb[:, 0] - 0.12) / 0.20
                )
                agreement = ramp((z["alignment"][use] - 0.20) / 0.54) * ramp(
                    (3.7 - residual) / 1.55
                )
                support = skin * agreement / (1 + (z["spread"][use] / 6) ** 2)
                data["weight"][ids, i] = np.maximum(data["weight"][ids, i], support)
        held = np.arange(data["weight"].shape[1]) % 5 == 1
        if held.any() and (~held).any():
            trial = fit(
                surface,
                normal,
                {k: v[:, ~held] for k, v in data.items()},
                envelope=envelope,
            )
            reports["withheld_view_ids"] = np.flatnonzero(held).tolist()
            reports["withheld"] = scores(
                surface, trial, {k: v[:, held] for k, v in data.items()}
            )
    else:
        meta = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
        control = json.loads(
            (samples / "neutral" / "manifest.json").read_text(encoding="utf8")
        )
        if meta["sha256"] != control["sha256"]:
            raise ValueError("Mismatched checkpoint")
        for i, view in enumerate(meta["views"]):
            for attr in ("frame", "yaw", "pitch"):
                if view[attr] != control["views"][i][attr]:
                    raise ValueError("Mismatched cameras")
        paired = load_samples(
            samples / "neutral", count, ("offset", "weight"), len(meta["views"])
        )
    fields = fit(surface, normal, data, paired, envelope)
    if pose == "blink":
        orbital = np.maximum(
            surface.group("left_orbital_region"), surface.group("right_orbital_region")
        )
        active = np.maximum(orbital, surface.group("eyelid_keepabove"))
        # Isolate the anatomical blink. Residual noise in the paired volume
        # is not evidence for a moving cranium.
        mask = ramp(relax(active, neighborhood(surface), 15) * 1.7)
        fields["offset"] *= mask
        fields["fine"] *= mask
    reports["production"] = scores(surface, fields, None)
    np.savez(out / (pose + ".npz"), **fields)
    (out / (pose + ".json")).write_text(
        json.dumps(reports, indent=2, allow_nan=False), encoding="utf8"
    )
    print(pose, reports["production"]["hockey_mask"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("surface", "samples", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("poses", nargs="+")
    p.add_argument("--rig", type=Path)
    args = p.parse_args()
    s = Surface.load(args.surface)
    args.out.mkdir(parents=True, exist_ok=True)
    envelope = None
    if args.rig:
        cage = Surface.load(args.rig / "rest.npz")
        poses = (
            Surface.load(args.rig / (name + ".npz"))
            for name in (
                "blink",
                "smile",
                "frown",
                "brow",
                "jaw",
                "jaw_smile",
                "jaw_frown",
            )
        )
        envelope = motion_envelope(cage, poses)
        np.save(args.out / "envelope.npy", envelope)
    for pose in args.poses:
        solve(s, args.samples, args.out, pose, envelope)
