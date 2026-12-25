# SPDX-License-Identifier: MIT
"""Delit skin reflectance from turntable orbits: camera-fixed SH light x ray-traced transfer.

When a subject turns through fixed studio lighting, camera-frame spherical harmonic
illumination separates skin pigment from shading without a hand-tuned low-pass filter.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

from .materials import linear
from .projection import Rays, project, ramp, sample
from .relief import neighborhood, relax
from .rig import Registration
from .surface import Surface, normals, unit

SH_DEGREE3_BASIS_COUNT = 16
SH_Y00 = 0.282095
SH_AMBIENT_UNIT = float(np.sqrt(4.0 * np.pi))

_SH_ROT_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def sh_basis_deg3(directions: np.ndarray) -> np.ndarray:
    """Evaluate the 16 real spherical harmonics of degree 0..3 on unit 3D directions."""
    d = np.asarray(directions, dtype=np.float64)
    if d.ndim != 2 or d.shape[1] != 3:
        raise ValueError("Expected (N, 3) direction vectors")
    x, y, z = d.T
    x2, y2, z2 = x * x, y * y, z * z
    return np.column_stack(
        (
            np.full(len(d), SH_Y00, dtype=np.float64),
            0.488603 * y,
            0.488603 * z,
            0.488603 * x,
            1.092548 * x * y,
            1.092548 * y * z,
            0.315392 * (3.0 * z2 - 1.0),
            1.092548 * x * z,
            0.546274 * (x2 - y2),
            0.590044 * y * (3.0 * x2 - y2),
            2.890611 * x * y * z,
            0.457046 * y * (5.0 * z2 - 1.0),
            0.373176 * z * (5.0 * z2 - 3.0),
            0.457046 * x * (5.0 * z2 - 1.0),
            1.445306 * z * (x2 - y2),
            0.590044 * x * (x2 - 3.0 * y2),
        )
    )


def sh_rotation_matrix(
    rotation: np.ndarray, *, samples: int = 500, seed: int = 1
) -> np.ndarray:
    """Return the exact 16x16 SH matrix M such that sh(d @ R) == sh(d) @ M."""
    rot = np.asarray(rotation, dtype=np.float64)
    if rot.shape != (3, 3) or not np.isfinite(rot).all():
        raise ValueError("Expected finite (3, 3) rotation matrix")
    key = (int(samples), int(seed))
    cached = _SH_ROT_CACHE.get(key)
    if cached is None:
        q = unit(np.random.default_rng(seed).normal(size=(samples, 3)))
        yi = np.linalg.pinv(sh_basis_deg3(q))
        cached = (q, yi)
        _SH_ROT_CACHE[key] = cached
    q, yi = cached
    return (yi @ sh_basis_deg3(q @ rot)).astype(np.float32)


def default_skin_indices(surface: Surface) -> np.ndarray:
    """Return exterior skin vertex indices excluding interior mouth and deep sockets."""
    g = surface.group
    return np.flatnonzero(
        (g("skin") > 0.5) & (g("mouth_sock") < 0.5) & (g("eye_sockets") < 0.8)
    )


def default_face_fit_mask(
    surface: Surface, registration: Registration
) -> np.ndarray:
    """Return bare facial skin mask for camera-fixed lighting estimation."""
    g = surface.group
    excl = (
        np.maximum.reduce(
            [
                g("left_brow_region"),
                g("right_brow_region"),
                g("upper_lip"),
                g("lower_lip"),
                g("eyelid_keepabove"),
                g("ears"),
            ]
        )
        > 0.1
    )
    _, y, z = registration.upright(surface.vertices).T
    return (g("skin_exterior") > 0.9) & ~excl & (z < -25.0) & (y > -38.0) & (y < 125.0)


def bake_diffuse_transfer(
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    skin_indices: np.ndarray | None = None,
    adjacency=None,
    rays: Rays | None = None,
    samples: int = 288,
    normal_smooth: int = 3,
    transfer_smooth: int = 4,
    use_occlusion: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Bake cosine-weighted hemispherical SH transfer and ambient occlusion per vertex."""
    v = np.asarray(vertices, dtype=np.float64)
    t = np.asarray(triangles, dtype=np.int32)
    n_verts = len(v)
    if samples <= 0:
        raise ValueError("samples must be positive")
    idx = (
        np.arange(n_verts, dtype=np.int64)
        if skin_indices is None
        else np.asarray(skin_indices, dtype=np.int64)
    )
    nrm = normals(v, t)
    if adjacency is not None and normal_smooth > 0:
        nrm = unit(relax(nrm, adjacency, normal_smooth))
    if use_occlusion and rays is None:
        rays = Rays(v, t)

    u = (np.arange(samples, dtype=np.float64) + 0.5) / samples
    phi = np.pi * (1.0 + 5.0**0.5) * np.arange(samples, dtype=np.float64)
    loc = np.column_stack(
        (np.sqrt(u) * np.cos(phi), np.sqrt(u) * np.sin(phi), np.sqrt(1.0 - u))
    )

    up = np.where(np.abs(nrm[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    t1 = unit(np.cross(up, nrm))
    t2 = np.cross(nrm, t1)

    transfer = np.zeros((n_verts, SH_DEGREE3_BASIS_COUNT), dtype=np.float32)
    v_sel = v[idx]
    t1_sel = t1[idx]
    t2_sel = t2[idx]
    n_sel = nrm[idx]
    for m in range(samples):
        d = unit(loc[m, 0] * t1_sel + loc[m, 1] * t2_sel + loc[m, 2] * n_sel)
        if use_occlusion and rays is not None:
            vis = rays.exposed(v_sel, d).astype(np.float32)[:, None]
        else:
            vis = 1.0
        transfer[idx] += (sh_basis_deg3(d) * vis / samples).astype(np.float32)

    ao = (transfer[:, 0] / SH_Y00).astype(np.float32)
    if adjacency is not None and transfer_smooth > 0:
        transfer = relax(transfer, adjacency, transfer_smooth).astype(np.float32)
    return transfer, ao


def _unpack_silhouette(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.shape == (height, width):
        return (arr > 0).astype(np.uint8)
    unpacked = np.unpackbits(arr, axis=-1)
    return unpacked[:height, :width].astype(np.uint8)


def gather_orbit_observations(
    vertices: np.ndarray,
    vertex_normals: np.ndarray,
    skin_indices: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    raw_frames: np.ndarray,
    silhouettes: np.ndarray,
    *,
    rays: Rays | None = None,
    triangles: np.ndarray | None = None,
    frame_indices: Sequence[int] | None = None,
    min_cos: float = 0.30,
    cos_ramp: float = 0.45,
    edge_margin: float = 2.0,
    edge_ramp: float = 5.0,
    min_weight: float = 0.01,
    min_color: float = 0.004,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Collect visible linear RGB skin samples and camera SH rotations across orbit frames."""
    v = np.asarray(vertices, dtype=np.float64)
    nrm = np.asarray(vertex_normals, dtype=np.float64)
    skin = np.asarray(skin_indices, dtype=np.int64)
    if rays is None and triangles is not None:
        rays = Rays(v, triangles)
    frames = (
        range(len(extrinsics)) if frame_indices is None else [int(f) for f in frame_indices]
    )
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for f in frames:
        w_mat = np.asarray(extrinsics[f], dtype=np.float64)
        k_mat = np.asarray(intrinsics[f], dtype=np.float64)
        uv, _, ray_to_cam = project(v, w_mat, k_mat)
        cos_theta = (ray_to_cam * nrm).sum(1)
        k = skin[cos_theta[skin] > min_cos]
        if len(k) and rays is not None:
            k = k[rays.exposed(v[k], ray_to_cam[k])]
        if not len(k):
            continue
        frame_rgb = np.asarray(raw_frames[f])[..., :3]
        h, w_px = frame_rgb.shape[:2]
        sil = _unpack_silhouette(silhouettes[f], h, w_px)
        eroded = cv2.distanceTransform(sil, cv2.DIST_L2, 3)
        img_lin = linear(frame_rgb.astype(np.float32) / 255.0)
        sampled = sample(np.dstack((img_lin, eroded.astype(np.float32))), uv[k])
        weight = ramp((sampled[:, 3] - edge_margin) / edge_ramp) * ramp(
            (cos_theta[k] - min_cos) / cos_ramp
        )
        good = weight > min_weight
        if not np.any(good):
            continue
        out.append(
            (
                k[good],
                np.maximum(sampled[good, :3], min_color).astype(np.float32),
                weight[good].astype(np.float32),
                sh_rotation_matrix(w_mat[:3, :3].T),
            )
        )
    return out


def solve_camera_fixed_albedo_lighting(
    observations_by_orbit: Mapping[
        str, Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    ],
    transfer: np.ndarray,
    fit_mask: np.ndarray,
    n_verts: int,
    *,
    iters: int = 14,
    refine_iters: int = 5,
    max_fit_samples: int = 26000,
    seed: int = 3,
    initial_ambient: float = 3.5,
    neutral_white_balance: bool = True,
    glint_scale: float = 0.10,
    shade_scale: float = 0.17,
    light_scale: float = 0.13,
    min_irradiance: float = 0.06,
    min_seen_mass: float = 2.0,
    reg_degrees: tuple[float, float, float, float] = (0.0, 4.0, 25.0, 90.0),
    luma_weights: Sequence[float] = (0.3, 0.6, 0.1),
) -> dict[str, object]:
    """Jointly solve vertex log-albedo and per-orbit camera-fixed degree-3 SH lighting."""
    if not observations_by_orbit:
        raise ValueError("Expected at least one orbit with observations")
    t_mat = np.asarray(transfer, dtype=np.float64)
    if t_mat.shape != (n_verts, SH_DEGREE3_BASIS_COUNT):
        raise ValueError(
            f"Expected transfer shape ({n_verts}, {SH_DEGREE3_BASIS_COUNT}), got {t_mat.shape}"
        )
    fit = np.asarray(fit_mask, dtype=bool)
    if fit.shape != (n_verts,) or not np.any(fit):
        raise ValueError("fit_mask must be a non-empty boolean mask over vertices")

    fit_ids = np.flatnonzero(fit)
    pick = np.zeros(n_verts, dtype=bool)
    if len(fit_ids) > max_fit_samples:
        rng = np.random.default_rng(seed)
        pick[rng.choice(fit_ids, max_fit_samples, replace=False)] = True
    else:
        pick[fit_ids] = True

    luma = np.asarray(luma_weights, dtype=np.float64)
    lights = {
        orbit: np.vstack(
            (
                np.full((1, 3), initial_ambient, dtype=np.float64),
                np.zeros((SH_DEGREE3_BASIS_COUNT - 1, 3), dtype=np.float64),
            )
        )
        for orbit in observations_by_orbit
    }
    log_albedo = np.zeros((n_verts, 3), dtype=np.float64)

    def estimate_albedo(
        selector: np.ndarray | None, robust: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        num = np.zeros((n_verts, 3), dtype=np.float64)
        den = np.zeros(n_verts, dtype=np.float64)
        for orbit, frames in observations_by_orbit.items():
            light = lights[orbit]
            for k, col, w, sh_rot in frames:
                if selector is not None:
                    keep = selector[k]
                    k = k[keep]
                    col = col[keep]
                    w = w[keep]
                if not len(k):
                    continue
                irrad = np.maximum(t_mat[k] @ (sh_rot @ light), min_irradiance)
                log_ref = np.log(col) - np.log(irrad)
                ww = w.astype(np.float64, copy=True)
                if robust:
                    res = (log_ref - log_albedo[k]) @ luma
                    scale = np.where(res > 0.0, glint_scale, shade_scale)
                    ww = ww / (1.0 + (res / scale) ** 2)
                np.add.at(num, k, ww[:, None] * log_ref)
                np.add.at(den, k, ww)
        return num / np.maximum(den, 1e-6)[:, None], den

    reg_pattern = np.concatenate(
        (
            [float(reg_degrees[0])],
            np.full(3, float(reg_degrees[1])),
            np.full(5, float(reg_degrees[2])),
            np.full(7, float(reg_degrees[3])),
        )
    )

    for it in range(iters):
        log_albedo, den = estimate_albedo(pick, robust=it > 1)
        seen = pick & (den > min_seen_mass)
        if not np.any(seen):
            seen = pick & (den > 0.0)
        if not np.any(seen):
            raise ValueError("No observed skin vertices inside fit_mask")
        med = np.median(log_albedo[seen], axis=0)
        prior = 0.5 * log_albedo + 0.5 * med
        for orbit, frames in observations_by_orbit.items():
            if not frames:
                continue
            reg = reg_pattern * len(frames)
            for ch in range(3):
                h_mat = np.diag(reg + 1e-3)
                rhs = np.zeros(SH_DEGREE3_BASIS_COUNT, dtype=np.float64)
                for k, col, w, sh_rot in frames:
                    j = seen[k]
                    if not np.any(j):
                        continue
                    kk = k[j]
                    y0 = col[j, ch].astype(np.float64)
                    design = (t_mat[kk] @ sh_rot) * np.exp(prior[kk, ch])[:, None]
                    pred = np.maximum(design @ lights[orbit][:, ch], 0.02)
                    ww = (
                        w[j].astype(np.float64)
                        / (1.0 + ((y0 - pred) / (light_scale * pred)) ** 2)
                        / (pred**2)
                    )
                    h_mat += design.T @ (design * ww[:, None])
                    rhs += design.T @ (y0 * ww)
                lights[orbit][:, ch] = np.linalg.solve(h_mat, rhs)
        if neutral_white_balance:
            scale = np.mean([lights[o][0] for o in lights], axis=0) / SH_AMBIENT_UNIT
            scale = np.where(np.abs(scale) > 1e-6, scale, 1.0)
            for orbit in lights:
                lights[orbit] = lights[orbit] / scale

    log_albedo, den = estimate_albedo(None, robust=False)
    for _ in range(refine_iters):
        log_albedo, den = estimate_albedo(None, robust=True)

    return {
        "log_albedo": log_albedo.astype(np.float32),
        "mass": den.astype(np.float32),
        "lights": {k: v.astype(np.float64) for k, v in lights.items()},
        "fit_mask": fit,
    }


def score_held_observations(
    held_observations: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    transfer: np.ndarray,
    log_albedo: np.ndarray,
    mass: np.ndarray,
    light: np.ndarray,
    *,
    min_seen_mass: float = 2.0,
    min_irradiance: float = 0.06,
    luma_weights: Sequence[float] = (0.3, 0.6, 0.1),
) -> dict[str, float | int]:
    """Score delit albedo and camera-fixed SH light on held-out frames."""
    luma = np.asarray(luma_weights, dtype=np.float64)
    errs: list[np.ndarray] = []
    for k, col, _, sh_rot in held_observations:
        keep = mass[k] > min_seen_mass
        if not np.any(keep):
            continue
        kk = k[keep]
        pred = log_albedo[kk] + np.log(
            np.maximum(transfer[kk] @ (sh_rot @ light), min_irradiance)
        )
        errs.append((np.log(col[keep]) - pred) @ luma)
    if not errs:
        return {"held_frames": len(held_observations), "log_mad": float("nan"), "log_p90": float("nan")}
    all_e = np.concatenate(errs)
    return {
        "held_frames": len(held_observations),
        "log_mad": float(np.median(np.abs(all_e))),
        "log_p90": float(np.percentile(np.abs(all_e), 90)),
    }


def solve_turntable_albedo(
    surface_path: Path,
    capture_dir: Path,
    subject_path: Path,
    output_dir: Path,
    *,
    orbits: Sequence[str] = ("level", "high"),
    train_stride: int = 2,
    test_stride: int = 3,
    transfer_samples: int = 288,
    iters: int = 14,
) -> dict[str, object]:
    """Run full turntable camera-fixed SH lighting + delit skin albedo solve."""
    surface = Surface.load(surface_path)
    v = surface.vertices
    t = surface.tri
    nrm = normals(v, t)
    rays = Rays(v, t)
    adj = neighborhood(surface)
    skin = default_skin_indices(surface)

    with np.load(subject_path, allow_pickle=False) as sub:
        reg = Registration(sub["R"], sub["t"])
    face = default_face_fit_mask(surface, reg)

    transfer, ao = bake_diffuse_transfer(
        v, t, skin_indices=skin, adjacency=adj, rays=rays, samples=transfer_samples
    )

    obs_by_orbit = {}
    cam_archives = {}
    for orbit in orbits:
        cam_path = capture_dir / f"{orbit}-cam.npz"
        raw_path = capture_dir / orbit / "raw.npy"
        cam = np.load(cam_path, allow_pickle=False)
        cam_archives[orbit] = cam
        raw = np.load(raw_path, mmap_mode="r")
        train_ids = cam["train"][::train_stride]
        obs_by_orbit[orbit] = gather_orbit_observations(
            v,
            nrm,
            skin,
            cam["W"],
            cam["K"],
            raw,
            cam["bits"],
            rays=rays,
            frame_indices=train_ids,
        )

    solved = solve_camera_fixed_albedo_lighting(
        obs_by_orbit, transfer, face, len(v), iters=iters
    )
    scores: dict[str, dict[str, float | int]] = {}
    for orbit in orbits:
        cam = cam_archives[orbit]
        raw = np.load(capture_dir / orbit / "raw.npy", mmap_mode="r")
        held_ids = cam["test"][::test_stride]
        held = gather_orbit_observations(
            v,
            nrm,
            skin,
            cam["W"],
            cam["K"],
            raw,
            cam["bits"],
            rays=rays,
            frame_indices=held_ids,
        )
        scores[orbit] = score_held_observations(
            held, transfer, solved["log_albedo"], solved["mass"], solved["lights"][orbit]
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    save_payload: dict[str, np.ndarray] = {
        "log": solved["log_albedo"],
        "mass": solved["mass"],
        "ao": ao,
        "face": face,
    }
    for orbit, light in solved["lights"].items():
        save_payload[f"light_{orbit}"] = light
    np.savez(output_dir / "albedo-sh.npz", **save_payload)
    summary = {
        "score": scores,
        "face_median": np.exp(np.median(solved["log_albedo"][face], axis=0)).tolist(),
    }
    (output_dir / "albedo-sh.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("surface", type=Path, help="Neutral surface archive (.npz)")
    parser.add_argument("capture_dir", type=Path, help="Turntable capture directory")
    parser.add_argument("subject", type=Path, help="GNM subject registration (.npz)")
    parser.add_argument("output_dir", type=Path, help="Output directory")
    parser.add_argument("--orbits", nargs="+", default=["level", "high"])
    parser.add_argument("--train-stride", type=int, default=2)
    parser.add_argument("--test-stride", type=int, default=3)
    parser.add_argument("--samples", type=int, default=288)
    parser.add_argument("--iters", type=int, default=14)
    args = parser.parse_args()
    result = solve_turntable_albedo(
        args.surface,
        args.capture_dir,
        args.subject,
        args.output_dir,
        orbits=args.orbits,
        train_stride=args.train_stride,
        test_stride=args.test_stride,
        transfer_samples=args.samples,
        iters=args.iters,
    )
    print(json.dumps(result, indent=2))
