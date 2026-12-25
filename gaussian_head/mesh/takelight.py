# SPDX-License-Identifier: MIT
"""Held-out take-light portrait evaluation and training-only pigment closure calibration.

Converts solved camera-fixed degree-3 SH illumination into Cycles equirectangular
environment maps, renders headless linear EXR views under the take's own light,
computes single-exposure per-region CIE Lab dE76 / log-luminance MAD / chroma error,
and fits smooth training-only log-residual pigment closure fields.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

from ._support.blender_runtime import _JobDirectory, leased_process, studio_executable
from ._support.strand_bridge import forward_hair_env
from .albedo_solve import sh_basis_deg3
from .materials import encode, linear
from .projection import Rays
from .relief import neighborhood, relax
from .rig import Registration
from .studio import pinhole, similarity
from .surface import Surface, normals, unit


def studio_world_to_capture_rot() -> np.ndarray:
    """Orthogonal matrix mapping Blender studio world directions to capture space."""
    return unit(similarity([0.0, 0.0, 0.0])[:3, :3])


def sh_to_equirectangular(
    sh_coeffs: np.ndarray,
    cam_extrinsic: np.ndarray,
    *,
    world_to_capture_rot: np.ndarray | None = None,
    height: int = 128,
    width: int = 256,
) -> np.ndarray:
    """Convert camera-fixed degree-3 SH lighting to a Cycles equirectangular env map."""
    sh_c = np.asarray(sh_coeffs, dtype=np.float64)
    if sh_c.shape != (16, 3):
        raise ValueError(f"Expected (16, 3) SH coefficients, got {sh_c.shape}")
    w_mat = np.asarray(cam_extrinsic, dtype=np.float64)
    if w_mat.shape != (4, 4):
        raise ValueError(f"Expected (4, 4) extrinsic matrix, got {w_mat.shape}")
    rot_wc = (
        studio_world_to_capture_rot()
        if world_to_capture_rot is None
        else np.asarray(world_to_capture_rot, dtype=np.float64)
    )
    # Cycles equirectangular convention: u = 0.5 - atan2(y, x) / (2*pi), rows bottom-up.
    v_grid, u_grid = np.mgrid[0:height, 0:width]
    el = ((v_grid + 0.5) / height - 0.5) * np.pi
    az = ((u_grid + 0.5) / width - 0.5) * 2.0 * np.pi
    dw = np.column_stack(
        (
            (np.cos(el) * np.cos(az)).ravel(),
            (-np.cos(el) * np.sin(az)).ravel(),
            np.sin(el).ravel(),
        )
    )
    d_cam = unit((dw @ rot_wc) @ w_mat[:3, :3].T)
    radiance = np.maximum(sh_basis_deg3(d_cam) @ sh_c, 0.0)
    return radiance.reshape(height, width, 3).astype(np.float32)


def load_exr_rgb(path: Path | str) -> np.ndarray:
    """Read a linear RGB OpenEXR image as (H, W, 3) float32."""
    import OpenEXR

    channels = OpenEXR.File(str(path)).channels()
    if "RGB" in channels:
        return np.asarray(channels["RGB"].pixels, dtype=np.float32)
    return np.dstack([channels[ch].pixels for ch in ("R", "G", "B")]).astype(np.float32)


def linear_rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert linear RGB values to OpenCV CIE Lab via sRGB transfer."""
    srgb = np.clip(encode(np.clip(rgb, 0.0, 1.0)), 0.0, 1.0).astype(np.float32)
    return cv2.cvtColor(srgb, cv2.COLOR_RGB2LAB)


def default_evaluation_regions(
    surface: Surface, registration: Registration
) -> dict[str, np.ndarray]:
    """Build standard facial evaluation masks (face, eyes, ears, scalp, neck)."""
    v = surface.vertices
    g = surface.group
    _, y, z = registration.upright(v).T
    lipbrow = np.maximum.reduce(
        [
            g("left_brow_region"),
            g("right_brow_region"),
            g("eyelid_keepabove"),
            g("eyelid_thickness"),
        ]
    )
    skin = (g("skin_exterior") > 0.9) & (y < 118.0)
    ear = g("ears") > 0.5
    eye_dist = np.min(
        [
            np.linalg.norm(
                v - v[(g("eyelid_shrinkwrap") > 0.6) & (g(side) > 0.5)].mean(0), axis=1
            )
            for side in ("left", "right")
        ],
        axis=0,
    )
    eye = eye_dist < 24.0
    return {
        "face": skin & ~ear & (z < -25.0) & (y > -38.0) & (lipbrow < 0.1) & ~eye,
        "eyes": eye & (z < -25.0),
        "ears": ear & skin,
        "scalp": skin & ~ear & ((y < -55.0) | ((z > 0.0) & (y < 50.0))),
        "neck": skin & ~ear & (y > 88.0) & (z > -60.0),
    }


def raycast_frame_vertices(
    vertices: np.ndarray,
    triangles: np.ndarray,
    extrinsic: np.ndarray,
    intrinsic: np.ndarray,
    size: int,
    *,
    rays: Rays | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Cast pinhole camera rays across an (size, size) grid and return nearest vertex IDs."""
    v = np.asarray(vertices, dtype=np.float64)
    t = np.asarray(triangles, dtype=np.int32)
    w_mat = np.asarray(extrinsic, dtype=np.float64)
    k_mat = np.asarray(intrinsic, dtype=np.float64)
    if rays is None:
        rays = Rays(v, t)
    yy, xx = np.mgrid[0:size, 0:size]
    cam_dirs = np.column_stack(
        (
            (xx.ravel() + 0.5 - k_mat[0, 2]) / k_mat[0, 0],
            (yy.ravel() + 0.5 - k_mat[1, 2]) / k_mat[1, 1],
            np.ones(size * size, dtype=np.float64),
        )
    )
    ray_dirs = unit(cam_dirs @ w_mat[:3, :3])
    origin = -w_mat[:3, :3].T @ w_mat[:3, 3]
    hit, bary, _ = rays.cast(np.broadcast_to(origin, ray_dirs.shape), ray_dirs)
    vertex_ids = np.where(
        hit >= 0,
        t[np.maximum(hit, 0)][np.arange(len(hit)), bary.argmax(1)],
        -1,
    )
    return vertex_ids.astype(np.int32), ray_dirs


def prepare_takelight_shots(
    frames: Sequence[tuple[str, int]],
    cameras_by_orbit: Mapping[str, Mapping[str, np.ndarray]],
    lights_by_orbit: Mapping[str, np.ndarray],
    mesh_origin: np.ndarray,
    output_dir: Path,
    *,
    sensor_pixels: int = 720,
    env_height: int = 128,
    env_width: int = 256,
) -> list[dict[str, object]]:
    """Save equirectangular take-light maps and build Cycles shot definitions."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rot_wc = studio_world_to_capture_rot()
    shots: list[dict[str, object]] = []
    for orbit, frame in frames:
        w_mat = cameras_by_orbit[orbit]["W"][frame]
        k_mat = cameras_by_orbit[orbit]["K"][frame]
        env_map = sh_to_equirectangular(
            lights_by_orbit[orbit],
            w_mat,
            world_to_capture_rot=rot_wc,
            height=env_height,
            width=env_width,
        )
        env_path = output_dir / f"env-{orbit}{frame}.npy"
        np.save(env_path, env_map)
        shots.append(
            {
                "name": f"{orbit}{frame}",
                "env": str(env_path),
                "camera": pinhole(w_mat, k_mat, mesh_origin, sensor_pixels),
            }
        )
    return shots


def render_takelight_blends(
    blends: Mapping[str, Path | str],
    shots: Sequence[Mapping[str, object]],
    output_dir: Path,
    *,
    samples: int = 48,
    size: int = 720,
    gpu: bool = True,
    pose: str = "neutral",
    hide_scalp: bool = True,
    seed: int = 7,
    denoise: bool = True,
    timeout: int = 560,
) -> Path:
    """Render one or more portrait blends under take-light SH env maps in isolated Blender."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with _JobDirectory(prefix="takelight-", dir=output_dir) as tmp:
        env = os.environ.copy()
        for name in (
            "PYTHONPATH",
            "PYTHONHOME",
            "GAUSSIAN_HEAD_LEASED_CHILD",
            "WORKBENCH_LEASED_CHILD",
        ):
            env.pop(name, None)
        for name in ("CONFIG", "DATAFILES", "EXTENSIONS", "RESOURCES", "SCRIPTS"):
            loc = Path(tmp) / name
            loc.mkdir()
            env["BLENDER_USER_" + name] = str(loc)
        forward_hair_env(env)
        env.update(
            GAUSSIAN_HEAD_CYCLES_DEVICE="optix" if gpu else "cpu",
            WORKBENCH_CYCLES_DEVICE="optix" if gpu else "cpu",
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
            TEMP=tmp,
            TMP=tmp,
        )
        if not gpu:
            env["CUDA_VISIBLE_DEVICES"] = "-1"

        job_path = output_dir / "job.json"
        job_payload = {
            "blends": {str(k): str(Path(p).resolve()) for k, p in blends.items()},
            "samples": int(samples),
            "size": int(size),
            "out": str(output_dir.resolve()),
            "pose": pose,
            "hide_scalp": bool(hide_scalp),
            "seed": int(seed),
            "denoise": bool(denoise),
            "shots": list(shots),
        }
        job_path.write_text(json.dumps(job_payload, indent=2), encoding="utf8")

        cmd = [
            studio_executable(),
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python",
            str(Path(__file__).with_name("takelight_worker.py")),
            "--",
            str(job_path),
        ]
        log_path = output_dir / "render.log"
        with log_path.open("wb") as log:
            options = {
                "env": env,
                "stdout": log,
                "stderr": subprocess.STDOUT,
                "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
            }
            with leased_process(cmd, options, gpu=gpu) as proc:
                code = proc.wait(timeout=timeout)
        if code != 0:
            raise RuntimeError(
                log_path.read_text(encoding="utf8", errors="replace")[-1500:]
            )
    return output_dir


def score_takelight_regions(
    frame_samples: Sequence[tuple[np.ndarray, np.ndarray, Mapping[str, np.ndarray]]],
    *,
    region_names: Sequence[str] = ("face", "eyes", "ears", "scalp", "neck"),
    reference_region: str = "face",
    min_rgb: float = 0.004,
    luma_weights: Sequence[float] = (0.3, 0.6, 0.1),
) -> dict[str, object]:
    """Fit one scalar exposure gain on reference_region and score per-region color accuracy."""
    if not frame_samples:
        raise ValueError("Expected at least one frame sample to score")
    luma = np.asarray(luma_weights, dtype=np.float64)
    ref_diffs = []
    for take_rgb, render_rgb, masks in frame_samples:
        mask = masks.get(reference_region)
        if mask is None or not np.any(mask):
            continue
        t_px = np.maximum(take_rgb[mask], min_rgb)
        r_px = np.maximum(render_rgb[mask], min_rgb)
        ref_diffs.append(np.log(t_px) - np.log(r_px))
    if not ref_diffs:
        raise ValueError(f"No valid pixels found in reference region {reference_region!r}")
    gain = float(np.exp(np.median(np.concatenate(ref_diffs, axis=0) @ luma)))

    report: dict[str, object] = {"exposure_gain": gain}
    for name in region_names:
        takes = []
        renders = []
        for take_rgb, render_rgb, masks in frame_samples:
            mask = masks.get(name)
            if mask is None or not np.any(mask):
                continue
            takes.append(take_rgb[mask])
            renders.append(render_rgb[mask] * gain)
        if not takes:
            report[name] = {
                "pixels": 0,
                "deltaE76_mean": float("nan"),
                "deltaE76_median": float("nan"),
                "log_luminance_mad": float("nan"),
                "chroma_mean": float("nan"),
            }
            continue
        t_all = np.concatenate(takes, axis=0)
        r_all = np.concatenate(renders, axis=0)
        t_lab = linear_rgb_to_lab(t_all[None])[0]
        r_lab = linear_rgb_to_lab(r_all[None])[0]
        de = np.linalg.norm(t_lab - r_lab, axis=1)
        dl = np.log(np.maximum(t_all, min_rgb) @ luma) - np.log(
            np.maximum(r_all, min_rgb) @ luma
        )
        ch = np.linalg.norm(t_lab[:, 1:] - r_lab[:, 1:], axis=1)
        report[name] = {
            "pixels": int(len(t_all)),
            "deltaE76_mean": float(de.mean()),
            "deltaE76_median": float(np.median(de)),
            "log_luminance_mad": float(np.median(np.abs(dl))),
            "chroma_mean": float(ch.mean()),
        }
    return report


def collect_closure_samples(
    vertices: np.ndarray,
    triangles: np.ndarray,
    vertex_ids: np.ndarray,
    ray_dirs: np.ndarray,
    eroded_mask: np.ndarray,
    take_linear_rgb: np.ndarray,
    render_linear_rgb: np.ndarray,
    *,
    min_cos: float = 0.35,
    max_take_rgb: float = 0.92,
    min_rgb: float = 0.004,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-pixel log-RGB residuals and weights for training-only pigment closure."""
    nrm = normals(vertices, triangles)
    cos_view = -np.einsum("ij,ij->i", nrm[np.maximum(vertex_ids, 0)], ray_dirs)
    ok = (vertex_ids >= 0) & eroded_mask.ravel() & (cos_view > min_cos)
    t_px = take_linear_rgb.reshape(-1, 3)[ok]
    r_px = render_linear_rgb.reshape(-1, 3)[ok]
    err = np.log(np.maximum(t_px, min_rgb)) - np.log(np.maximum(r_px, min_rgb))
    weight = ((cos_view[ok] - min_cos) / (1.0 - min_cos)) * (t_px.max(1) < max_take_rgb)
    return vertex_ids[ok], err.astype(np.float64), weight.astype(np.float64)


def solve_pigment_closure(
    n_verts: int,
    adjacency,
    calibration_samples: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    reference_mask: np.ndarray | None = None,
    ear_mask: np.ndarray | None = None,
    iterations: int = 4,
    smooth_iters: int = 18,
    wide_smooth_iters: int = 110,
    ear_smooth_iters: int = 3,
    huber_scale: float = 0.18,
    weight_norm: float = 0.6,
    luma_weights: Sequence[float] = (0.3, 0.6, 0.1),
) -> dict[str, np.ndarray | float]:
    """Fit a smooth training-only log-RGB residual pigment closure field on the mesh."""
    if not calibration_samples:
        raise ValueError("Expected at least one calibration frame sample")
    luma = np.asarray(luma_weights, dtype=np.float64)
    ref_vals = []
    for idx, err, _ in calibration_samples:
        if reference_mask is not None:
            sel = reference_mask[idx]
            if np.any(sel):
                ref_vals.append(err[sel] @ luma)
        elif len(idx):
            ref_vals.append(err @ luma)
    if not ref_vals:
        raise ValueError("No calibration pixels fell inside reference_mask")
    global_gain = float(np.median(np.concatenate(ref_vals)))

    num = np.zeros((n_verts, 3), dtype=np.float64)
    den = np.zeros(n_verts, dtype=np.float64)
    mean = np.zeros((n_verts, 3), dtype=np.float64)
    sm = np.zeros((n_verts, 4), dtype=np.float64)

    for it in range(iterations):
        num[:] = 0.0
        den[:] = 0.0
        for idx, err, w in calibration_samples:
            centered = err - global_gain
            if it == 0:
                ww = w
            else:
                ww = w / (
                    1.0 + (np.linalg.norm(centered - mean[idx], axis=1) / huber_scale) ** 2
                )
            den += np.bincount(idx, weights=ww, minlength=n_verts)
            for ch in range(3):
                num[:, ch] += np.bincount(
                    idx, weights=ww * centered[:, ch], minlength=n_verts
                )
        sm = relax(np.column_stack((num, den)), adjacency, smooth_iters)
        mean = sm[:, :3] / np.maximum(sm[:, 3:], 1e-3)

    if ear_mask is not None and wide_smooth_iters > 0:
        ear_blend = np.clip(
            relax(np.asarray(ear_mask, dtype=np.float64), adjacency, ear_smooth_iters),
            0.0,
            1.0,
        )
        wide = relax(np.column_stack((num, den)), adjacency, wide_smooth_iters)
        wide_mean = wide[:, :3] / np.maximum(wide[:, 3:], 1e-3)
        mean = mean * (1.0 - ear_blend[:, None]) + wide_mean * ear_blend[:, None]

    return {
        "residual": mean.astype(np.float32),
        "weight": np.clip(sm[:, 3] / weight_norm, 0.0, 1.0).astype(np.float32),
        "gain": global_gain,
    }


def solve_surface_pigment_closure(
    surface: Surface,
    calibration_samples: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    reference_mask: np.ndarray | None = None,
    **kwargs,
) -> dict[str, np.ndarray | float]:
    """Convenience wrapper building mesh adjacency and ear mask from a GNM Surface."""
    adj = neighborhood(surface)
    ear_mask = (
        surface.group("ears")
        if "ears" in list(surface.group_names)
        else None
    )
    return solve_pigment_closure(
        len(surface.vertices),
        adj,
        calibration_samples,
        reference_mask=reference_mask,
        ear_mask=ear_mask,
        **kwargs,
    )


def evaluate_linear_frames(
    surface: Surface,
    registration: Registration,
    frames: Sequence[tuple[str, int]],
    cameras_by_orbit: Mapping[str, Mapping[str, np.ndarray]],
    raw_by_orbit: Mapping[str, np.ndarray],
    rendered_paths: Sequence[Path | str],
    *,
    size: int = 720,
    erosion_px: float = 4.0,
) -> dict[str, object]:
    """Score rendered EXR frames against turntable captures across facial regions."""
    v = surface.vertices
    t = surface.tri
    rays = Rays(v, t)
    regions = default_evaluation_regions(surface, registration)
    samples = []
    for (orbit, frame), render_path in zip(frames, rendered_paths, strict=True):
        cam = cameras_by_orbit[orbit]
        vertex_ids, _ = raycast_frame_vertices(
            v, t, cam["W"][frame], cam["K"][frame], size, rays=rays
        )
        sil = np.unpackbits(cam["bits"][frame], axis=1)[:size, :size]
        eroded = cv2.distanceTransform(sil, cv2.DIST_L2, 3).ravel() > erosion_px
        take = linear(np.asarray(raw_by_orbit[orbit][frame])[..., :3].astype(np.float32) / 255.0)
        render = load_exr_rgb(render_path)
        masks = {
            name: (vertex_ids >= 0) & eroded & reg_mask[np.maximum(vertex_ids, 0)]
            for name, reg_mask in regions.items()
        }
        samples.append((take.reshape(-1, 3), render.reshape(-1, 3), masks))
    return score_takelight_regions(samples)
