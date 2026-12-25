"""Export full-field, visibility-weighted probes from an installed gaussian-head.

Run as a module in the renderer environment, passing a trusted external actor
manifest, a calibrated square capture and an empty private output directory.
Neither torch nor gaussian-head is needed to inspect the archives. All cameras
use the capture frame in mm (+X viewer right, +Y down, -Z toward the viewer).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

POSES = {
    "neutral": {},
    "blink": {"blink": 1.0},
    "smile": {"smile": 1.0},
    "frown": {"smile": -1.0},
    "brow": {"brow": 1.0},
    "jaw": {"jaw": 1.0},
}
MASKS = ("skin", "hair", "eye", "oral", "lid", "lip", "teeth", "brow", "lash")


def views(neutral: bool) -> list[tuple[int, int]]:
    """Keep paired neutral and moving viewpoints at the same indices."""
    common = [(a, 0) for a in (0, 45, -45, 90, -90, 20, -20, 65, -65)]
    common += [(a, b) for b in (22, -22) for a in (0, 40, -40)]
    if not neutral:
        return common
    return common + (
        [(a, 0) for a in (115, -115, 135, -135, 155, -155, 180, 30, -30)]
        + [(0, b) for b in (40, -40, 55, -55, 70, -64)]
        + [(a, b) for b in (32, -32) for a in (75, -75, 115, -115, 150, -150, 180)]
        + [(a, 60) for a in (60, -60, 120, -120, 180)]
    )


def camera_angles(W):
    """Yaw and elevation of the forward axis of each capture camera."""
    axis = W[..., 2, :3]
    return np.degrees(np.arctan2(axis[..., 0], axis[..., 2])), np.degrees(
        np.arcsin(np.clip(axis[..., 1], -1, 1))
    )


def calibrated_camera(scene, yaw: float, pitch: float, size: int, source_size: int):
    """Nearest solved view within 3 degrees, or a new stage view if absent."""
    W, K = scene["W"], scene["K"]
    if (
        W.ndim != 3
        or W.shape[1:] != (4, 4)
        or not len(W)
        or K.shape != (len(W), 3, 3)
        or not np.isfinite(W).all()
        or not np.isfinite(K).all()
        or size < 1
        or source_size < 1
    ):
        raise ValueError("Invalid calibrated camera array or resolution")
    ys, ps = camera_angles(W)
    distance = np.hypot((ys - yaw + 180) % 360 - 180, ps - pitch)
    i = int(distance.argmin())
    if distance[i] > 3:
        from gaussian_head.volumetric.raster import make_stage_cam

        w, k = make_stage_cam(yaw, pitch, res=size, device=None)
        return w, k, None
    k = K[i].astype(np.float32, copy=True)
    k[:2] *= size / source_size
    w = W[i].astype(np.float32)
    if (
        not np.allclose(w[:3, :3] @ w[:3, :3].T, np.eye(3), atol=1e-4)
        or np.linalg.det(w[:3, :3]) < 0
        or not np.allclose(w[3], [0, 0, 0, 1])
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0, 0, 1])
        or k[0, 1] != 0
        or k[1, 0] != 0
    ):
        raise ValueError("Expected rigid OpenCV world-to-camera and pinhole intrinsics")
    return w, k, i


def depth_normals(depth, alpha, W, K):
    """Finite differences of the alpha-weighted depth surface, in world space.

    Estimate on a locally smoothed surface, preserving the original depth for
    fitting. Zero marks unsupported borders and depth discontinuities.
    """
    import torch
    import torch.nn.functional as F

    h, w = depth.shape
    # Smooth over roughly half a millimetre at the portrait working distance.
    pooled = F.avg_pool2d(torch.stack((depth * alpha, alpha)), 3, 1, 1)
    z = pooled[0] / pooled[1].clamp_min(1e-6)
    x = (torch.arange(w, device=z.device) + 0.5 - K[0, 2]) / K[0, 0]
    y = (torch.arange(h, device=z.device) + 0.5 - K[1, 2]) / K[1, 1]
    points = torch.stack((x[None, :] * z, y[:, None] * z, z), -1)
    dx = points[1:-1, 2:] - points[1:-1, :-2]
    dy = points[2:, 1:-1] - points[:-2, 1:-1]
    n = torch.linalg.cross(dy, dx)
    keep = (pooled[1, 1:-1, 1:-1] > 0.6) & (alpha[1:-1, 1:-1] > 0.5)
    keep &= (dx[..., 2].abs() < 3) & (dy[..., 2].abs() < 3)
    keep &= (n * points[1:-1, 1:-1]).sum(-1) < 0
    normal = torch.zeros_like(points)
    normal[1:-1, 1:-1] = F.normalize(n, dim=-1) @ W[:3, :3] * keep[..., None]
    return normal


def part_weights(stage):
    """Return calibrated anatomical supports. Brow and lash are soft cues."""
    import torch
    from gaussian_head.volumetric.hooks import brow_envelope

    a = stage.A
    p = a.part
    lid = (p == 2) | (p == 3) | a.lid
    lip = (p == 4) | (p == 5)
    brow = brow_envelope(a.x, p)
    lash = (p == 12).float()
    margin = getattr(stage.net, "lamina", None)
    if margin is not None:
        lash[margin.ids] = margin.fiber * margin.lock
    weights = {
        "skin": (p == 0) | lid | lip,
        "hair": p == 1,
        "eye": (p == 6) | (p == 7),
        "oral": (p >= 8) & (p <= 11),
        "lid": lid,
        "lip": lip,
        "teeth": (p == 9) | (p == 10),
        "brow": brow,
        "lash": lash,
    }
    return torch.stack([weights[k] for k in MASKS], 1)


def unpack(rgb, alpha, mass, bg, W, K):
    """Undo compositing against the stage background and compute depth moments."""
    import torch

    valid = alpha > 1e-4
    inv = torch.where(valid, 1 / alpha.clamp_min(1e-4), 0.0)
    rgb = (rgb - (1 - alpha) * bg) * inv
    features = mass * inv
    delta, square = features[..., 0], features[..., 1]
    depth = torch.where(valid[..., 0], delta + W[2, 3], 0)
    sigma = torch.sqrt((square - delta.square()).clamp_min(0))
    normal = depth_normals(depth, alpha[..., 0], W, K)
    result = {
        "depth": depth,
        "sigma": sigma,
        "normal": normal,
        "rgb": rgb,
        "alpha": alpha[..., 0],
        "dc": features[..., 2:5],
        "diffuse": features[..., 5:8],
    }
    result.update({k: features[..., 8 + i].clamp(0, 1) for i, k in enumerate(MASKS)})
    return result


def render_probe(stage, e, g, w, k, size, masks, *, verify=False):
    """Augment the real volumetric stage pass without replacing its optics."""
    import torch

    stage.load(e, g, w)
    W = stage.W
    K = torch.as_tensor(k, device=stage.device)
    field, _, _, vertices, _ = stage.net.field(stage.e, stage.g, W, fade=False)
    x, cov, opacity, diffuse = field
    # Subtract camera translation first to avoid catastrophic cancellation in
    # Var(Z) when the subject is metres away but splats are submillimetre.
    z = x @ W[2, :3]
    extras = torch.cat((z[:, None], z.square()[:, None], stage.A.c, diffuse, masks), 1)
    rgb, alpha, mass, _ = stage.net.raster(field, W, K, size, extras)
    error = None
    if verify:
        reference = stage.render(e, g, w, k, n=size)
        error = float((rgb - reference).abs().amax())
        if not np.isfinite(error) or error > 1e-4:
            raise ValueError(f"Auxiliary pass changed stage radiance by {error}")
    probes = unpack(rgb, alpha, mass, stage.A.bg, W, K)
    arrays = {"W": w, "K": k}
    for key, v in probes.items():
        out = v if key == "depth" else v.half()
        arrays[key] = out.contiguous().cpu().numpy()
    return arrays, vertices, (x, cov, opacity), error


def _save(path, **arrays):
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as f:
        np.savez(f, **arrays)
    tmp.rename(path)


def _hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _payload_hashes(folder: Path) -> dict[str, str]:
    files = ("mesh.npz", "hair.npz") if folder.name == "neutral" else ("mesh.npz",)
    hashes = {}
    for file in files:
        try:
            hashes[file] = _hash(folder / file)
        except OSError as error:
            raise ValueError(
                f"Missing or unreadable oracle payload {folder / file}"
            ) from error
    return hashes


def require_payload(folder: Path, manifest: dict) -> dict[str, str]:
    """Check fixed pose-local filenames against an existing trusted manifest."""
    if folder.name not in POSES or manifest.get("pose") != folder.name:
        raise ValueError(f"Wrong pose for oracle payload in {folder}")
    sealed = manifest.get("payload_sha256")
    if sealed is None:
        raise ValueError(f"Missing oracle payload digests for {folder.name}")
    actual = _payload_hashes(folder)
    if sealed != actual:
        raise ValueError(f"Oracle payload digest mismatch for {folder.name}")
    return actual


def export(actor, scene, output, poses, *, size, source_size, first=0, stop=None):
    """Run a bounded probe batch. Only the first batch may create pose metadata."""
    import torch
    from gaussian_head.volumetric.stage import VolumetricStage

    with np.load(scene, allow_pickle=False) as f:
        cameras = {k: f[k] for k in ("W", "K", "names")}
    if size < 32 or first < 0 or (stop is not None and stop <= first):
        raise ValueError("Invalid resolution or view indices")
    stage = VolumetricStage(
        actor, graph=False, fade=False, accelerate=False, reuse=False
    )
    masks = part_weights(stage)
    sources = {
        k: _hash(p)
        for k, p in {
            "actor": actor,
            "checkpoint": stage.ctx.checkpoint,
            "actions": stage.ctx.actions,
            "capture": scene,
            "rest_field": stage.A.rest_path,
        }.items()
    }
    for name in poses:
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        recipe = POSES[name]
        meta = {
            "schema": 1,
            "sha256": sources,
            "controls": recipe,
            "pose": name,
            "size": size,
            "source_size": source_size,
            "views": [],
        }
        manifest = folder / "manifest.json"
        if first:
            previous = json.loads(manifest.read_text(encoding="utf-8"))
            meta["payload_sha256"] = require_payload(folder, previous)
            entries = previous.pop("views")
            if (
                previous != {k: v for k, v in meta.items() if k != "views"}
                or len(entries) != first
            ):
                raise ValueError("Mismatched or discontinuous probe batch")
            meta["views"] = entries
        elif manifest.exists():
            raise FileExistsError(manifest)
        e, g = stage.control(recipe)
        angles = views(name == "neutral")
        if first >= len(angles):
            raise ValueError("First index beyond view schedule")
        for i in range(first, min(len(angles), stop or len(angles))):
            yaw, pitch = angles[i]
            w, k, frame = calibrated_camera(cameras, yaw, pitch, size, source_size)
            with torch.no_grad():
                arrays, vertices, field, error = render_probe(
                    stage, e, g, w, k, size, masks, verify=i == first
                )
                if i == 0:
                    _save(
                        folder / "mesh.npz",
                        vertices=vertices.cpu().numpy(),
                        pose=e,
                        gaze=g,
                    )
                    if name == "neutral":
                        hair = stage.A.hair
                        x, cov, op = (a[hair].cpu().numpy() for a in field)
                        _save(
                            folder / "hair.npz",
                            x=x,
                            cov=cov,
                            opacity=op,
                            dc=stage.A.c[hair].cpu().numpy(),
                        )
                    meta["payload_sha256"] = _payload_hashes(folder)
            file = f"{i:03d}.npz"
            _save(folder / file, **arrays)
            a, b = camera_angles(w)
            record = {
                "file": file,
                "yaw": float(a),
                "pitch": float(b),
                "frame": frame,
                "stage_max_abs_error": error,
                "capture": str(cameras["names"][frame]) if frame is not None else None,
            }
            meta["views"].append(record)
            tmp = manifest.with_suffix(".tmp")
            tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            tmp.replace(manifest)
            print(name, record, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("poses", nargs="+", choices=POSES)
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--source-size", type=int, required=True)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--stop", type=int)
    export(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
