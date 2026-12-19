"""Volumetric 3DGS rasterization, spherical harmonics, camera, and tensor utilities."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from scipy.spatial.transform import Rotation

C0 = 0.28209479177387814

_GSPLAT_LOADED = False
_RASTERIZATION = None
_SPHERICAL_HARMONICS = None


def ensure_gsplat(gsplat_cuda_dir: str | Path | None = None) -> tuple[Any, Any]:
    """Import gsplat rasterization and spherical_harmonics, honoring GSPLAT_CUDA_DIR."""
    global _GSPLAT_LOADED, _RASTERIZATION, _SPHERICAL_HARMONICS
    if _GSPLAT_LOADED:
        return _RASTERIZATION, _SPHERICAL_HARMONICS

    cuda_dir = gsplat_cuda_dir or os.environ.get("GSPLAT_CUDA_DIR")
    if cuda_dir:
        cpath = Path(cuda_dir).expanduser().resolve()
        if cpath.is_dir() and "gsplat.csrc" not in sys.modules:
            if str(cpath) not in sys.path:
                sys.path.insert(0, str(cpath))
            try:
                import gsplat_cuda  # type: ignore[import-not-found]

                sys.modules["gsplat.csrc"] = gsplat_cuda
            except Exception:
                pass

    from gsplat.cuda._wrapper import spherical_harmonics
    from gsplat.rendering import rasterization

    _RASTERIZATION = rasterization
    _SPHERICAL_HARMONICS = spherical_harmonics
    _GSPLAT_LOADED = True
    return _RASTERIZATION, _SPHERICAL_HARMONICS


def T(a: Any, device: torch.device | str = "cuda") -> torch.Tensor:
    return torch.as_tensor(a, dtype=torch.float32, device=device)


def smooth(a: torch.Tensor) -> torch.Tensor:
    u = a.clamp(0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def mv(A: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return (A @ x.unsqueeze(-1)).squeeze(-1)


def dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(-1)


def stage_fade(x: torch.Tensor, w: torch.Tensor, bg: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    tilt = (w[1, 2] / w[1, 1].clamp_min(0.26)).clamp(0.0, 1.2)
    y = x[:, 1] + tilt * torch.relu(x[:, 2] + 34.0) * smooth((x[:, 1] - 83.0) / 33.0)
    throat = smooth((x[:, 2] + 68.0) / 22.0)
    a = smooth((151.0 - y + 18.0 * (1.0 - throat)) / 41.0)[:, None]
    return torch.lerp(bg, torch.minimum(c, 0.86 + 3.0 * a), a * a)


def shade(c: torch.Tensor, H: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    if dirs.device.type == "cpu":
        # Calibration can evaluate the complete material before any CUDA
        # rasterization. Keep the device choice local to this invocation.
        from gsplat.cuda._torch_impl import _spherical_harmonics as spherical_harmonics
    else:
        _, spherical_harmonics = ensure_gsplat()
    return spherical_harmonics(3, dirs, torch.cat([(c / C0)[:, None], H], 1)).clamp(0.0, 2.0)


def project(
    x: torch.Tensor,
    q: torch.Tensor | None,
    s: torch.Tensor | None,
    o: torch.Tensor,
    rgb: torch.Tensor,
    W: torch.Tensor,
    K: torch.Tensor,
    bg: torch.Tensor,
    size: int | tuple[int, int] = 720,
    eps: float = 0.09,
    extra: torch.Tensor | None = None,
    cov: torch.Tensor | None = None,
    absgrad: bool = False,
):
    rasterization, _ = ensure_gsplat()
    if extra is not None:
        rgb = torch.cat((rgb, extra), -1)
    sx, sy = (size, size) if isinstance(size, int) else size
    im, a, info = rasterization(
        x,
        q,
        s,
        o,
        rgb,
        W[None],
        K[None],
        sx,
        sy,
        packed=False,
        eps2d=eps,
        near_plane=1.0,
        far_plane=5000.0,
        covars=cov,
        absgrad=absgrad,
    )
    return im[0, :, :, :3] + (1.0 - a[0]) * bg, a[0], im[0, :, :, 3:], info


STAGE_PIVOT = (4.0, 14.0, -4.0)
STAGE_DISTANCE = 1900.0
STAGE_FOCAL = 4240.0


def inspection_zoom(x: torch.Tensor, scales: torch.Tensor, opacity: torch.Tensor) -> float:
    """A single orbit lens for the unattenuated rest volume, with room for speech."""
    if x.ndim != 2 or x.shape[-1] != 3 or scales.shape != x.shape or opacity.numel() != len(x):
        raise ValueError("Expected one center, scale and opacity per Gaussian")
    # A conservative bounding sphere includes the outer three sigmas in
    # every orientation around the SAME pivot used by make_stage_cam.
    radius = torch.linalg.vector_norm(x - x.new_tensor(STAGE_PIVOT), dim=1)
    r = float(((radius + 3.0 * scales.amax(1)) * (opacity.view(-1) >= 1 / 255)).amax())
    if not 0 < r < STAGE_DISTANCE:
        raise ValueError("Cannot fit the head inside the orbit camera")
    tangent = r / (STAGE_DISTANCE**2 - r**2) ** 0.5
    return 0.455 * 720.0 / (STAGE_FOCAL * tangent)


def make_stage_cam(
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    res: int = 800,
    zoom: float = 1.0,
    device: torch.device | str | None = "cuda",
):
    """Capture-space pinhole orbit camera (mm, +X actor-left, +Y down, -Z frontal)."""
    R = Rotation.from_euler("yx", [-float(yaw_deg), float(pitch_deg)], degrees=True).as_matrix().astype(np.float32)
    W = np.eye(4, dtype=np.float32)
    W[:3, :3] = R
    W[:3, 3] = np.array([0.0, 0.0, STAGE_DISTANCE], dtype=np.float32) - R @ np.array(STAGE_PIVOT, dtype=np.float32)
    f = STAGE_FOCAL * (float(res) / 720.0) * float(zoom)
    K = np.array([[f, 0.0, res * 0.5], [0.0, f, res * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    if device is None:
        return W, K
    return (
        torch.as_tensor(W, dtype=torch.float32, device=device),
        torch.as_tensor(K, dtype=torch.float32, device=device),
    )


def u8(t: torch.Tensor) -> np.ndarray:
    return (255.0 * t.detach().clamp(0.0, 1.0)).round().byte().cpu().numpy()


def save_png(path: str | Path, rgb_u8: np.ndarray) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb_u8, dtype=np.uint8), mode="RGB").save(p, compress_level=2)


def save_torch(file: str | Path, **payload: Any) -> None:
    p = Path(file)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(p)


def read_rest(path: str | Path, device: torch.device | str = "cuda"):
    ck = torch.load(path, weights_only=True, map_location=device)
    ids = ck.get("parents", torch.arange(len(ck["x"]), device=device))
    return tuple(ck[k].detach() for k in "xqsocH"), ids, float(ck["eps"])
